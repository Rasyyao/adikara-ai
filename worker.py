
import contextlib
import contextvars
import json
import logging
import os
import tempfile
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

import embed
import llm
import prompt
import storage
import store
from extract import ExtractionError

log = logging.getLogger("worker")

# Tag job yang sedang diproses; ditempelkan ke setiap baris log agar satu job mudah dilacak dengan grep.
_job_tag = contextvars.ContextVar("job_tag", default="-")


class _JobTagFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.job = _job_tag.get()
        return True


LOG_DIR = Path(__file__).resolve().parent / "logs"


def setup_logging(level: int | None = None) -> None:
    """Log ke layar dan ke logs/worker.log (berputar, 1 MB x 3). Tingkat bisa diubah dengan LOG_LEVEL=DEBUG."""
    if level is None:
        level = getattr(logging, os.environ.get("LOG_LEVEL", "INFO").strip().upper(), logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)-5s [%(job)-22s] %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        LOG_DIR.mkdir(exist_ok=True)
        handlers.append(RotatingFileHandler(LOG_DIR / "worker.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"))
    except OSError:
        pass  # tanpa file log pun pekerja tetap jalan
    for handler in handlers:
        handler.addFilter(_JobTagFilter())
        handler.setFormatter(formatter)
    logging.basicConfig(level=level, handlers=handlers, force=True)


def _mask(secret: str | None) -> str:
    return f"ada (…{secret[-4:]})" if secret and len(secret) > 8 else ("ada" if secret else "TIDAK ADA")


def log_startup_config() -> None:
    """Satu blok ringkas di awal log: model, endpoint, dan apakah kuncinya terpasang (tanpa membocorkan isinya)."""
    model, endpoint = _chat_config()
    log.info("konfigurasi: chat_model=%s endpoint=%s provider=%s", model or "(belum diatur)", endpoint,
             llm.provider_name(model, endpoint) if model else "-")
    log.info("konfigurasi: pilihan model chat=%s  model gambar=%s", ", ".join(llm.CHAT_MODEL_CHOICES), llm.image_model())
    log.info("konfigurasi: OPEN_ROUTER=%s  log_file=%s  level=%s", _mask(llm.openrouter_api_key()),
             LOG_DIR / "worker.log", logging.getLevelName(logging.getLogger().level))


@contextlib.contextmanager
def _step(name: str, **info):
    """Catat satu tahap job beserta durasinya, mis. `ambil konteks (5 potongan) 0.42s`."""
    extra = " ".join(f"{k}={v}" for k, v in info.items())
    log.info("  > %s%s", name, f" ({extra})" if extra else "")
    start = time.perf_counter()
    try:
        yield
    except Exception:
        log.warning("  x %s gagal setelah %.2fs", name, time.perf_counter() - start)
        raise
    log.info("  < %s selesai %.2fs", name, time.perf_counter() - start)

CHANNEL = "jobs"
SWEEP_SECONDS = 30
STALE_AFTER = "10 minutes"   # job 'running' yang lebih lama dari ini dianggap ditinggal pekerja yang mati
MAX_ATTEMPTS = 3

RETRY_AFTER = "15 seconds"   # jeda sebelum job yang gagal sementara boleh diambil lagi

# extract: kapan saja. chat_reply: tunggu sampai semua berkas chat itu selesai dibaca (agar jawabannya memakai berkas
# yang baru diunggah) dan sampai balasan sebelumnya di chat yang sama selesai (agar urutan jawaban benar).
# generate_problem: cukup menunggu berkas chat (materinya) selesai dibaca.
CLAIM = f"""
UPDATE jobs SET status = 'running', locked_at = now(), attempts = attempts + 1
WHERE id = (
    SELECT j.id FROM jobs j
    WHERE j.type IN ('extract', 'chat_reply', 'generate_problem', 'generate_report')
      AND (j.status = 'queued' OR (j.status = 'running' AND j.locked_at < now() - interval '{STALE_AFTER}'))
      AND (j.locked_at IS NULL OR j.locked_at < now() - interval '{RETRY_AFTER}')
      AND (j.type IN ('extract', 'generate_report') OR (
            NOT EXISTS (SELECT 1 FROM chat_materials cm JOIN materials m ON m.id = cm.material_id
                        WHERE cm.chat_id = (j.payload->>'chatId')::uuid AND m.status = 'uploaded')
        AND (j.type <> 'chat_reply' OR NOT EXISTS (
                        SELECT 1 FROM jobs r WHERE r.id <> j.id AND r.type = 'chat_reply' AND r.status = 'running'
                        AND r.payload->>'chatId' = j.payload->>'chatId'
                        AND r.locked_at > now() - interval '{STALE_AFTER}'))))
    ORDER BY j.created_at
    FOR UPDATE OF j SKIP LOCKED
    LIMIT 1)
RETURNING id::text, payload, attempts, type::text
"""

# Berasal dari berkas itu sendiri; mengulang tidak akan membantu dan pesannya aman untuk guru.
FINAL_ERRORS = (ExtractionError, storage.StorageError, store.StoreError)
# Berasal dari layanan AI (Ollama): pesannya memuat alamat server, jadi guru hanya melihat pesan umum.
SERVICE_ERRORS = (embed.EmbedError, llm.LLMError)
SERVICE_DOWN = "Layanan AI sedang bermasalah. Coba lagi beberapa saat lagi."


def claim(conn) -> dict | None:
    row = conn.execute(CLAIM).fetchone()
    if row is None:
        return None
    payload = row[1] if isinstance(row[1], dict) else json.loads(row[1])
    return {"id": row[0], "payload": payload, "attempts": row[2], "type": row[3]}


def _finish(conn, job_id: str, status: str, error: str | None = None, result_ref: str | None = None) -> None:
    # 'queued' keeps locked_at: the claim query then waits RETRY_AFTER before trying the job again
    conn.execute(
        """UPDATE jobs SET status = %s, error = %s, result_ref = %s,
                  locked_at = CASE WHEN %s = 'queued' THEN now() END,
                  finished_at = CASE WHEN %s IN ('done', 'failed') THEN now() END
           WHERE id = %s""",
        (status, error, result_ref, status, status, job_id))


def _process_extract(conn, material_id: str, model: str, endpoint: str) -> None:
    row = conn.execute("SELECT file_path FROM materials WHERE id = %s", (material_id,)).fetchone()
    if row is None:
        raise store.StoreError("Materi sudah dihapus.")
    with tempfile.TemporaryDirectory(prefix="adikara-") as tmp:
        with _step("unduh berkas", file=row[0]):
            path = storage.download(row[0], tmp)
        with _step("baca, pecah, dan embed", model=model):
            store.index_material(conn, material_id, path, model, endpoint)


HISTORY_MESSAGES = 12     # pesan terakhir yang dikirim ke model
CONTEXT_CHUNKS = 8        # top-k; tetangga ±1 tiap hasil ikut diambil agar topik lintas halaman tetap utuh
CONTEXT_CHARS = 12000     # batas total teks materi yang dikirim untuk pertanyaan biasa
MATERIAL_READY = ("Materi **{title}** sudah dibuat dan disimpan di percakapan ini. Sekarang Anda bisa bertanya, "
                  "meminta mindmap, atau membuat pre-test/post-test dari materi ini.")
NO_MODEL = "Model AI untuk chat belum diatur di server (CHAT_MODEL). Hubungi admin."
NO_MATERIAL_FOR_ASSESSMENT = "Soal pre-test/post-test dibuat dari materi. Unggah materi terlebih dahulu dan tunggu sampai selesai dibaca, lalu minta lagi."
NO_TOPIC_FOR_MINDMAP = ("Mindmap tentang topik apa? Belum ada materi di percakapan ini, jadi AI akan mencarinya di internet. "
                        "Tulis misalnya: buatkan mindmap tentang perulangan di JavaScript.")
NO_CONTEXT_FOR_VISUAL = "Visualisasi dibuat dari materi atau penjelasan. Unggah materi atau tanyakan konsepnya dulu, lalu minta visualisasinya."
REPLY_FAILED = "Maaf, balasan gagal dibuat. Coba kirim ulang pesan Anda."
PROBLEM_FAILED = "Soal gagal dibuat. Coba lagi beberapa saat lagi."
REPORT_FAILED = "Analisis sesi gagal dibuat. Coba lagi beberapa saat lagi."
NO_MATERIAL_FOR_PROBLEM = "Materi ini belum punya berkas yang selesai dibaca. Unggah materi dan tunggu sampai selesai dibaca, lalu coba lagi."
OTHER_PROBLEMS = 10       # judul soal lain dari materi yang sama, agar AI tidak membuat soal kembar


def _chosen_model(requested) -> str | None:
    """Model pilihan guru dari payload job, hanya bila ada di daftar pilihan; selain itu None (pakai bawaan)."""
    if not isinstance(requested, str) or not requested.strip():
        return None
    resolved = llm.resolve_model(requested)
    if resolved in llm.CHAT_MODEL_CHOICES:
        return resolved
    log.warning("  ! model '%s' tidak ada di daftar pilihan, pakai model bawaan", requested[:80])
    return None


def _chat_config(requested_model: str | None = None) -> tuple[str | None, str]:
    chosen = _chosen_model(requested_model)
    if chosen:
        return chosen, "openrouter"
    raw_model = os.environ.get("CHAT_MODEL", "").strip()
    model = llm.resolve_model(raw_model) if raw_model else None
    endpoint = os.environ.get("CHAT_ENDPOINT", "local").strip() or "local"
    if model is None:
        if llm.openrouter_api_key():
            return llm.DEFAULT_GEMINI_MODEL, "openrouter"   # sementara model Gemini, lewat OpenRouter
    return model, endpoint


def _save_reply(conn, chat_id: str, content: str, sources: list[str] | None = None) -> None:
    # the teacher may have deleted the chat while the reply was being written: then there is nobody to tell
    conn.execute(
        """INSERT INTO chat_messages (id, chat_id, role, content, sources)
           SELECT gen_random_uuid(), %s, 'assistant', %s, %s
           WHERE EXISTS (SELECT 1 FROM chats WHERE id = %s)""",
        (chat_id, content, json.dumps(sources) if sources else None, chat_id))


def _cancelled(conn, job_id: str | None) -> bool:
    """The teacher pressed Stop: the API deleted the job row while it was running, so its reply is not wanted."""
    if not job_id:
        return False
    return conn.execute("SELECT 1 FROM jobs WHERE id = %s", (job_id,)).fetchone() is None


def _process_chat_reply(conn, payload: dict, embed_model: str, embed_endpoint: str, job_id: str | None = None) -> None:
    chat_id, message_id = payload.get("chatId"), payload.get("messageId")
    row = conn.execute("SELECT created_at FROM chat_messages WHERE id = %s AND chat_id = %s",
                       (message_id, chat_id)).fetchone()
    if row is None:
        raise store.StoreError("Pesan sudah dihapus.")
    chat_model, chat_endpoint = _chat_config(payload.get("model"))
    if chat_model is None:
        log.warning("  ! CHAT_MODEL belum diatur, balasan berisi pesan konfigurasi")
        _save_reply(conn, chat_id, NO_MODEL)
        return

    history = [{"role": r[0], "content": r[1]} for r in reversed(conn.execute(
        """SELECT role::text, content FROM chat_messages
           WHERE chat_id = %s AND (created_at, id) <= (%s, %s)
           ORDER BY created_at DESC, id DESC LIMIT %s""",
        (chat_id, row[0], message_id, HISTORY_MESSAGES)).fetchall())]
    failed = [{"title": r[0], "error": r[1]} for r in conn.execute(
        """SELECT DISTINCT ON (m.title) m.title, m.error
           FROM chat_materials cm JOIN materials m ON m.id = cm.material_id
           WHERE cm.chat_id = %s AND m.status = 'failed'
             AND NOT EXISTS (
                 SELECT 1 FROM chat_materials cm2
                 JOIN materials m2 ON m2.id = cm2.material_id
                 WHERE cm2.chat_id = cm.chat_id
                   AND m2.title = m.title
                   AND m2.status = 'extracted'
             )
           ORDER BY m.title, m.created_at DESC""", (chat_id,)).fetchall()]
    ready = conn.execute(
        """SELECT 1 FROM chat_materials cm JOIN materials m ON m.id = cm.material_id
           WHERE cm.chat_id = %s AND m.status = 'extracted' LIMIT 1""", (chat_id,)).fetchone()
    log.info("  chat=%s riwayat=%d berkas_gagal=%d berkas_siap=%s", chat_id, len(history), len(failed), bool(ready))
    user_query = history[-1]["content"]
    is_mindmap_req = chat_model != "fake-chat" and any(
        kw in user_query.lower() for kw in ("mindmap", "mind map", "peta konsep")
    )
    import assessment
    assessment_kinds = [] if is_mindmap_req else assessment.detect_kinds(user_query)
    import visualize
    is_visual_req = (chat_model != "fake-chat" and not is_mindmap_req and not assessment_kinds
                     and visualize.wants_visual(user_query))
    import material_gen
    if (chat_model != "fake-chat" and not is_mindmap_req and not assessment_kinds and not is_visual_req
            and material_gen.wants_material(user_query)):
        _reply_with_new_material(conn, chat_id, history, chat_model, chat_endpoint, embed_model, embed_endpoint, job_id)
        return
    chunks = []
    if ready and is_visual_req:
        # konsepnya sering hanya tersirat ("visualisasikan penjelasan tadi"), jadi pencarian memakai jawaban terakhir juga
        with _step("ambil konteks", top=CONTEXT_CHUNKS):
            chunks = store.retrieve(conn, chat_id, visualize.retrieval_query(history), CONTEXT_CHUNKS,
                                    embed_model, embed_endpoint)
        log.info("  konteks visualisasi: %d potongan", len(chunks))
    elif ready and (is_mindmap_req or assessment_kinds):
        # mindmap dan asesmen butuh cakupan utuh: ambil semua chunk berurutan, bukan top-k similarity
        with _step("ambil seluruh konteks"):
            chunks = store.retrieve_all(conn, chat_id, embed_model)
        log.info("  konteks mindmap: %d potongan (seluruh dokumen)", len(chunks))
    elif ready:
        # top-k + potongan tetangga, berurutan sesuai dokumen; pertanyaan lanjutan ikut membawa pertanyaan sebelumnya
        with _step("ambil konteks", top=CONTEXT_CHUNKS):
            chunks = store.retrieve_context(conn, chat_id, prompt.retrieval_query(history), CONTEXT_CHUNKS,
                                            embed_model, embed_endpoint, max_chars=CONTEXT_CHARS)
        log.info("  konteks: %d potongan (%d hasil cari + tetangga)", len(chunks),
                 sum(1 for c in chunks if c.get("hit")))
    web_results = []
    if assessment_kinds and not chunks:
        _save_reply(conn, chat_id, NO_MATERIAL_FOR_ASSESSMENT)
        log.info("  asesmen diminta tanpa materi siap, balasan berisi petunjuk")
        return
    mindmap_topic = None
    if is_mindmap_req and not chunks:
        # belum ada materi: mindmap disusun dari sumber internet, jadi topiknya harus jelas dulu
        import mindmap
        mindmap_topic = mindmap.mindmap_topic(history)
        if mindmap_topic is None:
            _save_reply(conn, chat_id, NO_TOPIC_FOR_MINDMAP)
            log.info("  mindmap diminta tanpa materi dan tanpa topik, balasan berisi pertanyaan topik")
            return
    if is_visual_req and not visualize.has_context(history, chunks):
        _save_reply(conn, chat_id, NO_CONTEXT_FOR_VISUAL)
        log.info("  visualisasi diminta tanpa materi atau penjelasan, balasan berisi petunjuk")
        return
    if chat_model != "fake-chat" and not is_mindmap_req and not assessment_kinds and not is_visual_req:
        with _step("cari web"):
            web_results = prompt.search_web_context(user_query)
        log.info("  web: %d hasil", len(web_results))

    with _step("panggil LLM", model=chat_model, endpoint=chat_endpoint):
        if is_mindmap_req and mindmap_topic:
            import mindmap
            log.info("  mindmap dari internet, topik: %s", mindmap_topic)
            web_chunks, web_sources = mindmap.collect_web_material(mindmap_topic, chat_model, chat_endpoint)
            log.info("  sumber internet: %d (%s)", len(web_sources), ", ".join(s["domain"] for s in web_sources))
            mm_data = mindmap.generate_mindmap(user_query, web_chunks, model=chat_model, endpoint=chat_endpoint,
                                               web_sources=web_sources)
            answer = mindmap.to_reply(mm_data, web_sources)
        elif is_mindmap_req:
            import mindmap
            mm_data = mindmap.generate_mindmap(
                user_query,
                chunks,
                model=chat_model,
                endpoint=chat_endpoint,
            )
            answer = "```mindmap\n" + json.dumps(mm_data, ensure_ascii=False, indent=2) + "\n```"
        elif is_visual_req:
            uploaded: list[str] = []
            visual = visualize.generate_visualization(history, chunks, chat_model, chat_endpoint,
                                                      save_image=_image_saver(conn, chat_id, uploaded))
            answer = "```visual\n" + json.dumps(visual, ensure_ascii=False, indent=2) + "\n```"
        elif assessment_kinds:
            # pre-test lebih dulu; post-test diberi tahu soal pre-test agar tidak mengulanginya
            results, used = [], []
            for kind in assessment_kinds:
                result = assessment.generate_assessment(kind, chunks, model=chat_model, endpoint=chat_endpoint,
                                                        avoid_questions=used or None)
                used += [q["question"] for q in result["questions"]]
                results.append(result)
            answer = "```assessment\n" + assessment.to_json(results) + "\n```"
        else:
            answer = prompt.clean_answer(llm.chat(
                chat_model, prompt.build_messages(history, chunks, failed, web_results=web_results), chat_endpoint))
    if _cancelled(conn, job_id):
        log.info("  dihentikan guru, balasan dibuang")
        if is_visual_req:
            _remove_uploads(uploaded)
        return
    _save_reply(conn, chat_id, answer, [c["id"] for c in chunks])
    log.info("  balasan disimpan (%d karakter, %d sumber)", len(answer), len(chunks))


IMAGE_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def _image_saver(conn, chat_id: str, uploaded: list[str]):
    """Fungsi simpan gambar ilustrasi ke R2 (visuals/{guru}/{uuid}.{ext}); kuncinya dicatat agar bisa dihapus bila batal."""
    def save(data: bytes, mime: str) -> str:
        row = conn.execute("SELECT teacher_id::text FROM chats WHERE id = %s", (chat_id,)).fetchone()
        if row is None:
            raise store.StoreError("Percakapan sudah dihapus.")
        key = f"visuals/{row[0]}/{uuid.uuid4()}.{IMAGE_EXT[mime]}"
        with _step("simpan gambar", bytes=len(data)):
            storage.upload(key, data, mime)
        uploaded.append(key)
        return key
    return save


def _remove_uploads(keys: list[str]) -> None:
    for key in keys:
        try:
            storage.remove(key)
        except storage.StorageError as e:
            log.warning("  gambar %s gagal dihapus: %s", key, e)


def _reply_with_new_material(conn, chat_id: str, history: list[dict], chat_model: str, chat_endpoint: str,
                             embed_model: str, embed_endpoint: str, job_id: str | None) -> None:
    """Guru meminta materi baru: susun, validasi, simpan sebagai materi chat ini, lalu balas dengan isinya."""
    import material_gen
    with _step("panggil LLM (buat materi)", model=chat_model, endpoint=chat_endpoint):
        data = material_gen.generate_material(material_gen.description_from(history), chat_model, chat_endpoint)
    markdown = material_gen.to_markdown(data)
    if _cancelled(conn, job_id):
        log.info("  dihentikan guru, materi tidak disimpan")
        return
    with _step("simpan materi", bagian=len(data["sections"])):
        material_id, chunk_ids = store.save_generated_material(
            conn, chat_id, data["title"], markdown, material_gen.to_pages(data), embed_model, embed_endpoint)
    _save_reply(conn, chat_id, MATERIAL_READY.format(title=data["title"]) + "\n\n" + markdown, chunk_ids)
    log.info("  materi dibuat: %s (%s, %d potongan)", data["title"], material_id, len(chunk_ids))


def _process_generate_problem(conn, payload: dict, embed_model: str) -> None:
    """Isi draf soal (block_problems) yang dibuat API dengan generation='pending'."""
    import problem_gen
    problem_id, chat_id, focus = payload.get("problemId"), payload.get("chatId"), payload.get("focus")
    row = conn.execute("SELECT generation FROM block_problems WHERE id = %s", (problem_id,)).fetchone()
    if row is None or row[0] != "pending":
        log.info("  soal sudah dihapus atau tidak lagi menunggu, dilewati")
        return
    chat_model, chat_endpoint = _chat_config()
    if chat_model is None:
        raise store.StoreError(NO_MODEL)
    with _step("ambil seluruh konteks"):
        chunks = store.retrieve_all(conn, chat_id, embed_model)
    if not chunks:
        raise store.StoreError(NO_MATERIAL_FOR_PROBLEM)
    avoid = [r[0] for r in conn.execute(
        """SELECT title FROM block_problems
           WHERE chat_id = %s AND id <> %s AND generation IS NULL ORDER BY updated_at DESC LIMIT %s""",
        (chat_id, problem_id, OTHER_PROBLEMS)).fetchall()]
    log.info("  materi: %d potongan, fokus=%s, soal lain=%d", len(chunks), focus or "-", len(avoid))
    with _step("panggil LLM", model=chat_model, endpoint=chat_endpoint):
        result = problem_gen.generate_problem(chunks, focus, avoid, chat_model, chat_endpoint)
    # the teacher may have deleted the draft meanwhile: then the update touches nothing
    conn.execute(
        """UPDATE block_problems SET title = %s, story = %s, challenge = %s, generation = NULL, generation_error = NULL,
                  updated_at = now()
           WHERE id = %s AND generation = 'pending'""",
        (result["title"], result["story"], json.dumps(result["challenge"], ensure_ascii=False), problem_id))
    log.info("  soal disimpan: %s (konsep: %s)", result["title"], result["concept"] or "-")


def _process_generate_report(conn, payload: dict) -> None:
    """Isi laporan sesi (class_reports) yang dibuat API dengan status 'pending'."""
    import report_gen
    report_id = payload.get("reportId")
    row = conn.execute("SELECT status, input FROM class_reports WHERE id = %s", (report_id,)).fetchone()
    if row is None or row[0] != "pending":
        log.info("  laporan sudah dihapus atau tidak lagi menunggu, dilewati")
        return
    data = row[1] if isinstance(row[1], dict) else json.loads(row[1])
    chat_model, chat_endpoint = _chat_config()
    if chat_model is None:
        raise store.StoreError(NO_MODEL)
    with _step("panggil LLM", model=chat_model, endpoint=chat_endpoint):
        feedback = report_gen.generate_report(data, chat_model, chat_endpoint)
    conn.execute(
        """UPDATE class_reports SET status = 'done', feedback = %s, error = NULL, finished_at = now()
           WHERE id = %s AND status = 'pending'""",
        (json.dumps(feedback, ensure_ascii=False), report_id))
    log.info("  laporan disimpan: %d topik, %d soal, %d siswa", len(feedback["focus_topics"]), len(feedback["questions"]), len(feedback["students"]))


def process_one(conn, model: str = embed.FINAL_MODEL, endpoint: str = "local") -> bool:
    """Klaim dan proses satu job. False bila tidak ada job. Koneksi harus autocommit agar klaim langsung terlihat."""
    job = claim(conn)
    if job is None:
        return False
    payload = job["payload"]
    material_id = payload.get("materialId") if job["type"] == "extract" else None
    token = _job_tag.set(f'{job["id"][:8]} {job["type"]} #{job["attempts"]}')
    start = time.perf_counter()
    log.info("MULAI %s", {k: v for k, v in payload.items()})
    try:
        try:
            if job["type"] == "chat_reply":
                _process_chat_reply(conn, payload, model, endpoint, job["id"])
            elif job["type"] == "generate_problem":
                _process_generate_problem(conn, payload, model)
            elif job["type"] == "generate_report":
                _process_generate_report(conn, payload)
            else:
                if not material_id:
                    raise store.StoreError("Job tidak memuat materialId.")
                _process_extract(conn, material_id, model, endpoint)
        except FINAL_ERRORS as e:
            log.error("GAGAL (permanen) %s: %s", type(e).__name__, e)
            _fail(conn, job, material_id, str(e))
        except SERVICE_ERRORS as e:
            kind = getattr(e, "kind", "unknown")
            log.error("GAGAL (layanan AI) jenis=%s http=%s %s: %s", kind, getattr(e, "status", None), type(e).__name__, e)
            hint = getattr(e, "hint", None)
            if hint:
                log.error("  saran: %s", hint)
            shown = getattr(e, "user_message", None) or SERVICE_DOWN
            _fail(conn, job, material_id, shown, detail=f"[{kind}] {e}")
        except Exception:
            log.exception("GAGAL (tak terduga), percobaan %d/%d", job["attempts"], MAX_ATTEMPTS)
            if job["attempts"] >= MAX_ATTEMPTS:
                _fail(conn, job, material_id, "Berkas tidak bisa diproses. Coba unggah ulang."
                      if material_id else PROBLEM_FAILED if job["type"] == "generate_problem"
                      else REPORT_FAILED if job["type"] == "generate_report" else REPLY_FAILED)
            else:
                log.warning("diantrekan ulang, coba lagi setelah %s", RETRY_AFTER)
                _finish(conn, job["id"], "queued", error="percobaan gagal, akan diulang")
        else:
            if material_id:
                conn.execute("UPDATE materials SET status = 'extracted', error = NULL WHERE id = %s", (material_id,))
            _finish(conn, job["id"], "done", result_ref=material_id or payload.get("problemId") or payload.get("reportId"))
            if job["type"] not in ("generate_problem", "generate_report"):   # nothing changed in a chat
                _notify_chat(conn, job, material_id)
            log.info("SELESAI dalam %.2fs", time.perf_counter() - start)
    finally:
        _job_tag.reset(token)
    return True


def _notify_chat(conn, job: dict, material_id: str | None) -> None:
    """Beri tahu API lewat LISTEN/NOTIFY bahwa status berkas atau balasan chat telah diperbarui."""
    try:
        chat_id = job["payload"].get("chatId")
        if chat_id:
            conn.execute("SELECT pg_notify('chat_events', %s)", (str(chat_id),))
        elif material_id:
            rows = conn.execute(
                "SELECT chat_id::text FROM chat_materials WHERE material_id = %s",
                (material_id,),
            ).fetchall()
            for (cid,) in rows:
                conn.execute("SELECT pg_notify('chat_events', %s)", (cid,))
    except Exception:
        pass


def _fail(conn, job: dict, material_id: str | None, message: str, detail: str | None = None) -> None:
    """message dilihat guru; detail (teknis) hanya disimpan di jobs.error."""
    if material_id:
        # the teacher sees why: the API reads this column
        conn.execute("UPDATE materials SET status = 'failed', error = %s WHERE id = %s", (message, material_id))
    elif job["type"] == "generate_problem":
        # the draft shows the teacher why, with a "try again" button
        conn.execute("""UPDATE block_problems SET generation = 'failed', generation_error = %s
                        WHERE id = %s AND generation = 'pending'""",
                     (message, job["payload"].get("problemId")))
    elif job["type"] == "generate_report":
        # the session page shows the teacher why, with a "try again" button
        conn.execute("""UPDATE class_reports SET status = 'failed', error = %s, finished_at = now()
                        WHERE id = %s AND status = 'pending'""",
                     (message, job["payload"].get("reportId")))
    elif job["type"] == "chat_reply" and job["payload"].get("chatId") and not _cancelled(conn, job["id"]):
        # nobody is waiting on the job itself, so the teacher must find the failure in the chat
        _save_reply(conn, job["payload"]["chatId"],
                    REPLY_FAILED if message in (REPLY_FAILED, SERVICE_DOWN) else f"Maaf, balasan gagal dibuat. {message}")
    _finish(conn, job["id"], "failed", error=detail or message)
    if job["type"] not in ("generate_problem", "generate_report"):
        _notify_chat(conn, job, material_id)


def drain(conn, model: str = embed.FINAL_MODEL, endpoint: str = "local") -> int:
    done = 0
    while process_one(conn, model, endpoint):
        done += 1
    return done


def run(model: str = embed.FINAL_MODEL, endpoint: str = "local") -> None:
    listener = store.connect(autocommit=True)
    worker = store.connect(autocommit=True)
    listener.execute(f"LISTEN {CHANNEL}")
    log.info("pekerja siap, menunggu job (model embed %s)", model)
    log_startup_config()
    drain(worker, model, endpoint)                       # job yang menunggu saat pekerja mati
    while True:
        for _ in listener.notifies(timeout=SWEEP_SECONDS, stop_after=1):
            pass                                          # bangun karena NOTIFY
        drain(worker, model, endpoint)                    # juga jalan saat timeout: sweep


if __name__ == "__main__":
    setup_logging()
    run()
