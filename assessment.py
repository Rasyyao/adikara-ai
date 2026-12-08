"""Pembuat soal pre-test dan post-test dari materi guru.

Setiap asesmen berisi tepat QUESTIONS soal pilihan ganda (A-D) yang seluruhnya bersumber dari materi.
Pre-test mengukur pengetahuan awal siswa (konsep dasar dan istilah); post-test mengukur pemahaman setelah belajar
(penerapan, analisis, keterkaitan antar-konsep).
"""
import argparse
import json
import logging
import random
import re
import sys

import embed
import llm
import prompt
import store
import worker
from extract import ExtractionError
from mindmap import _clean_json

log = logging.getLogger("assessment")

QUESTIONS = 10             # jumlah soal per asesmen
OPTIONS = 4                # pilihan jawaban per soal (A-D)
KEYS = "ABCD"
TEMPERATURE = 0.3          # sedikit variasi agar pre-test dan post-test tidak identik, tetapi tetap setia pada materi
MAX_CONTEXT_CHARS = 14000  # batas teks materi yang dikirim; di atas ini bagian dokumen dipilih merata
MAX_ATTEMPTS = 2
KINDS = {"pretest": "Pre-Test", "posttest": "Post-Test"}

# "pre test", "pre-test", "pretest" / "post test", "post-test", "posttest", "postest" (ejaan umum guru)
_KIND_PATTERNS = {
    "pretest": re.compile(r"\bpre[\s\-_]?test\b", re.IGNORECASE),
    "posttest": re.compile(r"\bpos[t]?[\s\-_]?test\b", re.IGNORECASE),
}

_COMMON_RULES = f"""Kamu menyusun soal asesmen pembelajaran dari dokumen yang diunggah guru. Semua soal HANYA boleh berasal dari bagian "MATERI"; jangan menambah konsep, fakta, atau istilah dari luar dokumen.

Aturan WAJIB:
- Buat TEPAT {QUESTIONS} soal pilihan ganda, masing-masing dengan TEPAT {OPTIONS} pilihan (A-D) dan SATU jawaban benar.
- Soal harus tersebar merata di seluruh dokumen, bukan hanya bagian awal. Setiap soal menguji hal yang berbeda; jangan ada soal yang kembar.
- Tulis soal yang berdiri sendiri: jangan menyebut "pada slide", "menurut teks di atas", atau nomor halaman di dalam soal.
- Pengecoh (pilihan salah) harus masuk akal dan setara panjangnya dengan jawaban benar. Jangan memakai "semua jawaban benar", "semua jawaban salah", atau "tidak ada jawaban yang benar".
- Variasikan posisi jawaban benar (jangan selalu A atau selalu yang terpanjang).
- Gunakan bahasa Indonesia yang jelas. Pertahankan istilah teknis/sintaks persis seperti di dokumen.

Keluarkan HANYA JSON valid dengan bentuk:
{{"title": str, "questions": [{{"question": str, "options": [str, str, str, str], "answer": "A"|"B"|"C"|"D", "explanation": str, "source": str}}]}}
- "options": {OPTIONS} teks pilihan TANPA awalan "A.", "B.", dst.
- "answer": huruf pilihan yang benar (sesuai urutan "options").
- "explanation": 1-2 kalimat alasan jawaban itu benar, berdasarkan dokumen.
- "source": label halaman/slide dari MATERI tempat jawabannya berada (mis. "Halaman 20"); kosongkan bila gabungan beberapa bagian."""

KIND_RULES = {
    "pretest": """

JENIS: PRE-TEST (diagnostik, diberikan SEBELUM siswa belajar).
- Ukur pengetahuan awal: istilah, definisi, dan konsep dasar yang menjadi fondasi seluruh materi.
- Tingkat kesulitan mudah-sedang (ingatan dan pemahaman dasar). Jangan menanyakan detail yang hanya diketahui setelah membaca materi dengan teliti.
- Urutkan dari konsep paling dasar ke yang lebih lanjut sesuai urutan dokumen.""",
    "posttest": """

JENIS: POST-TEST (evaluasi, diberikan SETELAH siswa belajar).
- Ukur penguasaan: sekitar 40% pemahaman konsep, 60% penerapan/analisis (mis. menebak keluaran kode, memilih solusi, membandingkan dua konsep, mencari kesalahan, menghitung dari rumus pada dokumen).
- Tingkat kesulitan sedang-sulit; soal boleh berupa kasus atau potongan kode/contoh yang ada di dokumen.
- Urutkan sesuai urutan dokumen.""",
}


def detect_kinds(text: str) -> list[str]:
    """Jenis asesmen yang diminta dalam pesan guru, berurutan pre-test lalu post-test. Kosong bila bukan permintaan asesmen."""
    return [kind for kind, pattern in _KIND_PATTERNS.items() if pattern.search(text)]


def select_chunks(chunks: list[dict], limit: int = MAX_CONTEXT_CHARS) -> list[dict]:
    """Seluruh chunk bila muat; bila tidak, pilih chunk berjarak merata (tetap berurutan) agar semua bagian dokumen terwakili."""
    if sum(len(c["text"]) for c in chunks) <= limit:
        return chunks
    avg = sum(len(c["text"]) for c in chunks) / len(chunks)
    n = max(1, min(len(chunks), int(limit // avg)))
    picked = [chunks[round(i * (len(chunks) - 1) / (n - 1))] for i in range(n)] if n > 1 else [chunks[0]]
    out, size = [], 0
    for c in picked:                       # chunk panjang tidak sama rata: jaga batas karakter
        if out and size + len(c["text"]) > limit:
            break
        out.append(c)
        size += len(c["text"])
    return out


def build_messages(kind: str, chunks: list[dict], avoid_questions: list[str] | None = None) -> list[dict]:
    if kind not in KINDS:
        raise ValueError(f"Jenis asesmen tidak dikenal: {kind}")
    selected = select_chunks(chunks)
    material = "\n\n".join(f"{prompt._chunk_header(i, c)}\n{c['text']}" for i, c in enumerate(selected, 1))
    system = f"{_COMMON_RULES}{KIND_RULES[kind]}"
    if avoid_questions:
        system += ("\n\nSOAL YANG SUDAH DIPAKAI (jangan diulang, jangan memparafrase; uji aspek lain atau dengan cara lain):\n"
                   + "\n".join(f"- {q}" for q in avoid_questions))
    return [
        {"role": "system", "content": f"{system}\n\nMATERI:\n{material}"},
        {"role": "user", "content": f"Susun {KINDS[kind]} berisi tepat {QUESTIONS} soal pilihan ganda dari seluruh materi di atas."},
    ]


_OPTION_PREFIX = re.compile(r"^\s*(?:\(?[A-Da-d][.):]|\([A-Da-d]\))\s+")


def _clean_option(text) -> str:
    return _OPTION_PREFIX.sub("", str(text).strip()).strip()


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def parse_assessment_json(raw: str, kind: str, fallback_title: str | None = None) -> dict:
    """Validasi dan normalisasi JSON asesmen. Menolak (LLMError) bila jumlah soal/pilihan/jawaban tidak sesuai aturan.

    Urutan pilihan diacak ulang secara deterministik (benih = teks soal) agar posisi jawaban benar tidak condong
    ke satu huruf, kebiasaan umum LLM."""
    data = _clean_json(raw)
    items = data.get("questions")
    if not isinstance(items, list):
        raise llm.LLMError("JSON asesmen harus berupa objek dengan daftar 'questions'.")

    problems: list[str] = []
    questions: list[dict] = []
    seen: set[str] = set()
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            problems.append(f"soal {idx} bukan objek")
            continue
        text = str(item.get("question") or "").strip()
        options = [_clean_option(o) for o in item.get("options") or [] if isinstance(o, (str, int, float))]
        answer = str(item.get("answer") or "").strip().upper()[:1]
        explanation = str(item.get("explanation") or "").strip()
        if not text:
            problems.append(f"soal {idx} tidak memiliki teks")
            continue
        if len(options) != OPTIONS or not all(options) or len({_normalize(o) for o in options}) != OPTIONS:
            problems.append(f"soal {idx} harus punya {OPTIONS} pilihan yang berbeda dan tidak kosong")
            continue
        if answer not in KEYS[:OPTIONS]:
            problems.append(f"soal {idx} memiliki jawaban '{answer}', harus salah satu dari {', '.join(KEYS[:OPTIONS])}")
            continue
        if not explanation:
            problems.append(f"soal {idx} tidak memiliki penjelasan")
            continue
        norm = _normalize(text)
        if norm in seen:
            problems.append(f"soal {idx} kembar dengan soal lain")
            continue
        seen.add(norm)

        correct = options[KEYS.index(answer)]
        shuffled = options[:]
        random.Random(norm).shuffle(shuffled)
        questions.append({
            "id": len(questions) + 1,
            "question": text,
            "options": [{"key": KEYS[i], "text": o} for i, o in enumerate(shuffled)],
            "answer": KEYS[shuffled.index(correct)],
            "explanation": explanation,
            "source": str(item.get("source") or "").strip() or None,
        })

    if len(questions) != QUESTIONS:
        detail = f"; {'; '.join(problems[:5])}" if problems else ""
        raise llm.LLMError(f"Asesmen harus berisi tepat {QUESTIONS} soal, yang valid hanya {len(questions)}{detail}")

    title = str(data.get("title") or fallback_title or KINDS[kind]).strip()
    return {"kind": kind, "title": title, "questions": questions}


def generate_assessment(kind: str, chunks: list[dict], model: str | None = None, endpoint: str | None = None,
                        avoid_questions: list[str] | None = None, title: str | None = None) -> dict:
    """Satu asesmen (pre-test atau post-test) berisi QUESTIONS soal dari materi.

    avoid_questions: soal yang sudah dipakai (mis. pre-test) agar post-test tidak mengulanginya."""
    if kind not in KINDS:
        raise ValueError(f"Jenis asesmen tidak dikenal: {kind}")
    if not chunks:
        raise llm.LLMError("Tidak ada materi untuk dibuat soal.")
    default_model, default_endpoint = worker._chat_config()
    used_model = llm.resolve_model(model or default_model or llm.DEFAULT_CHAT_MODEL)
    used_endpoint = endpoint or (default_endpoint if not model else "local")

    messages = build_messages(kind, chunks, avoid_questions)
    log.info("%s: %d chunk, %d karakter prompt", kind, len(chunks), len(messages[0]["content"]))
    last_error: llm.LLMError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = llm.chat(used_model, messages, endpoint=used_endpoint, json_mode=True, temperature=TEMPERATURE)
        try:
            result = parse_assessment_json(raw, kind, fallback_title=title)
            break
        except llm.LLMError as e:
            last_error = e
            log.warning("%s percobaan %d/%d ditolak: %s", kind, attempt, MAX_ATTEMPTS, e)
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"JSON ditolak: {e}. Perbaiki dan keluarkan ulang JSON lengkap "
                                            f"berisi tepat {QUESTIONS} soal."},
            ]
    else:
        raise last_error
    result["model"] = used_model
    return result


def to_json(results: list[dict]) -> str:
    """Balasan berupa JSON murni: satu asesmen -> objek; pre-test + post-test -> larik berisi dua objek (lihat field "kind")."""
    out = json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False, indent=2)
    return out.replace("```", "\\u0060\\u0060\\u0060")   # soal berisi contoh kode: backtick tidak boleh menutup blok ```assessment


def main(argv: list[str] | None = None) -> None:
    import search

    parser = argparse.ArgumentParser(description="Buat 10 soal pre-test dan/atau post-test dari materi di Postgres.")
    parser.add_argument("kind", choices=["pretest", "posttest", "both"], help="jenis asesmen")
    parser.add_argument("--file", help="berkas lokal (PDF/PPTX/DOCX) untuk diindeks langsung ke Postgres")
    parser.add_argument("--material", help="UUID materi di Postgres")
    parser.add_argument("--chat", help="UUID chat di Postgres")
    parser.add_argument("--model", default=embed.FINAL_MODEL, help=f"model embedding (bawaan: {embed.FINAL_MODEL})")
    parser.add_argument("--endpoint", default="local", help="endpoint Ollama untuk embedding (bawaan: local)")
    parser.add_argument("--chat-model", help=f"model LLM (bawaan: {llm.DEFAULT_CHAT_MODEL})")
    parser.add_argument("--out", help="simpan hasil JSON ke berkas (opsional)")
    args = parser.parse_args(argv)
    kinds = list(KINDS) if args.kind == "both" else [args.kind]

    try:
        with store.connect(autocommit=True) as conn:
            if args.chat:
                if args.material or args.file:
                    raise store.StoreError("Pilih salah satu: --file, --material, atau --chat.")
                chunks = store.retrieve_all(conn, args.chat, args.model)
            else:
                if args.file:
                    material_id, _ = search.index_local_file(conn, args.file, model=args.model, endpoint=args.endpoint)
                else:
                    material_id = args.material or (search._latest_material(conn, args.model) or (None,))[0]
                if not material_id:
                    raise store.StoreError("Belum ada materi. Gunakan --file, --material, atau --chat.")
                chunks = store.retrieve_material_all(conn, material_id, args.model)
        results, used = [], []
        for kind in kinds:
            result = generate_assessment(kind, chunks, model=args.chat_model, avoid_questions=used or None)
            used += [q["question"] for q in result["questions"]]
            results.append(result)
    except (store.StoreError, embed.EmbedError, ExtractionError, llm.LLMError) as e:
        sys.exit(f"Gagal: {e}")

    formatted = to_json(results)
    print(formatted)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(formatted + "\n")
        print(f"\n[Tersimpan di {args.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
