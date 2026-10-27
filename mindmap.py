import argparse
import json
import logging
import re
import sys

import embed
import llm
import prompt
import store
import worker
from extract import ExtractionError

log = logging.getLogger("mindmap")

TEMPERATURE = 0.0          # struktur mindmap harus sama setiap kali, bukan kreatif
BATCH_CHARS = 9000         # ambang satu panggilan LLM; di atas ini materi diringkas dulu per bagian (map-reduce)
TOPICS = (5, 7)            # jumlah materi utama (level 1)
SUBTOPICS = (1, 3)         # cakupan per materi (level 2)
INSTANCES = (1, 2)         # contoh/kasus per cakupan (level 3)
MAX_ATTEMPTS = 2
NODE_TYPES = ("root", "materi", "cakupan", "contoh")

MINDMAP_SYSTEM = f"""Kamu menyusun mindmap pembelajaran dari dokumen yang diunggah guru. Isi mindmap HANYA berasal dari bagian "MATERI"; jangan menambah konsep dari luar dokumen.

Struktur WAJIB (4 level, selalu sama):
- level 0, type "root": SATU node, judul keseluruhan dokumen.
- level 1, type "materi": {TOPICS[0]}-{TOPICS[1]} materi/bab utama, sesuai urutan dokumen.
- level 2, type "cakupan": {SUBTOPICS[0]}-{SUBTOPICS[1]} sub-materi per materi, yaitu apa saja yang tercakup di materi itu.
- level 3, type "contoh": {INSTANCES[0]}-{INSTANCES[1]} instance per cakupan (contoh, kasus, rumus, sintaks, atau latihan) yang benar-benar ada di dokumen. Pilih yang paling penting; jika tidak ada contoh eksplisit, pakai poin kunci cakupan itu dari dokumen (jangan mengarang di luar dokumen).
Bagi dokumen secara merata: seluruh bagian dokumen harus terwakili, bukan hanya bagian awal.

Keluarkan HANYA JSON valid: {{"title": str, "nodes": [...]}}. Setiap node:
- "id": unik ("n1", "n2", ...), urut dari root
- "parent_id": null untuk root, selain itu id induk (induk root = level 0, dst; tidak boleh melompat level)
- "type": salah satu "root" | "materi" | "cakupan" | "contoh"
- "label": untuk type "materi" dan "cakupan", SALIN judul persis dari DAFTAR JUDUL DOKUMEN (boleh dibuang nomor/huruf penomorannya, jangan ganti kata, tanpa keterangan \"(Halaman ...)\"); bila tidak ada judul yang cocok, tulis 2-5 kata dari istilah di MATERI. Untuk "contoh": 2-5 kata
- "text": kalimat PERMINTAAN yang akan dikirim pengguna ke chat saat node diklik, mis. "Jelaskan konsep X dengan contoh sederhana." Bukan rangkuman jawaban.
- "source": label halaman/slide dari MATERI tempat topik itu berada (mis. "Halaman 20-21"); kosongkan bila gabungan beberapa bagian."""

OUTLINE_SYSTEM = """Kamu membaca satu bagian dokumen pembelajaran dan mengekstrak kerangkanya. Gunakan HANYA isi bagian itu.
Keluarkan HANYA JSON valid: {"topics": [{"topic": str, "source": str, "scopes": [{"scope": str, "instances": [str]}]}]}
- "topic": materi/bab utama yang dibahas di bagian ini; SALIN judul dari teks apa adanya (jangan diparafrase)
- "scopes": apa saja yang tercakup di materi itu; salin judul sub-bagian dari teks bila ada
- "instances": contoh, kasus, rumus, sintaks, atau latihan yang benar-benar ada di teks
- "source": label halaman/slide terkait"""


HEADING_START = re.compile(r"^(?:(?:TOPIK|BAB|MODUL|UNIT|PERTEMUAN|MATERI)\s+\w+|[A-Z][.)]\s+\S|\d{1,2}[.)]\s+\S|[IVX]+\.\s+\S)")
UNIT_ONLY = re.compile(r"^(?:TOPIK|BAB|MODUL|UNIT|PERTEMUAN|MATERI)\s+\w+$")
MAX_HEADINGS = 80


def extract_headings(chunks: list[dict]) -> list[str]:
    """Kandidat judul secara deterministik dari teks dokumen: baris pendek tanpa tanda akhir kalimat yang diawali
    penomoran (TOPIK 1, A., 1), dst.) atau seluruhnya huruf kapital.
    Dipakai agar label level atas disalin dari dokumen, bukan diparafrase model."""
    seen, out = set(), []

    def add(line: str, label: str) -> None:
        key = line.lower()
        if key not in seen:
            seen.add(key)
            out.append(f"{line} ({label})")

    def is_heading(line: str) -> bool:
        if not 3 <= len(line) <= 80 or line[-1] in ".,?":
            return False
        letters = [ch for ch in line if ch.isalpha()]
        return bool(HEADING_START.match(line) or (len(letters) >= 4 and all(ch.isupper() for ch in letters)))

    for c in chunks:
        lines = [ln.strip().rstrip(";:").strip() for ln in c["text"].splitlines() if ln.strip()]
        i = 0
        while i < len(lines):
            line = lines[i]
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            # "TOPIK 5" dan "PERULANGAN" di baris berikutnya adalah satu judul
            if UNIT_ONLY.match(line) and is_heading(nxt) and not HEADING_START.match(nxt):
                add(f"{line}: {nxt}", c["label"])
                i += 2
                continue
            if is_heading(line):
                add(line, c["label"])
            i += 1
    return out[:MAX_HEADINGS]


def _heading_block(headings: list[str]) -> str:
    if not headings:
        return ""
    return ("\n\nDAFTAR JUDUL DOKUMEN (berurutan; salin dari sini):\n" + "\n".join(f"- {h}" for h in headings))


def _material_text(chunks: list[dict]) -> str:
    return "\n\n".join(f"{prompt._chunk_header(i, c)}\n{c['text']}" for i, c in enumerate(chunks, 1))


def _batches(chunks: list[dict], limit: int = BATCH_CHARS) -> list[list[dict]]:
    """Kelompokkan chunk berurutan; tiap kelompok muat dalam satu panggilan LLM."""
    batches: list[list[dict]] = [[]]
    size = 0
    for c in chunks:
        if batches[-1] and size + len(c["text"]) > limit:
            batches.append([])
            size = 0
        batches[-1].append(c)
        size += len(c["text"])
    return batches


def _clean_json(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise llm.LLMError(f"LLM tidak mengembalikan JSON yang valid: {e}") from e
    if not isinstance(data, dict):
        raise llm.LLMError("JSON harus berupa objek.")
    return data


def build_mindmap_messages(query: str, material: str, headings: list[str] | None = None) -> list[dict]:
    user_prompt = (
        f"Permintaan pengguna: {query}\n"
        "Susun mindmap seluruh dokumen sesuai struktur 4 level yang ditetapkan. "
        "Field 'text' tiap node adalah kalimat permintaan lanjutan, bukan rangkuman."
    )
    return [
        {"role": "system", "content": f"{MINDMAP_SYSTEM}{_heading_block(headings or [])}\n\nMATERI:\n{material}"},
        {"role": "user", "content": user_prompt},
    ]


def summarize_outline(chunks: list[dict], model: str, endpoint: str) -> str:
    """Tahap map: kerangka (materi > cakupan > contoh) dari tiap bagian dokumen, digabung menjadi satu teks berurutan."""
    parts = []
    for batch in _batches(chunks):
        raw = llm.chat(model, [
            {"role": "system", "content": f"{OUTLINE_SYSTEM}\n\nMATERI:\n{_material_text(batch)}"},
            {"role": "user", "content": "Ekstrak kerangka bagian ini."},
        ], endpoint=endpoint, json_mode=True, temperature=TEMPERATURE)
        for t in _clean_json(raw).get("topics") or []:
            if not isinstance(t, dict) or not t.get("topic"):
                continue
            lines = [f"* {t['topic']} ({t.get('source') or '-'})"]
            for sc in t.get("scopes") or []:
                if isinstance(sc, dict) and sc.get("scope"):
                    inst = "; ".join(str(x) for x in sc.get("instances") or [])
                    lines.append(f"  - {sc['scope']}" + (f" | contoh: {inst}" if inst else ""))
            parts.append("\n".join(lines))
    if not parts:
        raise llm.LLMError("Kerangka dokumen tidak berhasil diekstrak.")
    return "KERANGKA DOKUMEN (berurutan sesuai dokumen):\n" + "\n".join(parts)


def _check_structure(nodes: list[dict]) -> list[str]:
    """Daftar pelanggaran terhadap struktur 4 level; kosong berarti sesuai."""
    problems = []
    by_id = {n["id"]: n for n in nodes}
    roots = [n for n in nodes if n["type"] == "root"]
    if len(roots) != 1:
        problems.append(f"harus ada tepat 1 node root, ditemukan {len(roots)}")
    level = {"root": 0, "materi": 1, "cakupan": 2, "contoh": 3}
    for n in nodes:
        parent = by_id.get(n["parent_id"]) if n["parent_id"] else None
        if n["type"] == "root":
            if n["parent_id"]:
                problems.append(f"root '{n['id']}' tidak boleh punya parent_id")
        elif parent is None or level[parent["type"]] != level[n["type"]] - 1:
            problems.append(f"node '{n['id']}' bertipe {n['type']} harus punya induk level {level[n['type']] - 1}")

    def count(parent_type: str, child_type: str, bounds: tuple[int, int]) -> None:
        for p in (n for n in nodes if n["type"] == parent_type):
            c = sum(1 for n in nodes if n["parent_id"] == p["id"] and n["type"] == child_type)
            if not bounds[0] <= c <= bounds[1]:
                problems.append(f"'{p['id']}' punya {c} node {child_type}, seharusnya {bounds[0]}-{bounds[1]}")

    count("root", "materi", TOPICS)
    count("materi", "cakupan", SUBTOPICS)
    count("cakupan", "contoh", INSTANCES)
    return problems


def parse_mindmap_json(raw: str, fallback_title: str = "Mindmap", strict: bool = True) -> dict:
    """Validasi dan normalisasi JSON mindmap. strict=True juga menegakkan struktur 4 level dan jumlah node."""
    data = _clean_json(raw)
    if not isinstance(data.get("nodes"), list) or not data["nodes"]:
        raise llm.LLMError("JSON mindmap harus berupa objek dengan daftar 'nodes' yang tidak kosong.")

    normalized_nodes = []
    seen_ids = set()
    for idx, node in enumerate(data["nodes"], start=1):
        if not isinstance(node, dict):
            continue
        node_data = node.get("data") if isinstance(node.get("data"), dict) else {}
        node_id = str(node.get("id") or f"n{idx}").strip()
        seen_ids.add(node_id)
        parent_id = node.get("parent_id", node.get("parentId"))
        parent_id = str(parent_id).strip() if parent_id else None
        label = str(node.get("label") or node_data.get("label") or f"Konsep {idx}").strip()
        text = str(node.get("text") or node.get("prompt") or node_data.get("text")
                   or node_data.get("prompt") or "").strip()
        source = str(node.get("source") or node_data.get("source") or "").strip() or None
        if not text:
            raise llm.LLMError(f"Node '{node_id}' ({label}) tidak memiliki data 'text' (prompt).")
        node_type = str(node.get("type") or "").strip().lower()
        if node_type not in NODE_TYPES:
            node_type = "root" if parent_id is None else "materi"   # tebakan; strict akan menolak bila salah
        normalized_nodes.append({
            "id": node_id, "parent_id": parent_id, "type": node_type, "label": label,
            "text": text, "source": source,
            "data": {"label": label, "text": text, "source": source, "type": node_type},
        })
    if not normalized_nodes:
        raise llm.LLMError("JSON mindmap tidak memiliki node yang valid.")

    if strict:
        problems = _check_structure(normalized_nodes)
        if problems:
            raise llm.LLMError("Struktur mindmap tidak sesuai: " + "; ".join(problems[:6]))

    edges = [
        {"id": f"e-{n['parent_id']}-{n['id']}", "source": n["parent_id"], "target": n["id"]}
        for n in normalized_nodes if n["parent_id"] and n["parent_id"] in seen_ids
    ]
    return {"title": str(data.get("title") or fallback_title).strip(), "nodes": normalized_nodes, "edges": edges}


def generate_mindmap(query: str, chunks: list[dict], model: str | None = None,
                     endpoint: str | None = None, web_results: list[dict] | None = None) -> dict:
    """Mindmap dari SELURUH chunk dokumen (bukan top-k). web_results diabaikan: mindmap harus murni dari dokumen."""
    default_model, default_endpoint = worker._chat_config()
    used_model = llm.resolve_model(model or default_model or llm.DEFAULT_CHAT_MODEL)
    used_endpoint = endpoint or (default_endpoint if not model else "local")
    if not chunks:
        raise llm.LLMError("Tidak ada materi untuk dibuat mindmap.")

    batches = _batches(chunks)
    # dokumen kecil: kirim teks lengkap; dokumen besar: kerangka per bagian agar tidak ada bagian yang terbuang
    material = _material_text(chunks) if len(batches) == 1 else summarize_outline(chunks, used_model, used_endpoint)
    log.info("mindmap: %d chunk, %d bagian, %d karakter materi", len(chunks), len(batches), len(material))

    messages = build_mindmap_messages(query, material, extract_headings(chunks))
    last_error: llm.LLMError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = llm.chat(used_model, messages, endpoint=used_endpoint, json_mode=True, temperature=TEMPERATURE)
        try:
            result = parse_mindmap_json(raw, fallback_title=query)
            break
        except llm.LLMError as e:
            last_error = e
            log.warning("mindmap percobaan %d/%d ditolak: %s", attempt, MAX_ATTEMPTS, e)
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"JSON ditolak: {e}. Perbaiki dan keluarkan ulang JSON lengkap."},
            ]
    else:
        raise last_error
    result["model"] = used_model
    return result


def main(argv: list[str] | None = None) -> None:
    import search

    parser = argparse.ArgumentParser(
        description="Embed topik/pertanyaan -> cari top-k di pgvector -> hasilkan JSON mindmap ala NotebookLM."
    )
    parser.add_argument("query", nargs="?", default=search.DEFAULT_QUERY,
                        help=f"topik atau pertanyaan mindmap (bawaan: '{search.DEFAULT_QUERY}')")
    parser.add_argument("--file", help="berkas lokal (PDF/PPTX/DOCX) untuk diindeks langsung ke Postgres")
    parser.add_argument("--material", help="UUID materi di Postgres")
    parser.add_argument("--chat", help="UUID chat di Postgres")
    parser.add_argument("--k", type=int, default=6, help="jumlah top-k chunk materi (bawaan: 6)")
    parser.add_argument("--min-score", type=float, default=0.0, help="batas skor kemiripan minimum (bawaan: 0.0)")
    parser.add_argument("--model", default=embed.FINAL_MODEL, help=f"model embedding (bawaan: {embed.FINAL_MODEL})")
    parser.add_argument("--endpoint", default="local", help="endpoint Ollama untuk embedding (bawaan: local)")
    parser.add_argument("--chat-model", help=f"model LLM (bawaan: {llm.DEFAULT_CHAT_MODEL})")
    parser.add_argument("--chat-models", nargs="+", help="daftar model LLM untuk dibandingkan secara berdampingan")
    parser.add_argument("--compare", action="store_true",
                        help=f"bandingkan 3 model bawaan: {', '.join(llm.COMPARE_MODELS)}")
    parser.add_argument("--out", help="simpan hasil JSON mindmap ke berkas (opsional, mis. mindmap.json)")
    args = parser.parse_args(argv)

    if args.k < 1:
        sys.exit("Gagal: --k harus bilangan bulat positif.")

    try:
        with store.connect(autocommit=True) as conn:
            hits, target = search.run_search(
                conn,
                query=args.query,
                material_id=args.material,
                chat_id=args.chat,
                file_path=args.file,
                k=args.k,
                min_score=args.min_score,
                model=args.model,
                endpoint=args.endpoint,
            )
        if args.compare or args.chat_models:
            models_to_run = args.chat_models if args.chat_models else list(llm.COMPARE_MODELS)
            comp_results = search.compare_with_llm(args.query, hits, models=models_to_run, mindmap_mode=True)
            print(search.format_comparison(comp_results, mindmap_mode=True))
            if args.out:
                payload = {"query": args.query, "target": target, "k": args.k, "results": comp_results}
                with open(args.out, "w", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                print(f"\n[Tersimpan di {args.out}]", file=sys.stderr)
            if all(r["status"] != "ok" for r in comp_results):
                sys.exit("Gagal: semua model LLM gagal merespons.")
            return
        mindmap_data = generate_mindmap(args.query, hits, model=args.chat_model)
    except (store.StoreError, embed.EmbedError, ExtractionError, llm.LLMError) as e:
        sys.exit(f"Gagal: {e}")

    formatted = json.dumps(mindmap_data, ensure_ascii=False, indent=2)
    print(formatted)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(formatted + "\n")
        print(f"\n[Tersimpan di {args.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
