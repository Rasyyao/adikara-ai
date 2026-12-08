"""Pembuat bahan ajar terstruktur (JSON) saat guru meminta materi baru tanpa mengunggah PDF.

Guru cukup menjelaskan topik, jenjang, dan bahasa/alat yang diinginkan di chat. Modul ini mendeteksi
permintaan tersebut, menghasilkan bahan ajar lengkap dalam bahasa Indonesia berbentuk JSON yang
divalidasi ketat, serta menyediakan konversi ke Markdown dan halaman-halaman ("bagian") siap chunk.
"""
import argparse
import json
import logging
import re
import sys

import llm
import prompt

log = logging.getLogger("material_gen")

TEMPERATURE = 0.4
MAX_ATTEMPTS = 2
SECTIONS = (4, 8)
OBJECTIVES = (3, 5)
KEY_POINTS = (2, 4)
EXERCISES = (3, 5)
TITLE_MAX = 120
HEADING_MAX = 100
CONTENT_CHARS = (300, 2500)
POINT_MAX = 200
SUMMARY_CHARS = (100, 1200)
EXERCISE_MAX = 2500
HISTORY_MESSAGES = 6
HISTORY_CHARS = 1500

# Permintaan eksplisit untuk membuat materi baru (maksimal 3 kata di antara kata kerja dan kata benda)
_CREATE_MATERIAL = re.compile(
    r"\b(?:buatkan|buat|bikinkan|bikinin|bikin|susunkan|susun|siapkan|generate|hasilkan|tuliskan|tulis)\b"
    r"(?P<between>(?:\s+[\w-]+){0,3})\s+"
    r"(?:materi|bahan\s+ajar|modul|handout)\b(?P<after>\s+\w+(?:\s+\w+)?)?",
    re.IGNORECASE,
)
# Tolak bila kata di antara kata kerja dan kata benda menunjuk artefak lain (mindmap, soal, ringkasan, dll.)
# atau memakai materi yang sudah ada ("pertanyaan dari materi", "contoh berdasarkan modul")
_OTHER_ARTIFACT = re.compile(
    r"\b(?:mind\s*map|peta|soal|pre-?test|post-?test|kuis|quiz|visualisasi|diagram|ringkasan|rangkuman|ringkas"
    r"|pertanyaan|latihan|contoh|kode|program|dari|berdasarkan|sesuai|pada)\b",
    re.IGNORECASE,
)
# "materi ini/itu/tadi/di atas" merujuk materi yang sudah ada, bukan meminta materi baru
_EXISTING = re.compile(r"^\s+(?:ini|itu|tadi|tersebut|di\s+atas|yang\s+ada)\b", re.IGNORECASE)

SYSTEM = f"""Kamu adalah penulis bahan ajar pemrograman yang berpengalaman untuk guru Indonesia (SMP/SMA/SMK). Namun, tetap ikuti topik apa pun yang diminta guru dengan setia meskipun bukan pemrograman.

Gunakan seluruh detail pada permintaan guru: topik, jenjang/sasaran, bahasa pemrograman atau alat, fokus bahasan, dan cakupan bila disebutkan. Jika sasaran tidak disebutkan, asumsikan siswa SMA/SMK pemula dan tuliskan hal itu secara jelas pada field "audience".

Prinsip akurasi (WAJIB):
- Sampaikan hanya fakta yang benar dan diterima luas.
- Semua contoh kode harus valid, bersih, dan dapat dijalankan pada bahasa pemrograman yang diminta.
- Dilarang mengarang statistik, kutipan tokoh/sumber, atau tautan URL.

Struktur dan gaya isi tiap bagian ("sections"):
- Urutkan bagian dari konsep dasar ke penerapan yang lebih lanjut. Setiap "heading" harus unik dan spesifik.
- Dalam setiap bagian, jelaskan konsep secara runtut: pengertian konsep -> mengapa penting -> contoh nyata (untuk pemrograman, sertakan blok kode berpagar dengan tag bahasa lalu jelaskan baris per baris dalam paragraf biasa) -> kesalahan umum yang sering terjadi bila relevan.
- Format Markdown yang BOLEH dipakai di dalam "content": paragraf biasa, daftar berpoin atau bernomor, **teks tebal**, `kode sebaris`, dan blok kode berpagar (```bahasa ... ```).
- Format yang DILARANG: judul heading (#) di dalam "content", tabel yang digambar dengan karakter teks, karakter ASCII-art/kotak (seperti │ ─ ┌ ┐ └ ┘ ┼ ╔ ═ ▼), garis pemisah (---, ***, ===, ___), LaTeX, dan HTML.

Aturan latihan ("exercises"):
- Setiap soal latihan harus menguji tujuan pembelajaran ("objectives").
- Setiap soal WAJIB memiliki "answer" yang lengkap (untuk soal kode: sertakan kode solusi di dalam blok kode berpagar diikuti penjelasan singkat).

Keluarkan HANYA satu objek JSON valid dengan struktur tepat seperti berikut (tanpa field tambahan, tanpa teks di luar JSON):
{{"title": str, "audience": str, "objectives": [str], "sections": [{{"heading": str, "content": str, "key_points": [str]}}], "exercises": [{{"question": str, "answer": str}}], "summary": str}}

Batas jumlah dan panjang (WAJIB dipenuhi):
- "title": maksimal {TITLE_MAX} karakter.
- "audience": maksimal {POINT_MAX} karakter.
- "objectives": {OBJECTIVES[0]}-{OBJECTIVES[1]} butir, masing-masing maksimal {POINT_MAX} karakter.
- "sections": {SECTIONS[0]}-{SECTIONS[1]} bagian; "heading" unik maksimal {HEADING_MAX} karakter; "content" sepanjang {CONTENT_CHARS[0]}-{CONTENT_CHARS[1]} karakter; "key_points" {KEY_POINTS[0]}-{KEY_POINTS[1]} butir per bagian, masing-masing maksimal {POINT_MAX} karakter.
- "exercises": {EXERCISES[0]}-{EXERCISES[1]} soal; "question" dan "answer" masing-masing tidak kosong dan maksimal {EXERCISE_MAX} karakter.
- "summary": ringkasan utuh sepanjang {SUMMARY_CHARS[0]}-{SUMMARY_CHARS[1]} karakter.

Tulis seluruh bahan ajar dalam bahasa Indonesia yang jelas, mengalir, dan mudah diajarkan di kelas."""


def wants_material(text: str) -> bool:
    """True bila pesan secara eksplisit meminta dibuatkan materi, bahan ajar, modul, atau handout baru."""
    if not text:
        return False
    for match in _CREATE_MATERIAL.finditer(text):
        if _OTHER_ARTIFACT.search(match.group("between")) or _EXISTING.match(match.group("after") or ""):
            continue
        return True
    return False


def description_from(history: list[dict]) -> str:
    """Ambil deskripsi materi dari pesan terakhir guru; bila singkat (<12 kata), sertakan konteks sebelumnya."""
    if not history:
        return ""
    last_idx = next(
        (i for i in range(len(history) - 1, -1, -1) if history[i].get("role") == "user"),
        len(history) - 1,
    )
    last_msg = str(history[last_idx].get("content") or "").strip()
    if len(last_msg.split()) >= 12:
        return last_msg

    prior_lines: list[str] = []
    for msg in history[:last_idx][-HISTORY_MESSAGES:]:
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        who = "Guru" if msg.get("role") == "user" else "AI"
        prior_lines.append(f"{who}: {content}")
    if not prior_lines:
        return last_msg

    # Pertahankan pesan paling mutakhir dalam batas HISTORY_CHARS (hanya konteks sebelumnya yang dibatasi).
    selected: list[str] = []
    used = 0
    for line in reversed(prior_lines):
        extra = len(line) + (1 if selected else 0)
        if used + extra <= HISTORY_CHARS:
            selected.append(line)
            used += extra
        elif not selected:
            selected.append(line[:HISTORY_CHARS].rstrip())
            break
        else:
            break
    selected.reverse()
    context = "\n".join(selected)
    return f"Konteks percakapan:\n{context}\n\nPermintaan terakhir: {last_msg}"


def build_messages(description: str) -> list[dict]:
    """Susun daftar pesan system + user untuk meminta LLM menghasilkan JSON bahan ajar."""
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Permintaan guru:\n{description}\nSusun materinya sekarang dalam JSON sesuai format.",
        },
    ]


def _req_str(value, label: str, max_len: int, min_len: int = 1) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} harus berupa teks (string).")
    text = value.strip()
    if not text:
        raise ValueError(f"{label} tidak boleh kosong.")
    if len(text) < min_len:
        raise ValueError(f"{label} terlalu pendek ({len(text)} karakter, minimal {min_len}).")
    if len(text) > max_len:
        raise ValueError(f"{label} terlalu panjang ({len(text)} karakter, maksimal {max_len}).")
    if prompt._BOX.search(text):
        raise ValueError(f"{label} mengandung karakter kotak/ASCII-art yang tidak diizinkan.")
    return text


def _req_list(value, label: str, bounds: tuple[int, int]) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} harus berupa daftar (list).")
    if not bounds[0] <= len(value) <= bounds[1]:
        raise ValueError(f"Jumlah {label} adalah {len(value)}, seharusnya antara {bounds[0]} sampai {bounds[1]}.")
    return value


def _check_markdown_body(text: str, label: str, forbid_headings: bool = False) -> None:
    lines = text.splitlines()
    fence_count = sum(1 for line in lines if line.lstrip().startswith("```"))
    if fence_count % 2 != 0:
        raise ValueError(f"{label} memiliki blok kode (```) yang tidak seimbang.")
    in_fence = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            if forbid_headings and stripped.startswith("#"):
                raise ValueError(f"{label} tidak boleh mengandung heading Markdown (#) di luar blok kode.")
            if prompt._RULE.match(line):
                raise ValueError(f"{label} tidak boleh mengandung garis pemisah (---, ***, ===) di luar blok kode.")


def parse_material_json(raw: str) -> dict:
    """Validasi ketat dan normalisasi JSON bahan ajar; kembalikan dict bersih tanpa field tambahan."""
    import mindmap

    data = mindmap._clean_json(raw)
    title = _req_str(data.get("title"), "Judul materi ('title')", TITLE_MAX)
    audience = _req_str(data.get("audience"), "Sasaran ('audience')", POINT_MAX)

    raw_objectives = _req_list(data.get("objectives"), "tujuan pembelajaran ('objectives')", OBJECTIVES)
    objectives = [
        _req_str(obj, f"Tujuan pembelajaran ke-{i}", POINT_MAX)
        for i, obj in enumerate(raw_objectives, start=1)
    ]

    raw_sections = _req_list(data.get("sections"), "bagian materi ('sections')", SECTIONS)
    sections: list[dict] = []
    seen_headings: set[str] = set()
    for i, sec in enumerate(raw_sections, start=1):
        if not isinstance(sec, dict):
            raise ValueError(f"Bagian ke-{i} harus berupa objek JSON.")
        heading = _req_str(sec.get("heading"), f"Judul bagian ke-{i}", HEADING_MAX)
        heading_key = heading.casefold()
        if heading_key in seen_headings:
            raise ValueError(f"Judul bagian ke-{i} duplikat: '{heading}'.")
        seen_headings.add(heading_key)

        content = _req_str(sec.get("content"), f"Isi bagian ke-{i} ('{heading}')", CONTENT_CHARS[1], CONTENT_CHARS[0])
        _check_markdown_body(content, f"Isi bagian ke-{i} ('{heading}')", forbid_headings=True)

        raw_kps = _req_list(sec.get("key_points"), f"poin penting bagian ke-{i} ('{heading}')", KEY_POINTS)
        key_points = [
            _req_str(kp, f"Poin penting ke-{j} bagian ke-{i}", POINT_MAX)
            for j, kp in enumerate(raw_kps, start=1)
        ]
        sections.append({"heading": heading, "content": content, "key_points": key_points})

    raw_exercises = _req_list(data.get("exercises"), "soal latihan ('exercises')", EXERCISES)
    exercises: list[dict] = []
    for i, ex in enumerate(raw_exercises, start=1):
        if not isinstance(ex, dict):
            raise ValueError(f"Latihan ke-{i} harus berupa objek JSON.")
        question = _req_str(ex.get("question"), f"Pertanyaan latihan ke-{i}", EXERCISE_MAX)
        answer = _req_str(ex.get("answer"), f"Jawaban latihan ke-{i}", EXERCISE_MAX)
        _check_markdown_body(answer, f"Jawaban latihan ke-{i}", forbid_headings=False)
        exercises.append({"question": question, "answer": answer})

    summary = _req_str(data.get("summary"), "Ringkasan ('summary')", SUMMARY_CHARS[1], SUMMARY_CHARS[0])
    _check_markdown_body(summary, "Ringkasan ('summary')", forbid_headings=False)

    return {
        "title": title,
        "audience": audience,
        "objectives": objectives,
        "sections": sections,
        "exercises": exercises,
        "summary": summary,
    }


def generate_material(description: str, model: str, endpoint: str = "openrouter") -> dict:
    """Hasilkan bahan ajar terstruktur dari deskripsi guru; ulangi hingga MAX_ATTEMPTS bila JSON tidak valid."""
    messages = build_messages(description)
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        # LLMError dari llm.chat (jaringan/kuota/autentikasi) sengaja tidak ditangkap agar diteruskan apa adanya.
        raw = llm.chat(model, messages, endpoint=endpoint, json_mode=True, temperature=TEMPERATURE)
        try:
            result = parse_material_json(raw)
            break
        except (ValueError, llm.LLMError) as e:
            last_error = e
            log.warning("materi percobaan %d/%d tidak valid: %s", attempt, MAX_ATTEMPTS, e)
            messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"JSON sebelumnya tidak valid: {e}. Perbaiki dan kirim ulang JSON lengkap.",
                },
            ]
    else:
        raise llm.LLMError(f"Materi tidak valid setelah {MAX_ATTEMPTS} percobaan: {last_error}")
    result["model"] = model
    return result


def to_markdown(data: dict) -> str:
    """Ubah dict bahan ajar tervalidasi menjadi dokumen Markdown siap baca tanpa garis pemisah '---'."""
    blocks: list[str] = [
        f"# {data['title']}",
        f"_Sasaran: {data['audience']}_",
        "## Tujuan Pembelajaran",
        "\n".join(f"{i}. {obj}" for i, obj in enumerate(data["objectives"], start=1)),
    ]

    for i, sec in enumerate(data["sections"], start=1):
        blocks.append(f"## {i}. {sec['heading']}")
        blocks.append(sec["content"])
        blocks.append("**Poin penting:**\n" + "\n".join(f"- {kp}" for kp in sec["key_points"]))

    blocks.append("## Latihan")
    for n, ex in enumerate(data["exercises"], start=1):
        blocks.append(f"**Soal {n}.** {ex['question']}")
        blocks.append(f"**Jawaban:**\n{ex['answer']}")

    blocks.append("## Ringkasan")
    blocks.append(data["summary"])

    return "\n\n".join(blocks) + "\n"


def to_pages(data: dict) -> list[dict]:
    """Pecah bahan ajar menjadi daftar halaman bertipe 'bagian' agar siap diproses chunk.chunk_pages."""
    pages: list[dict] = []
    for i, sec in enumerate(data["sections"], start=1):
        pages.append({
            "number": i,
            "kind": "bagian",
            "title": sec["heading"],
            "text": sec["content"] + "\n\nPoin penting:\n- " + "\n- ".join(sec["key_points"]),
        })

    exercises_text = "\n\n".join(
        f"Soal {n}. {ex['question']}\nJawaban:\n{ex['answer']}"
        for n, ex in enumerate(data["exercises"], start=1)
    )
    pages.append({
        "number": len(pages) + 1,
        "kind": "bagian",
        "title": "Latihan",
        "text": exercises_text,
    })

    objectives_text = "Tujuan Pembelajaran:\n" + "\n".join(
        f"{i}. {obj}" for i, obj in enumerate(data["objectives"], start=1)
    )
    pages.append({
        "number": len(pages) + 1,
        "kind": "bagian",
        "title": "Ringkasan",
        "text": f"{objectives_text}\n\nRingkasan:\n{data['summary']}",
    })
    return pages


def main(argv: list[str] | None = None) -> None:
    import worker

    default_model, default_endpoint = worker._chat_config()
    default_model = default_model or llm.DEFAULT_CHAT_MODEL

    parser = argparse.ArgumentParser(description="Buat bahan ajar terstruktur dari deskripsi guru.")
    parser.add_argument("description", help="deskripsi topik, jenjang, dan fokus materi yang diinginkan")
    parser.add_argument("--model", default=default_model, help=f"model LLM (bawaan: {default_model})")
    parser.add_argument("--endpoint", default=default_endpoint, help=f"endpoint LLM (bawaan: {default_endpoint})")
    parser.add_argument("--json", action="store_true", dest="as_json", help="tampilkan hasil sebagai JSON alih-alih Markdown")
    parser.add_argument("--out", help="simpan hasil ke berkas (opsional)")
    args = parser.parse_args(argv)

    try:
        data = generate_material(args.description, model=args.model, endpoint=args.endpoint)
    except llm.LLMError as e:
        print(f"Gagal: {e}", file=sys.stderr)
        sys.exit(1)

    output = json.dumps(data, ensure_ascii=False, indent=2) + "\n" if args.as_json else to_markdown(data)
    print(output, end="")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"\n[Tersimpan di {args.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
