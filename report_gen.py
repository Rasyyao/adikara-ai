"""Umpan balik AI untuk guru tentang satu sesi kelas yang sudah selesai.

API menyimpan ringkasan hasil sesi (class_reports.input: kuis, soal yang paling banyak salah beserta jawaban salah
yang paling sering dipilih, topik lemah, siswa yang perlu dibantu, siswa yang tidak hadir) lalu mengantrekan job
generate_report, otomatis saat guru mengakhiri sesi atau saat guru memintanya lagi.
Modul ini meminta LLM menafsirkan angka-angka itu menjadi umpan balik yang bisa langsung dipakai guru, lalu
memeriksa bentuk JSON-nya (lihat ReportFeedback di apps/api/src/services/teacher/insights.service.ts).
"""
import json
import re

import llm
from mindmap import _clean_json

TEMPERATURE = 0.3          # tafsiran data: cukup stabil, tidak mengarang
MAX_ATTEMPTS = 3
MAX_ITEMS = 6
MAX_PRACTICE_QUESTIONS = 4
PRACTICE_OPTIONS = 4
ANSWER_KEYS = ("A", "B", "C", "D")
MIN_SUMMARY_CHARS = 20
MAX_SUMMARY_CHARS = 2000
MAX_DATA_NOTE_CHARS = 400
MAX_OPTION_CHARS = 300
MAX_QUESTION_CHARS = 600
MAX_EXPLANATION_CHARS = 800
PERCENT_TOLERANCE = 1

_PERCENT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_OPTION_PREFIX = re.compile(r"^\s*(?:\(?[A-Da-d][.):]|\([A-Da-d]\))\s+")

SYSTEM = """Kamu konsultan pembelajaran yang membantu guru informatika SMP/SMA membaca hasil SATU SESI kelas yang baru selesai.
Kamu menerima DATA SESI dalam JSON (angka rate 0-1: 0.5 berarti 50%). Tugasmu menjelaskan DI MANA siswa paling banyak gagal,
MENGAPA kemungkinan besar mereka gagal, dan APA yang sebaiknya Bapak/Ibu lakukan.

Aturan:
- Hanya pakai fakta dari DATA SESI. Jangan mengarang siswa, soal, topik, atau angka yang tidak ada.
- Data hanya mencakup satu pertemuan. Jangan menyimpulkan tren, kebiasaan, atau perkembangan antarpertemuan (mis. "sering tidak hadir", "nilainya menurun").
- `absent` berisi siswa yang tidak mengikuti sesi ini (tidak bergabung atau dikeluarkan dari sesi); sarankan cara menyusul materinya, jangan menilai pemahamannya.
- Bahasa Indonesia yang jelas dan hangat, ditujukan kepada guru ("Bapak/Ibu").
- Jangan memakai nama field atau istilah Inggris dari DATA SESI di teks (tulis "tingkat benar", bukan "correct rate"; "kehadiran", bukan "participation rate").
- Penamaan topik (`focus_topics[].topic`): namai setiap topik fokus berdasarkan KONSEP yang diuji oleh `sample_questions`-nya (mis. "Variabel dan konstanta"), diikuti label halaman dalam tanda kurung bila `page_label` berupa halaman (mis. "Variabel dan konstanta (Halaman 7-9)"). Jangan pernah memakai label halaman saja sebagai nama topik.
- Ukuran sampel: bila `students_submitted < 5` atau suatu soal punya `answered < 5`, tulis temuan dengan hati-hati (mis. "baru 1 siswa menjawab soal ini…"), jangan pernah menggeneralisasi ke "seluruh kelas", dan isi `data_note` dengan satu kalimat yang menyatakan data masih sedikit; selain itu isi `data_note` dengan string kosong "".
- Miskonsepsi (`questions[].misconception`): rumuskan sebagai "Kemungkinan siswa mengira …" berdasarkan TEKS `most_picked_wrong.answer`, lalu jelaskan singkat mengapa anggapan itu keliru.
- Persentase: hanya pakai persentase yang berasal dari DATA SESI (nilai `*rate` × 100 dibulatkan, `average_percent`, atau rasio `wrong`/`answered` dan benar/`answered`). Jangan menghitung atau mengarang persentase lain.
- Ringkas dan padat: `summary` 2-3 kalimat; `finding` 1 kalimat; `suggestion` maksimal 2 kalimat; `reason` 1 kalimat; `action` 1 kalimat.
- Saran harus konkret dan bisa langsung dilakukan di pertemuan berikutnya, bukan nasihat umum.
- Siswa (`students`, maks 6 entri): hanya sebut nama yang ada di `allowed_names`. Siswa dengan `reason` dan `action` yang sama digabung ke SATU entri dengan nama dipisahkan ", " (mis. "Dimas Pratama, Fajar Nugroho").
- Soal latihan (`practice_questions`, maks 4): buat satu soal pilihan ganda BARU per konsep yang paling banyak salah, menyasar miskonsepsinya:
  - `options`: tepat 4 teks pilihan jawaban (hanya teks, TANPA awalan "A.", "B.", dst.), tepat satu benar, dan satu pengecoh harus mencerminkan miskonsepsi tersebut;
  - `answer`: huruf "A", "B", "C", atau "D" sesuai posisi jawaban benar;
  - `explanation`: jelaskan mengapa jawaban benar itu tepat dan mengapa pilihan miskonsepsi itu salah;
  - `misconception`: sebut miskonsepsi yang disasar secara singkat;
  - gunakan bahasa pemrograman sesuai materi di DATA SESI; jangan pernah menyalin soal yang ada di DATA SESI.

Keluarkan HANYA JSON valid:
{"summary": str,
 "data_note": str,
 "focus_topics": [{"topic": str, "finding": str, "suggestion": str}],
 "questions": [{"question": str, "misconception": str, "suggestion": str}],
 "students": [{"name": str, "reason": str, "action": str}],
 "next_steps": [str],
 "practice_questions": [{"topic": str, "question": str, "options": [str, str, str, str], "answer": "A"|"B"|"C"|"D", "explanation": str, "misconception": str}]}"""


class ReportGenError(llm.LLMError):
    """LLM menjawab, tetapi isinya tidak bisa dipakai. Pesannya aman untuk guru."""

    def __init__(self, message: str):
        super().__init__(message, kind="invalid_output")

    @property
    def user_message(self) -> str:
        return "AI belum berhasil menyusun analisis sesi. Coba lagi beberapa saat lagi."


def build_messages(data: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "DATA SESI:\n" + json.dumps(data, ensure_ascii=False, indent=1)
         + "\n\nSusun umpan balik untuk guru sesuai format."},
    ]


def _s(value, limit: int = 600) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _norm_text(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _items(value, keys: tuple[str, ...], required: str) -> list[dict]:
    out = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, dict):
            row = {k: _s(item.get(k)) for k in keys}
            if row[required]:
                out.append(row)
    return out[:MAX_ITEMS]


def _allowed_percents(data: dict) -> set[int]:
    """Kumpulan persentase bulat yang berasal dari DATA SESI (0 dan 100 selalu diperbolehkan)."""
    allowed = {0, 100}

    def walk(obj) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str) and _is_num(v):
                    if k.endswith("rate") and 0 <= v <= 1:
                        allowed.add(round(v * 100))
                    elif k == "average_percent" and 0 <= v <= 100:
                        allowed.add(round(v))
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    for section in ("hardest_questions", "topics"):
        rows = data.get(section)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            answered, wrong = row.get("answered"), row.get("wrong")
            if _is_num(answered) and answered > 0 and _is_num(wrong):
                allowed.add(round(100 * wrong / answered))
                allowed.add(round(100 * (answered - wrong) / answered))
    return allowed


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


def _validate_percents(report: dict, data: dict) -> None:
    allowed = _allowed_percents(data)
    bad: list[str] = []
    # soal latihan adalah konten baru (bisa memuat operator modulo seperti `10 % 3`), bukan klaim tentang data sesi
    claims = {k: v for k, v in report.items() if k != "practice_questions"}
    for text in _iter_strings(claims):
        for match in _PERCENT_RE.finditer(text):
            value = float(match.group(1).replace(",", "."))
            if not any(abs(value - ok) <= PERCENT_TOLERANCE for ok in allowed):
                token = f"{match.group(1)}%"
                if token not in bad:
                    bad.append(token)
    if bad:
        allowed_str = ", ".join(f"{p}%" for p in sorted(allowed))
        raise ReportGenError(
            f"persentase tidak sesuai DATA SESI: {', '.join(bad)} (yang diperbolehkan: {allowed_str})"
        )


def _allowed_names(data: dict) -> set[str]:
    raw = data.get("allowed_names")
    if isinstance(raw, list):
        return {_norm_text(n) for n in raw if isinstance(n, str) and n.strip()}
    names: set[str] = set()
    for key in ("students_needing_help", "absent"):
        entries = data.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            name = entry.get("name") if isinstance(entry, dict) else entry
            if isinstance(name, str) and name.strip():
                names.add(_norm_text(name))
    return names


def _validate_students(students: list[dict], data: dict) -> None:
    if not students:
        return
    allowed = _allowed_names(data)
    unknown: list[str] = []
    for entry in students:
        parts = [p.strip() for p in entry["name"].split(",") if p.strip()]
        if not parts:
            raise ReportGenError("nama siswa tidak boleh kosong")
        for part in parts:
            if _norm_text(part) not in allowed and part not in unknown:
                unknown.append(part)
    if unknown:
        raise ReportGenError(f"nama siswa tidak ada di DATA SESI: {', '.join(unknown)}")


def _input_questions(data: dict | None) -> set[str]:
    if not isinstance(data, dict):
        return set()
    raw = data.get("hardest_questions")
    if not isinstance(raw, list):
        return set()
    return {
        _norm_text(q["question"])
        for q in raw
        if isinstance(q, dict) and isinstance(q.get("question"), str) and q["question"].strip()
    }


def _parse_practice_item(item, idx: int, forbidden: set[str]) -> dict:
    if not isinstance(item, dict):
        raise ReportGenError(f"practice_questions[{idx}] harus berupa objek")
    raw_question = item.get("question")
    question = _s(raw_question, MAX_QUESTION_CHARS)
    if not question:
        raise ReportGenError(f"pertanyaan practice_questions[{idx}] kosong")
    if forbidden and (_norm_text(raw_question) in forbidden or _norm_text(question) in forbidden):
        raise ReportGenError(f"practice_questions[{idx}] menyalin soal dari DATA SESI: '{question}'")
    raw_options = item.get("options")
    if not isinstance(raw_options, list) or len(raw_options) != PRACTICE_OPTIONS:
        found = len(raw_options) if isinstance(raw_options, list) else "bukan daftar"
        raise ReportGenError(
            f"practice_questions[{idx}] harus punya tepat {PRACTICE_OPTIONS} pilihan, ditemukan {found}"
        )
    options = [_s(_OPTION_PREFIX.sub("", "" if o is None else str(o)), MAX_OPTION_CHARS) for o in raw_options]
    if any(not o for o in options):
        raise ReportGenError(f"practice_questions[{idx}] memiliki pilihan kosong")
    if len({o.casefold() for o in options}) != PRACTICE_OPTIONS:
        raise ReportGenError(f"practice_questions[{idx}] memiliki pilihan yang duplikat")
    raw_answer = item.get("answer")
    answer = str(raw_answer or "").strip().upper()
    if answer not in ANSWER_KEYS:
        raise ReportGenError(
            f"jawaban practice_questions[{idx}] tidak valid: '{raw_answer}' (harus A, B, C, atau D)"
        )
    explanation = _s(item.get("explanation"), MAX_EXPLANATION_CHARS)
    if not explanation:
        raise ReportGenError(f"penjelasan practice_questions[{idx}] kosong")
    return {
        "topic": _s(item.get("topic")),
        "question": question,
        "options": options,
        "answer": answer,
        "explanation": explanation,
        "misconception": _s(item.get("misconception")),
    }


def _parse_practice_questions(value, data: dict | None) -> list[dict]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ReportGenError("practice_questions harus berupa daftar")
    forbidden = _input_questions(data)
    return [_parse_practice_item(item, idx, forbidden) for idx, item in enumerate(value[:MAX_PRACTICE_QUESTIONS], start=1)]


def parse_report_json(raw: str, data: dict | None = None) -> dict:
    """Validasi JSON dari LLM; ReportGenError bila tidak layak dipakai."""
    try:
        parsed = _clean_json(raw)
    except llm.LLMError as e:
        raise ReportGenError(str(e)) from e
    summary = _s(parsed.get("summary"), MAX_SUMMARY_CHARS)
    if len(summary) < MIN_SUMMARY_CHARS:
        raise ReportGenError("summary kosong atau terlalu pendek")
    raw_steps = parsed.get("next_steps")
    report = {
        "summary": summary,
        "data_note": _s(parsed.get("data_note"), MAX_DATA_NOTE_CHARS),
        "focus_topics": _items(parsed.get("focus_topics"), ("topic", "finding", "suggestion"), "topic"),
        "questions": _items(parsed.get("questions"), ("question", "misconception", "suggestion"), "question"),
        "students": _items(parsed.get("students"), ("name", "reason", "action"), "name"),
        "next_steps": [s for s in (_s(x) for x in (raw_steps if isinstance(raw_steps, list) else [])) if s][:MAX_ITEMS],
        "practice_questions": _parse_practice_questions(parsed.get("practice_questions"), data),
    }
    if not (report["focus_topics"] or report["questions"] or report["next_steps"]):
        raise ReportGenError("tidak ada temuan atau saran")
    if isinstance(data, dict):
        _validate_students(report["students"], data)
        _validate_percents(report, data)
    return report


def generate_report(data: dict, model: str, endpoint: str = "local") -> dict:
    messages = build_messages(data)
    last_error: llm.LLMError | None = None
    for _ in range(MAX_ATTEMPTS):
        raw = llm.chat(model, messages, endpoint=endpoint, json_mode=True, temperature=TEMPERATURE)
        try:
            return parse_report_json(raw, data)
        except ReportGenError as e:
            last_error = e
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"JSON ditolak: {e}. Perbaiki dan keluarkan ulang JSON lengkap sesuai format."},
            ]
    assert last_error is not None
    raise last_error
