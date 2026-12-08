"""Pembuat soal pemecahan masalah dari materi guru (Soal Blok v2).

Satu soal = satu cerita masalah + satu tantangan pemrograman yang dapat diselesaikan siswa dengan blok Blockly bebas
(variabel, kondisi, percabangan, perulangan, kembalikan nilai) ATAU kode JavaScript, dinilai dengan kasus uji masukan ->
keluaran. LLM diminta mengeluarkan JSON soal dan tugas kode, lalu modul ini memeriksanya dan mengubahnya ke bentuk yang
disimpan API (challenge: prompt + hint + code + toolbox).
"""
import argparse
import json
import logging
import re
import shutil
import subprocess
import sys

import embed
import llm
import prompt
import store
from assessment import select_chunks
from mindmap import _clean_json

log = logging.getLogger("problem_gen")

TEMPERATURE = 0.6          # cukup bervariasi agar beberapa soal dari materi yang sama tidak kembar
MAX_ATTEMPTS = 3
IDENTIFIER = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]{0,39}$")
MIN_TESTS = 6
MAX_TESTS = 8
MIN_EXAMPLES = 2
MAX_EXAMPLES = 3
MIN_HIDDEN = 2
NODE_TIMEOUT = 10          # detik untuk menjalankan kunci kode guru dengan node
TOOLBOX_GROUPS = ("variabel", "matematika", "logika", "jika", "ulangi", "teks", "daftar")
ALLOWED_TOOLBOX = set(TOOLBOX_GROUPS)

SYSTEM = """Kamu guru informatika yang menyusun soal PEMECAHAN MASALAH untuk siswa SMP/SMA. Siswa membangun programnya sendiri dengan blok Blockly bebas (variabel, kondisi, if / else-if / else, perulangan, kembalikan nilai) ATAU menulis kode JavaScript; keduanya dinilai dari kasus uji masukan -> keluaran.

Langkah kerja:
1. Pilih SATU konsep atau prosedur dari bagian "MATERI" (mis. perulangan, percabangan, urutan langkah, rumus, aturan). Soal harus melatih konsep itu; jangan memakai konsep dari luar materi.
2. Buat cerita masalah sehari-hari yang konkret dan penyelesaiannya memakai konsep tersebut. Cerita 3-6 kalimat dan menyebut SEMUA aturan yang dibutuhkan (batas angka, rumus, syarat).
   Soal berbentuk MASUKAN -> KELUARAN: program menerima masukan (sama dengan parameter fungsi) dan menghasilkan keluaran. Cerita menyebut dengan jelas apa masukannya dan apa keluarannya.
   JANGAN menutup cerita dengan satu nilai tertentu ("tentukan predikat nilai 85"): program harus benar untuk SEMUA masukan; contoh nilai cukup ada di kasus uji.
3. Tulis "prompt": satu kalimat berpola "Diberikan <masukan>, kembalikan <keluaran>." (mis. "Diberikan nilai ujian (0-100), kembalikan predikatnya: A, B, atau C."), dan "hint": satu kalimat petunjuk yang tidak membocorkan jawaban.
4. Susun "code": satu fungsi bernama camelCase bahasa Indonesia (mis. "hitungLangkah") dengan 1-3 parameter, yang MENGEMBALIKAN (return) hasil, bukan mencetaknya.
   - "reference": jawaban lengkap fungsi JavaScript yang benar. Program HARUS bisa diselesaikan dengan blok sederhana: angka, teks, benar/salah (boolean), daftar (array), aritmetika (+ - * / % sisa bagi), perbandingan (==, !=, <, <=, >, >=), logika dan/atau/tidak (&&, ||, !), if / else if / else, ulangi n kali (for), selama (while), untuk i dari a sampai b, untuk setiap item dalam daftar, gabung teks, panjang teks/daftar (.length), dan akses elemen daftar (daftar[i]).
   - DILARANG memerlukan objek/map ({}), metode string selain length/penggabungan (jangan pakai split/slice/replace/toUpperCase), fungsi Math selain aritmetika dasar (jangan pakai Math.max/Math.floor/Math.sqrt), rekursi, atau metode array seperti map/filter/sort/reduce.
5. Susun "tests": 6-8 kasus uji yang mencakup nilai normal DAN nilai batas (mis. tepat 75, 74). Setiap item berbentuk {"args": [...], "expected": ..., "example": bool}. Tandai 2-3 kasus tipikal dengan "example": true (ditampilkan sebagai contoh ke siswa) dan sisanya "example": false (uji tersembunyi). Nilai harus JSON biasa (angka, teks, boolean, array) dan argumen tiap kasus uji tidak boleh kembar.
6. Susun "toolbox": daftar kelompok blok yang dibutuhkan dari TEPAT pilihan ini: "variabel", "matematika", "logika", "jika", "ulangi", "teks", "daftar". Selalu sertakan semua kelompok yang dipakai "reference" (mis. percabangan -> ["variabel", "matematika", "logika", "jika"]; perulangan -> tambah "ulangi"; daftar -> tambah "daftar"; teks -> tambah "teks").

Keluarkan HANYA JSON valid:
{"title": str, "concept": str, "story": str, "prompt": str, "hint": str,
 "code": {"function": str, "params": [str], "reference": str, "tests": [{"args": [any], "expected": any, "example": bool}]},
 "toolbox": [str]}"""


class ProblemGenError(llm.LLMError):
    """LLM menjawab, tetapi isinya tidak bisa dipakai sebagai soal. Pesannya aman untuk guru."""

    def __init__(self, message: str):
        super().__init__(message, kind="invalid_output")

    @property
    def user_message(self) -> str:
        return "AI belum berhasil menyusun soal yang valid dari materi ini. Coba lagi, atau beri fokus topik yang lebih spesifik."


def build_messages(chunks: list[dict], focus: str | None = None, avoid: list[str] | None = None) -> list[dict]:
    selected = select_chunks(chunks)
    material = "\n\n".join(f"{prompt._chunk_header(i, c)}\n{c['text']}" for i, c in enumerate(selected, 1))
    system = SYSTEM
    if avoid:
        system += ("\n\nSOAL YANG SUDAH ADA dari materi ini (buat soal dengan cerita dan konsep/sudut yang berbeda):\n"
                   + "\n".join(f"- {a}" for a in avoid))
    ask = "Susun satu soal pemecahan masalah dari materi di atas."
    if focus:
        ask += f" Fokuskan pada: {focus}."
    return [{"role": "system", "content": f"{system}\n\nMATERI:\n{material}"}, {"role": "user", "content": ask}]


def _text(value, field: str, problems: list[str], limit: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text:
        problems.append(f"{field} kosong")
    elif len(text) > limit:
        problems.append(f"{field} terlalu panjang ({len(text)} karakter, maksimal {limit})")
    return text


def _check_reference(fn: str, reference: str, tests: list[dict]) -> str | None:
    """Jalankan kunci kode guru dengan node (bila ada) dan bandingkan dengan tiap kasus uji. None bila lolos atau node
    tidak tersedia; selain itu alasan penolakannya."""
    node = shutil.which("node")
    if node is None:
        return None
    script = (reference + "\n;(() => { const tests = " + json.dumps(tests) + ";\n"
              "const out = tests.map((t) => { try { return JSON.stringify(" + fn + "(...t.args)) === JSON.stringify(t.expected); }"
              " catch (e) { return false; } });\n"
              "console.log(JSON.stringify(out)); })();\n")
    try:
        done = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=NODE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "code.reference terlalu lama dijalankan"
    if done.returncode != 0:
        return "code.reference tidak bisa dijalankan: " + (done.stderr.strip().splitlines() or ["galat"])[-1][:200]
    try:
        passed = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return "code.reference tidak menghasilkan keluaran"
    wrong = [i + 1 for i, ok in enumerate(passed) if not ok]
    return f"code.reference tidak lolos kasus uji {wrong}" if wrong else None


def _parse_tests(raw_tests, param_count: int, problems: list[str]) -> list[dict]:
    """Validasi daftar kasus uji dan deteksi argumen duplikat."""
    tests: list[dict] = []
    seen_args: set[str] = set()
    for i, t in enumerate(raw_tests if isinstance(raw_tests, list) else [], 1):
        if not isinstance(t, dict) or not isinstance(t.get("args"), list) or "expected" not in t:
            problems.append(f"code.tests[{i}] harus {{args, expected, example}}")
            continue
        if len(t["args"]) != param_count:
            problems.append(f"code.tests[{i}].args harus berisi {param_count} argumen")
            continue
        args_key = json.dumps(t["args"], sort_keys=True, ensure_ascii=False)
        if args_key in seen_args:
            problems.append(f"code.tests[{i}].args duplikat dengan kasus uji lain")
            continue
        seen_args.add(args_key)
        tests.append({"args": t["args"], "expected": t["expected"], "example": bool(t.get("example"))})
    return tests


def _code_task(raw, problems: list[str]) -> dict | None:
    """Tugas pemrograman: {fn, params, starter, reference, tests}. Kesalahan dicatat di problems."""
    if not isinstance(raw, dict):
        problems.append("code harus berupa objek")
        return None
    fn = str(raw.get("function") or raw.get("fn") or "").strip()
    if not IDENTIFIER.match(fn):
        problems.append("code.function harus nama fungsi JavaScript")
        return None
    params = raw.get("params") if isinstance(raw.get("params"), list) else []
    params = [str(p).strip() for p in params]
    if not 1 <= len(params) <= 3 or not all(IDENTIFIER.match(p) for p in params) or len(set(params)) != len(params):
        problems.append("code.params harus 1-3 nama parameter yang berbeda")
        return None
    reference = str(raw.get("reference") or "").strip()
    if fn not in reference or "return" not in reference:
        problems.append("code.reference harus fungsi lengkap yang memakai return")
        return None
    before = len(problems)
    tests = _parse_tests(raw.get("tests"), len(params), problems)
    if not MIN_TESTS <= len(tests) <= MAX_TESTS:
        problems.append(f"code.tests harus berisi {MIN_TESTS}-{MAX_TESTS} kasus uji")
        return None
    examples = sum(1 for t in tests if t["example"])
    hidden = len(tests) - examples
    if not MIN_EXAMPLES <= examples <= MAX_EXAMPLES:
        problems.append(f"code.tests harus memiliki {MIN_EXAMPLES}-{MAX_EXAMPLES} contoh (example: true)")
    if hidden < MIN_HIDDEN:
        problems.append(f"code.tests harus memiliki minimal {MIN_HIDDEN} kasus tersembunyi (example: false)")
    if len(problems) > before:
        return None
    failed = _check_reference(fn, reference, tests)
    if failed:
        problems.append(failed)
        return None
    starter = f"function {fn}({', '.join(params)}) {{\n  // tulis kodemu di sini\n  \n}}\n"
    return {"fn": fn, "params": params, "starter": starter, "reference": reference + "\n", "tests": tests}


def _toolbox(raw, reference: str, problems: list[str]) -> list[str]:
    """Saring kelompok blok toolbox ke 7 nama yang diizinkan, hapus duplikat, dan lengkapi sesuai reference."""
    groups: list[str] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, str):
            continue
        name = item.strip().lower()
        if name in ALLOWED_TOOLBOX and name not in groups:
            groups.append(name)
    if not groups:
        problems.append("toolbox harus berisi minimal satu kelompok blok yang valid")
        return []
    if re.search(r"\b(if|else)\b", reference):
        for name in ("jika", "logika"):
            if name not in groups:
                groups.append(name)
    if re.search(r"\b(for|while)\b", reference) and "ulangi" not in groups:
        groups.append("ulangi")
    if "variabel" not in groups:
        groups.append("variabel")
    return groups


def parse_problem_json(raw: str, require_code: bool = True) -> dict:
    """Validasi JSON dari LLM dan ubah ke {title, story, concept, challenge} untuk API. ProblemGenError bila tidak layak.
    Parameter require_code dipertahankan untuk kompatibilitas; tugas kode selalu wajib valid."""
    try:
        data = _clean_json(raw)
    except llm.LLMError as e:
        raise ProblemGenError(str(e)) from e
    if not isinstance(data, dict):
        raise ProblemGenError("JSON harus berupa objek")
    problems: list[str] = []
    title = _text(str(data.get("title") or "")[:120], "title", problems, 120)
    story = re.sub(r"[ \t]+", " ", str(data.get("story") or "")).strip()[:4000]
    if len(story) < 40:
        problems.append("story terlalu pendek")
    prompt_text = _text(data.get("prompt"), "prompt", problems, 500)
    hint = re.sub(r"\s+", " ", str(data.get("hint") or "")).strip()[:500]
    code_problems: list[str] = []
    code = _code_task(data.get("code"), code_problems)
    raw_ref = str(data["code"].get("reference") or "") if isinstance(data.get("code"), dict) else ""
    toolbox = _toolbox(data.get("toolbox"), code["reference"] if code else raw_ref, problems)
    if problems or code_problems:
        raise ProblemGenError("; ".join((problems + code_problems)[:8]))
    challenge = {"prompt": prompt_text, "hint": hint, "code": code, "toolbox": toolbox}
    return {"title": title, "story": story, "concept": str(data.get("concept") or "").strip()[:200], "challenge": challenge}


def generate_problem(chunks: list[dict], focus: str | None = None, avoid: list[str] | None = None,
                     model: str | None = None, endpoint: str = "local") -> dict:
    """Satu soal pemecahan masalah dari materi. avoid: judul/konsep soal lain dari materi yang sama."""
    if not chunks:
        raise ProblemGenError("Tidak ada materi untuk dibuat soal.")
    used_model = llm.resolve_model(model or llm.DEFAULT_CHAT_MODEL)
    messages = build_messages(chunks, focus, avoid)
    log.info("soal blok: %d chunk, %d karakter prompt, fokus=%s", len(chunks), len(messages[0]["content"]), focus or "-")
    last_error: llm.LLMError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = llm.chat(used_model, messages, endpoint=endpoint, json_mode=True, temperature=TEMPERATURE)
        try:
            result = parse_problem_json(raw)
            result["model"] = used_model
            return result
        except ProblemGenError as e:
            last_error = e
            log.warning("soal blok percobaan %d/%d ditolak: %s", attempt, MAX_ATTEMPTS, e)
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"JSON ditolak: {e}. Perbaiki dan keluarkan ulang JSON lengkap sesuai aturan."},
            ]
    raise last_error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Buat satu soal pemecahan masalah dari materi sebuah chat di Postgres.")
    parser.add_argument("--chat", required=True, help="UUID chat (materi) di Postgres")
    parser.add_argument("--focus", help="topik yang difokuskan (opsional)")
    parser.add_argument("--model", default=embed.FINAL_MODEL, help=f"model embedding (bawaan: {embed.FINAL_MODEL})")
    parser.add_argument("--chat-model", help=f"model LLM (bawaan: {llm.DEFAULT_CHAT_MODEL})")
    parser.add_argument("--endpoint", default="local")
    args = parser.parse_args(argv)
    try:
        with store.connect(autocommit=True) as conn:
            chunks = store.retrieve_all(conn, args.chat, args.model)
        result = generate_problem(chunks, args.focus, model=args.chat_model, endpoint=args.endpoint)
    except (store.StoreError, llm.LLMError) as e:
        sys.exit(f"Gagal: {e}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
