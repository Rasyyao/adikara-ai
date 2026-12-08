"""Visualisasi konsep: diagram terstruktur (JSON) yang digambar papan tulis sebagai bentuk, bukan teks.

Enam tata letak, dipilih sesuai konsepnya:
- concept: penjelasan konsep menggunakan analogi manusia sehari-hari dalam bentuk kartu (mis. variabel = gelas & air)
- comparison: kartu-kartu perbedaan / perbandingan dua sampai empat hal berdampingan (mis. boolean vs int)
- timeline: urutan peristiwa atau tahap
- flow: HANYA untuk alur/proses/algoritma yang memiliki percabangan (decision) atau perulangan
- trace: simulasi jalannya baris kode langkah demi langkah
- illustration: gambar ilustrasi analogi guru + kartu pemetaan benda ke konsep pemrograman
Isi berasal dari percakapan dan materi; bentuknya divalidasi di sini agar papan tidak menerima diagram rusak.
"""
import logging
import re

import llm
from mindmap import _clean_json, _material_text

log = logging.getLogger("visualize")

TEMPERATURE = 0.2
MAX_ATTEMPTS = 2
TYPES = ("concept", "comparison", "timeline", "flow", "trace", "illustration")
_TYPE_ALIASES = {
    "flowchart": "flow",
    "diagram": "flow",
    "compare": "comparison",
    "perbandingan": "comparison",
    "konsep": "concept",
    "analogy": "concept",
    "analogi": "concept",
    "cards": "concept",
    "simulation": "trace",
    "simulasi": "trace",
    "code": "trace",
    "ilustrasi": "illustration",
    "picture": "illustration",
    "gambar": "illustration",
}
NODE_KINDS = ("start", "step", "decision", "end")
FLOW_NODES = (3, 14)
TIMELINE_ITEMS = (3, 8)
COMPARE_COLUMNS = (2, 4)
CONCEPT_COLUMNS = (2, 5)
COMPARE_POINTS = (2, 6)
MAPPING_ITEMS = (2, 5)
SCENE_MAX = 600
IMAGE_ATTEMPTS = 2
IMAGE_STYLE = (
    "Flat vector educational illustration, friendly, bright colours, plain white background, "
    "focus only on the described objects with minimal background, no classroom scenery unless described, "
    "absolutely no text, letters, numbers, labels, brand names or watermarks; "
    "packaging and signs are plain with no printed words."
)
LABEL_MAX = 48
DETAIL_MAX = 120
HISTORY_MESSAGES = 6
HISTORY_CHARS = 1500

# "visualisasi", "visualisasikan", "diagram", "flowchart", "bagan", "linimasa", "timeline"
_REQUEST = re.compile(r"\b(visuali[sz]\w*|diagram|flow\s?chart|bagan|linimasa|timeline)\b", re.IGNORECASE)

_EXPLICIT_FLOW = re.compile(
    r"\b(flow\s?chart|diagram\s+alur|bagan\s+alur|alur\s+(eksekusi|program|kode|algoritma|kerja|proses)|"
    r"percabangan|if\s*[-/]?\s*else|switch\s*[-/]?\s*case|perulangan|loop(?:ing)?|for\s+loop|while\s+loop|"
    r"simulasi\s+kode|type\s+[\"']trace[\"'])\b",
    re.IGNORECASE,
)
_CONCEPT_OR_COMPARE = re.compile(
    r"\b(perbedaan|bedanya|bandingkan|perbandingan|versus|vs|macam-macam|jenis-jenis|"
    r"tipe\s+data|data\s+type|boolean|bool|integer|int|float|double|string|char|"
    r"variabel|variable|konstanta|constant|pengertian|definisi|analogi|perumpamaan|konsep)\b",
    re.IGNORECASE,
)
_ANALOGY = re.compile(
    r"\b(analogi\w*|perumpamaan|ibarat\w*|diibaratkan|ilustrasi\w*|gambar(?:kan|lah)?|seperti|mirip|layaknya)\b",
    re.I,
)
_STRONG_ANALOGY = re.compile(
    r"\b(analogi\w*|perumpamaan|ibarat\w*|diibaratkan|ilustrasi\w*|gambar(?:kan|lah)?|layaknya)\b",
    re.I,
)
_TEACHER_COMPARE = re.compile(
    r"\b(seperti|ibarat\w*|diibaratkan|mirip|layaknya|sama dengan)\b",
    re.I,
)
_LEAD_REQUEST = re.compile(
    r"^(?:tolong\s+)?(?:visualisasikan|buat(?:kan)?\s+visualisasi(?:\s*\([^)]*\))?|gambarkan)\s*:?\s*",
    re.I,
)

VISUAL_SYSTEM = f"""Kamu membuat satu visualisasi pembelajaran untuk papan tulis kelas. Gambarkan konsep yang sedang dibahas pada PERCAKAPAN (terutama penjelasan terakhir) atau yang diminta pengguna. Isinya dari percakapan dan bagian "MATERI", dilengkapi perumpamaan/analogi manusia sehari-hari yang mudah dipahami siswa pemula.

ATURAN PEMILIHAN TYPE (SANGAT PENTING):
1. "concept" — PILIH INI untuk menjelaskan suatu KONSEP / PENGERTIAN dengan ANALOGI MANUSIA sehari-hari (misalnya: konsep variabel diibaratkan gelas berlabel & air di dalamnya; konsep tipe data diibaratkan berbagai wadah penyimpanan di rumah; konsep fungsi diibaratkan mesin blender; konsep array diibaratkan deretan loker bernomor; atau konsep umum di luar kode). Analogi bergambar ditangani di jalur terpisah; "concept" tetap untuk penjelasan berbentuk kartu. JANGAN gunakan "flow" untuk menjelaskan konsep!
2. "comparison" — PILIH INI untuk menjelaskan PERBEDAAN / PERBANDINGAN antara {COMPARE_COLUMNS[0]}-{COMPARE_COLUMNS[1]} hal atau membedakan jenis-jenis konsep (misalnya: perbedaan tipe data boolean vs int, macam-macam tipe data int/float/string/bool, perbedaan for vs while, dll.) dalam bentuk kartu-kartu perbedaan berdampingan lengkap dengan analogi manusianya. JANGAN gunakan "flow" untuk membandingkan!
3. "timeline" — PILIH INI untuk urutan peristiwa, sejarah, atau tahapan searah waktu.
4. "flow" — PILIH INI HANYA bila pengguna secara spesifik meminta diagram alur (flowchart), langkah algoritma, logika percabangan (if/else, switch-case), atau alur perulangan (loop). DILARANG KERAS memakai "flow" untuk menjelaskan tipe data, konsep variabel, definisi, atau perbandingan!
5. "trace" — PILIH INI HANYA bila pengguna meminta simulasi eksekusi baris demi baris kode (type "trace").

Keluarkan HANYA JSON valid sesuai type yang dipilih:

type "concept" (Visualisasi Konsep & Analogi Manusia — {CONCEPT_COLUMNS[0]}-{CONCEPT_COLUMNS[1]} kartu bagian konsep):
{{"type": "concept", "title": str, "intro": str, "analogy": str, "columns": [{{"icon": "🥛", "title": str, "subtitle": "Analogi: ...", "points": [str]}}]}}
- "intro": penjelasan pengantar singkat (2-3 kalimat) yang menjelaskan konsep tersebut dengan bahasa manusia sehari-hari.
- "analogy": WAJIB 1-2 kalimat perumpamaan nyata dari kehidupan sehari-hari manusia (contoh: untuk variabel gunakan analogi gelas berlabel nama dan air/minuman di dalamnya; untuk tipe data gunakan analogi wadah khusus seperti toples angka bulat vs saklar lampu on/off).
- "columns": {CONCEPT_COLUMNS[0]}-{CONCEPT_COLUMNS[1]} kartu yang memecah konsep & analoginya (mis. Kartu 1: Label Gelas = Nama Variabel, Kartu 2: Wadah Gelas = Ruang Memori, Kartu 3: Air di Dalamnya = Nilai Data yang Bisa Diganti). Setiap kartu punya "icon" (1 emoji), "title", "subtitle" (padanan analoginya), dan "points" ({COMPARE_POINTS[0]}-{COMPARE_POINTS[1]} poin penjelasan).

type "comparison" (Kartu Perbedaan Antar-Konsep — {COMPARE_COLUMNS[0]}-{COMPARE_COLUMNS[1]} kartu berdampingan):
{{"type": "comparison", "title": str, "intro": str, "analogy": str, "columns": [{{"icon": "🔢", "title": str, "subtitle": "Analogi: ...", "points": [str]}}]}}
- "intro": ringkasan perbedaan utama (2-3 kalimat) yang ramah pemula.
- "analogy": WAJIB 1-2 kalimat perumpamaan sehari-hari yang membedakan hal-hal tersebut (mis. int ibarat toples hitung benda utuh, sedangkan boolean ibarat saklar lampu yang hanya bisa Nyala/Mati).
- "columns": {COMPARE_COLUMNS[0]}-{COMPARE_COLUMNS[1]} kartu berdampingan, masing-masing punya "icon" (1 emoji), "title" (nama konsep/tipe data), "subtitle" (analogi bendanya), dan "points" ({COMPARE_POINTS[0]}-{COMPARE_POINTS[1]} poin perbandingan sejajar: wujud/fungsi, analogi manusia, kapan dipakai, dan contoh nyata).

type "timeline":
{{"type": "timeline", "title": str, "intro": str, "analogy": str, "items": [{{"label": str, "detail": str}}]}}   ({TIMELINE_ITEMS[0]}-{TIMELINE_ITEMS[1]} item, berurutan)

type "flow" (HANYA untuk alur algoritma / percabangan / perulangan):
{{"type": "flow", "title": str, "analogy": str, "code": str, "nodes": [{{"id": "n1", "kind": "start|step|decision|end", "label": str}}], "edges": [{{"from": "n1", "to": "n2", "label": str}}]}}
- "code": WAJIB menyertakan kode program nyata (real code, BUKAN pseudocode bahasa buatan; gunakan sintaks nyata misal JavaScript, C#, atau Python yang sesuai dengan materi) berupa 3-10 baris kode yang bersih dan dapat ditracing/dijalankan.
- "nodes" dan "edges": Diagram alur (flowchart) TETAP ADA dan merepresentasikan visual alur eksekusi dari kode program tersebut.
- {FLOW_NODES[0]}-{FLOW_NODES[1]} node; tepat 1 node "start" (label "Mulai" atau pemicunya), minimal 1 node "end".
- "decision" berupa pertanyaan kondisi ya/tidak (mis. "i < 5?"); WAJIB punya minimal 2 edge keluar, masing-masing dengan "label" ("Ya", "Tidak").
- Perulangan: edge kembali ke node sebelumnya (decision), dengan "label" bila perlu. Setiap node harus bisa dicapai dari "start".
- Percabangan if/else: setelah kedua cabang selesai, sambungkan KEDUANYA ke satu node langkah yang sama (cabang bertemu lagi), baru ke "end". Label edge cabang "Ya"/"Tidak" (atau "Benar"/"Salah").
- Label decision berupa ekspresi singkat yang diakhiri "?" (maksimal 28 karakter, misal: "i >= 1?"), label step maksimal 32 karakter (misal: "i = 100", "cetak i"), dan keduanya mencerminkan operasi kode nyata.

type "trace" (HANYA bila diminta simulasi baris kode):
{{"type": "trace", "title": str, "analogy": str, "thing": str, "icon": "📦", "code": ["baris 1", "baris 2"], "steps": [{{"line": 1, "say": str, "vars": {{"nama": "nilai"}}, "output": str}}]}}

Aturan teks: "label" dan "title" singkat (maksimal {LABEL_MAX} karakter), "detail", "subtitle", dan poin satu kalimat pendek (maksimal {DETAIL_MAX} karakter). Bahasa Indonesia."""

ILLUSTRATION_SYSTEM = f"""Kamu mengubah analogi untuk konsep yang sedang dibahas menjadi SATU rencana gambar untuk papan tulis kelas. Isinya berasal dari PERCAKAPAN dan MATERI. Jika guru menulis analoginya sendiri (diberikan di pesan pengguna sebagai "ANALOGI GURU"), gunakan analogi itu PERSIS seperti yang diminta: jangan menggantinya dengan analogi lain; kamu hanya boleh melengkapi detail yang cocok dengannya.

Keluarkan HANYA JSON valid:
{{"type": "illustration", "title": str, "analogy": str, "intro": str, "scene": str, "mapping": [{{"thing": str, "means": str, "detail": str}}], "code": str}}

Aturan setiap kolom:
- "title": judul singkat dalam bahasa Indonesia (maksimal {LABEL_MAX} karakter).
- "analogy": 1-2 kalimat dalam bahasa Indonesia (gunakan analogi guru sendiri bila diberikan di ANALOGI GURU).
- "intro": 2-3 kalimat dalam bahasa Indonesia yang menjelaskan konsep secara sederhana untuk pemula.
- "scene": WAJIB dalam BAHASA INGGRIS, deskripsi konkret tentang apa yang digambar: benda sehari-hari dan aksinya dari kiri ke kanan agar siswa pemula melihat analoginya (mis. "A hand pours water from a jug into an empty glass; next to it, a second glass's old orange juice is poured away and replaced with water"). Deskripsikan benda dan aksi saja — JANGAN pernah meminta teks, label, huruf, atau angka di dalam gambar. Maksimal {SCENE_MAX} karakter.
- "mapping": {MAPPING_ITEMS[0]}-{MAPPING_ITEMS[1]} pasangan yang menghubungkan benda di gambar ("thing", bahasa Indonesia, mis. "Gelas") ke ide pemrogramannya ("means", mis. "Variabel"), dengan "detail" satu kalimat pendek. Label ("thing", "means") maksimal {LABEL_MAX} karakter, "detail" maksimal {DETAIL_MAX} karakter.
- "code": 2-8 baris KODE NYATA dalam bahasa pemrograman dari materi/percakapan (bawaan JavaScript) yang menunjukkan konsep sesuai analoginya. Tunjukkan SETIAP langkah analogi secara berurutan, satu baris per langkah, dengan komentar singkat bahasa Indonesia (mis. `let gelas = "air";   // gelas diisi air` lalu `gelas = "jus";   // air lama dibuang, diganti jus` lalu `console.log(gelas); // "jus"`). String kosong "" jika kode tidak cocok dengan konsepnya.
- Gunakan bahasa Indonesia untuk semua kolom kecuali "scene"."""


def wants_visual(text: str) -> bool:
    return bool(_REQUEST.search(text))


def wants_illustration(text: str) -> bool:
    """True bila permintaan guru meminta ilustrasi/analogi (bukan flowchart eksplisit)."""
    req = _clean_user_request(text)
    if _EXPLICIT_FLOW.search(req) or not _ANALOGY.search(req):
        return False
    # "seperti"/"mirip" saja cukup hanya bila pesan juga meminta visualisasi
    return bool(_STRONG_ANALOGY.search(req)) or wants_visual(text)


def teacher_analogy(text: str) -> str | None:
    """Ambil perbandingan buatan guru sendiri dari permintaan (maksimal 240 karakter), atau None."""
    req = _clean_user_request(text)
    if not _TEACHER_COMPARE.search(req):
        return None
    cleaned = _LEAD_REQUEST.sub("", req).lstrip(":").strip()[:240].strip()
    return cleaned or None


def retrieval_query(history: list[dict]) -> str:
    """Pesan terakhir pengguna bisa umum ("visualisasikan penjelasan tadi"), jadi konsepnya diambil juga dari jawaban terakhir."""
    query = history[-1]["content"]
    last_answer = next((m["content"] for m in reversed(history[:-1]) if m["role"] == "assistant"), "")
    return f"{query}\n{last_answer[:400]}".strip()


def has_context(history: list[dict], chunks: list[dict]) -> bool:
    """Ada bahan untuk digambar: materi, penjelasan sebelumnya, atau perumpamaan yang ditulis guru sendiri."""
    return (bool(chunks) or any(m["role"] == "assistant" for m in history[:-1])
            or (bool(history) and teacher_analogy(history[-1]["content"]) is not None))


def _text(value, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit].strip()


def _count(name: str, items: list, bounds: tuple[int, int]) -> None:
    if not bounds[0] <= len(items) <= bounds[1]:
        raise llm.LLMError(f"{name} berjumlah {len(items)}, seharusnya {bounds[0]}-{bounds[1]}")


def _flow(data: dict) -> dict:
    raw_nodes = data.get("nodes")
    raw_edges = data.get("edges")
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        raise llm.LLMError("flow harus punya daftar 'nodes' dan 'edges'")
    nodes = []
    for i, n in enumerate(x for x in raw_nodes if isinstance(x, dict)):
        kind = str(n.get("kind") or "step").strip().lower()
        label = _text(n.get("label"), LABEL_MAX)
        if kind not in NODE_KINDS:
            raise llm.LLMError(f"node '{n.get('id')}' bertipe {kind}, seharusnya salah satu dari {', '.join(NODE_KINDS)}")
        if not label:
            raise llm.LLMError(f"node '{n.get('id')}' tidak punya label")
        nodes.append({"id": str(n.get("id") or f"n{i + 1}").strip(), "kind": kind, "label": label})
    _count("nodes", nodes, FLOW_NODES)
    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        raise llm.LLMError("id node harus unik")
    if sum(n["kind"] == "start" for n in nodes) != 1:
        raise llm.LLMError("harus ada tepat 1 node start")
    if not any(n["kind"] == "end" for n in nodes):
        raise llm.LLMError("harus ada minimal 1 node end")

    edges = []
    for e in (x for x in raw_edges if isinstance(x, dict)):
        src, dst = str(e.get("from") or "").strip(), str(e.get("to") or "").strip()
        if src not in ids or dst not in ids:
            raise llm.LLMError(f"edge {src}->{dst} menunjuk node yang tidak ada")
        edges.append({"from": src, "to": dst, "label": _text(e.get("label"), LABEL_MAX) or None})
    out = {n["id"]: [e for e in edges if e["from"] == n["id"]] for n in nodes}
    for n in nodes:
        if n["kind"] == "decision":
            if len(out[n["id"]]) < 2:
                raise llm.LLMError(f"decision '{n['id']}' harus punya minimal 2 edge keluar")
            if any(not e["label"] for e in out[n["id"]]):
                raise llm.LLMError(f"setiap edge keluar dari decision '{n['id']}' harus punya label")
        elif n["kind"] == "end" and out[n["id"]]:
            raise llm.LLMError(f"node end '{n['id']}' tidak boleh punya edge keluar")
        elif n["kind"] != "end" and not out[n["id"]]:
            raise llm.LLMError(f"node '{n['id']}' tidak punya edge keluar; sambungkan ke langkah berikutnya atau node end")

    start = next(n["id"] for n in nodes if n["kind"] == "start")
    seen, todo = {start}, [start]
    while todo:
        for e in out[todo.pop()]:
            if e["to"] not in seen:
                seen.add(e["to"])
                todo.append(e["to"])
    unreachable = [i for i in ids if i not in seen]
    if unreachable:
        raise llm.LLMError(f"node {', '.join(unreachable)} tidak bisa dicapai dari start")

    raw_code = data.get("code")
    code_val = ""
    if isinstance(raw_code, list):
        code_val = "\n".join(str(c) for c in raw_code).strip()
    elif isinstance(raw_code, str):
        code_val = raw_code.strip()

    result = {"nodes": nodes, "edges": edges}
    if code_val:
        result["code"] = code_val
    return result


def _timeline(data: dict) -> dict:
    raw = data.get("items")
    if not isinstance(raw, list):
        raise llm.LLMError("timeline harus punya daftar 'items'")
    items = [{"label": _text(i.get("label"), LABEL_MAX), "detail": _text(i.get("detail"), DETAIL_MAX) or None}
             for i in raw if isinstance(i, dict)]
    _count("items", items, TIMELINE_ITEMS)
    if any(not i["label"] for i in items):
        raise llm.LLMError("setiap item timeline harus punya label")
    return {"items": items}


def _card_columns(data: dict, bounds: tuple[int, int] = COMPARE_COLUMNS, kind_name: str = "comparison") -> dict:
    raw = data.get("columns") if isinstance(data.get("columns"), list) else (
        data.get("cards") if isinstance(data.get("cards"), list) else data.get("items")
    )
    if not isinstance(raw, list):
        raise llm.LLMError(f"{kind_name} harus punya daftar 'columns'")
    columns = []
    for c in (x for x in raw if isinstance(x, dict)):
        title = _text(c.get("title") or c.get("label") or c.get("name"), LABEL_MAX)
        raw_pts = c.get("points") if isinstance(c.get("points"), list) else (
            c.get("items") if isinstance(c.get("items"), list) else [c.get("detail"), c.get("description"), c.get("example")]
        )
        points = [_text(p, DETAIL_MAX) for p in raw_pts if _text(p, DETAIL_MAX)]
        _count(f"poin kolom '{c.get('title')}'", points, COMPARE_POINTS)
        col: dict = {"title": title, "points": points}
        icon = _text(c.get("icon") or c.get("emoji"), 8)
        if icon:
            col["icon"] = icon
        subtitle = _text(c.get("subtitle") or c.get("analogy") or c.get("perumpamaan"), DETAIL_MAX)
        if subtitle:
            col["subtitle"] = subtitle
        columns.append(col)
    _count("columns", columns, bounds)
    if any(not c["title"] for c in columns):
        raise llm.LLMError("setiap kolom harus punya title")
    return {"columns": columns}


def _comparison(data: dict) -> dict:
    return _card_columns(data, COMPARE_COLUMNS, "comparison")


def _concept(data: dict) -> dict:
    return _card_columns(data, CONCEPT_COLUMNS, "concept")


def _trace(data: dict) -> dict:
    raw_code = data.get("code")
    if isinstance(raw_code, str):
        code = [ln.rstrip() for ln in raw_code.splitlines() if ln.strip()][:14]
    elif isinstance(raw_code, list):
        code = [str(ln).rstrip() for ln in raw_code if str(ln).strip()][:14]
    else:
        code = []
    if not code:
        raise llm.LLMError("trace harus punya 'code'")
    raw_steps = data.get("steps") if isinstance(data.get("steps"), list) else []
    steps = []
    for i, s in enumerate(x for x in raw_steps if isinstance(x, dict)):
        line = s.get("line") if isinstance(s.get("line"), int) and 1 <= s.get("line") <= len(code) else min(i + 1, len(code))
        say = _text(s.get("say") or s.get("explain") or s.get("detail"), DETAIL_MAX) or None
        raw_vars = s.get("vars") or s.get("variables") or {}
        vars_dict = {}
        if isinstance(raw_vars, dict):
            vars_dict = {str(k).strip(): v for k, v in raw_vars.items() if str(k).strip()}
        elif isinstance(raw_vars, list):
            for item in raw_vars:
                if isinstance(item, dict) and item.get("name"):
                    vars_dict[str(item["name"]).strip()] = item.get("value", "")
        out = _text(s.get("output"), DETAIL_MAX) or None
        step_obj: dict = {"line": line, "vars": vars_dict}
        if say:
            step_obj["say"] = say
        if out:
            step_obj["output"] = out
        steps.append(step_obj)
    thing = _text(data.get("thing"), 24) or "wadah"
    icon = _text(data.get("icon"), 8) or "📦"
    return {"thing": thing, "icon": icon, "code": code, "steps": steps[:12]}


def _illustration(data: dict) -> dict:
    scene = _text(data.get("scene"), SCENE_MAX)
    if not scene:
        raise llm.LLMError("illustration harus punya 'scene'")
    raw_mapping = data.get("mapping")
    if not isinstance(raw_mapping, list):
        raise llm.LLMError("illustration harus punya daftar 'mapping'")
    mapping = []
    for m in (x for x in raw_mapping if isinstance(x, dict)):
        thing = _text(m.get("thing"), LABEL_MAX)
        means = _text(m.get("means"), LABEL_MAX)
        if not thing or not means:
            raise llm.LLMError("setiap item mapping harus punya 'thing' dan 'means'")
        mapping.append({
            "thing": thing,
            "means": means,
            "detail": _text(m.get("detail"), DETAIL_MAX) or None,
        })
    _count("mapping", mapping, MAPPING_ITEMS)
    raw_code = data.get("code")
    if isinstance(raw_code, str):
        lines = [ln.rstrip() for ln in raw_code.splitlines() if ln.strip()][:8]
    elif isinstance(raw_code, list):
        lines = [str(ln).rstrip() for ln in raw_code if str(ln).strip()][:8]
    else:
        lines = []
    code = "\n".join(lines)
    return {"scene": scene, "mapping": mapping, **({"code": code} if code else {})}


_BUILDERS = {
    "concept": _concept,
    "comparison": _comparison,
    "timeline": _timeline,
    "flow": _flow,
    "trace": _trace,
    "illustration": _illustration,
}


def parse_visual_json(raw: str, fallback_title: str = "Visualisasi") -> dict:
    """Validasi dan normalisasi JSON visualisasi; LLMError (dengan alasannya) bila bentuknya salah."""
    data = _clean_json(raw)
    raw_kind = str(data.get("type") or "").strip().lower()
    kind = _TYPE_ALIASES.get(raw_kind, raw_kind)
    if kind not in TYPES:
        raise llm.LLMError(f"type '{raw_kind}' tidak dikenal, seharusnya salah satu dari {', '.join(TYPES)}")
    body = _BUILDERS[kind](data)
    result = {"type": kind, "title": _text(data.get("title"), LABEL_MAX * 2) or fallback_title, **body}
    analogy = _text(data.get("analogy") or data.get("perumpamaan"), DETAIL_MAX * 2)
    if analogy:
        result["analogy"] = analogy
    intro = _text(data.get("intro") or data.get("explanation"), DETAIL_MAX * 3)
    if intro:
        result["intro"] = intro
    return result


def _clean_user_request(text: str) -> str:
    """Ambil inti permintaan guru tanpa lampiran instruksi format dari tombol UI."""
    cut = re.split(r"\n\s*(?:Jawab dengan|Pilih bentuknya|Aturan agar mudah dipahami|Contoh pembuka blok)", text)[0]
    cut = re.sub(r"^Tolong buatkan visualisasi\s*\([^)]*\)\s*(?:dengan perumpamaan sehari-hari\s*)?", "Visualisasikan ", cut, flags=re.IGNORECASE)
    return cut.strip() or text.strip()


def _non_flow_reason(history: list[dict]) -> str | None:
    """Bila guru meminta visualisasi konsep/perbedaan (mis. tipe data, variabel, boolean vs int) tanpa meminta flowchart, tolak 'flow'."""
    if not history:
        return None
    req = _clean_user_request(history[-1]["content"])
    if _EXPLICIT_FLOW.search(req):
        return None
    context_text = req
    if len(req) < 35 and len(history) >= 2:
        prev = _clean_user_request(history[-2]["content"])[:300]
        context_text = f"{req} {prev}"
    if _CONCEPT_OR_COMPARE.search(context_text) and not _EXPLICIT_FLOW.search(context_text):
        return (
            "Permintaan ini membahas penjelasan konsep atau perbedaan (mis. tipe data, variabel, atau perbandingan), "
            "BUKAN alur eksekusi kode. Gunakan type 'concept' (visualisasi konsep dengan analogi manusia sehari-hari "
            "seperti gelas & air) atau type 'comparison' (kartu-kartu perbedaan berdampingan), JANGAN gunakan 'flow'!"
        )
    return None


def _history_block(history: list[dict]) -> str:
    lines = []
    for m in history[-HISTORY_MESSAGES:]:
        who = "Guru" if m["role"] == "user" else "AI"
        content = _clean_user_request(m["content"]) if m["role"] == "user" else m["content"]
        lines.append(f"{who}: {content[:HISTORY_CHARS]}")
    return "\n\n".join(lines)


def build_messages(history: list[dict], chunks: list[dict], illustration: bool = False) -> list[dict]:
    material = _material_text(chunks) if chunks else "(tidak ada materi terlampir)"
    clean_req = _clean_user_request(history[-1]["content"])
    if illustration:
        analogy = teacher_analogy(history[-1]["content"])
        extra = f"\nANALOGI GURU: {analogy}" if analogy else ""
        return [
            {"role": "system", "content": f"{ILLUSTRATION_SYSTEM}\n\nPERCAKAPAN:\n{_history_block(history)}\n\nMATERI:\n{material}"},
            {"role": "user", "content": f"Permintaan: {clean_req}{extra}\nBuat satu rencana gambar sesuai aturan."},
        ]
    hint = _non_flow_reason(history)
    extra = f"\nCATATAN PENTING: {hint}" if hint else ""
    return [
        {"role": "system", "content": f"{VISUAL_SYSTEM}\n\nPERCAKAPAN:\n{_history_block(history)}\n\nMATERI:\n{material}"},
        {"role": "user", "content": f"Permintaan: {clean_req}{extra}\nBuat satu visualisasi sesuai aturan."},
    ]


def _as_concept(result: dict) -> dict:
    """Ubah rencana ilustrasi menjadi visualisasi kartu konsep yang valid bila gambar tidak dibuat."""
    columns = [
        {
            "icon": "💡",
            "title": m["thing"],
            "subtitle": m["means"],
            "points": [m.get("detail") or m["means"], f"Dalam kode: {m['means']}"],
        }
        for m in result["mapping"]
    ]
    out: dict = {"type": "concept", "title": result["title"], "columns": columns}
    if result.get("analogy"):
        out["analogy"] = result["analogy"]
    if result.get("intro"):
        out["intro"] = result["intro"]
    return out


def _attach_image(result: dict, save_image) -> dict:
    """Buat gambar dari deskripsi scene dan simpan lewat save_image; beralih ke kartu konsep bila gagal."""
    if save_image is None:
        return _as_concept(result)
    prompt = f"{result['scene']}\n\n{IMAGE_STYLE}"
    image_data: tuple[bytes, str] | None = None
    for attempt in range(1, IMAGE_ATTEMPTS + 1):
        try:
            image_data = llm.generate_image(prompt)
            break
        except llm.LLMError as e:
            log.warning("gambar percobaan %d/%d gagal: %s", attempt, IMAGE_ATTEMPTS, e)
            if e.kind in ("auth", "credits"):
                break
    if image_data is None:
        log.warning("gambar ilustrasi gagal dibuat; beralih ke kartu konsep")
        return _as_concept(result)
    data, mime = image_data
    key = save_image(data, mime)
    out = {k: v for k, v in result.items() if k != "scene"}
    out["image"] = {
        "key": key,
        "mime": mime,
        "alt": result.get("analogy") or result["title"],
    }
    return out


def generate_visualization(history: list[dict], chunks: list[dict], model: str, endpoint: str,
                           save_image=None) -> dict:
    illustration = wants_illustration(history[-1]["content"])
    messages = build_messages(history, chunks, illustration=illustration)
    non_flow_msg = None if illustration else _non_flow_reason(history)
    last_error: llm.LLMError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = llm.chat(model, messages, endpoint=endpoint, json_mode=True, temperature=TEMPERATURE)
        try:
            result = parse_visual_json(raw, fallback_title=_clean_user_request(history[-1]["content"])[:LABEL_MAX])
            if illustration and result.get("type") != "illustration":
                raise llm.LLMError("type harus 'illustration'")
            if non_flow_msg and result.get("type") == "flow":
                raise llm.LLMError(non_flow_msg)
            break
        except llm.LLMError as e:
            last_error = e
            log.warning("visualisasi percobaan %d/%d ditolak: %s", attempt, MAX_ATTEMPTS, e)
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"JSON ditolak: {e}. Perbaiki dan keluarkan ulang JSON lengkap."},
            ]
    else:
        raise last_error
    if result.get("type") == "illustration":
        result = _attach_image(result, save_image)
    result["model"] = model
    return result
