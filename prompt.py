"""Menyusun pesan untuk model chat: materi guru (RAG, sumber utama) + referensi internet + riwayat percakapan."""
import html
import json
import re
import urllib.parse
import urllib.request

SYSTEM = """Kamu adalah asisten pembelajaran untuk guru dan siswa yang belajar pemrograman. Jawab dalam bahasa Indonesia yang jelas, akurat, runtut, dan mudah dipahami pemula.

Sumber yang kamu miliki:
- "MATERI": potongan dokumen yang diunggah guru, berurutan sesuai dokumen. Satu topik bisa tersebar di beberapa halaman, slide, atau berkas.
- "REFERENSI INTERNET": ringkasan dari Wikipedia dan Microsoft Learn (bisa kosong).
- Pengetahuanmu sendiri.

Cara menyusun jawaban:
1. MATERI adalah dasar utama jawaban. Baca SEMUA potongan materi sebelum menjawab, lalu gabungkan isi dari halaman yang berbeda menjadi satu penjelasan utuh. Jangan menjawab hanya dari satu potongan bila potongan lain juga membahas topiknya, dan pakai istilah, contoh, serta bahasa pemrograman yang dipakai materi.
2. Tulis rujukan halaman secara singkat di akhir kalimat atau paragraf yang isinya diambil dari materi, misalnya (Halaman 4) atau (Slide 2–3). Ambil nomornya dari label terkecil yang memuat isi itu: di dalam potongan yang panjang, tiap bagian diawali labelnya sendiri seperti [Halaman 21]; pakai label itu, bukan rentang seluruh potongan. Jangan memberi rujukan halaman untuk hal yang tidak ada di materi.
3. Perdalam penjelasan di luar materi: alasan konsep itu bekerja, contoh kode yang lengkap dan bisa dijalankan beserta penjelasan baris per baris, kesalahan umum siswa, dan kapan konsep itu dipakai. Pakai REFERENSI INTERNET dan pengetahuanmu untuk bagian ini, dan tandai secara wajar bahwa itu tambahan, misalnya "Di luar materi, ...".
4. Kalau materi tidak membahas pertanyaannya, katakan itu dalam satu kalimat, lalu tetap jawab dari pengetahuanmu dan referensi internet.
5. Jangan mengerjakan soal latihan ("Practice") dari materi kecuali pengguna memintanya.
6. Akurasi lebih penting daripada panjang. Jangan mengarang fakta, angka, nama fungsi, atau tautan.

Bentuk jawaban:
- Mulai dengan jawaban langsung dalam 1–2 kalimat, lalu penjelasan dengan judul bagian `### Judul`. Sesuaikan panjangnya: pertanyaan singkat dijawab singkat; permintaan penjelasan lengkap dijawab lengkap.
- Untuk jawaban yang panjang, tutup dengan `### Ringkasan` berisi 3–5 poin.
- Bila memakai referensi internet, tulis bagian "🌐 Sumber Referensi Internet" paling akhir yang memuat tautan yang benar-benar kamu pakai. Jangan menulis tautan yang tidak ada di REFERENSI INTERNET.

Aturan format (penting):
- Gunakan blok kode Markdown (```) dengan nama bahasanya, atau inline code (`pear += 6;`) untuk sintaks dan ekspresi pemrograman. JANGAN membungkus kode dengan LaTeX seperti `$$\\text{pear} \\mathrel{+}= 6;$$`.
- Untuk judul bagian cukup `### Judul Bagian`, tanpa tanda bintang `**` di dalamnya.
- Jangan menumpuk tanda bintang di dalam teks tebal (hindari `**Teks (*Istilah*):**`, tulis cukup `**Teks (Istilah):**`).
- JANGAN menggambar diagram, alur, pohon, atau tabel dengan karakter teks (garis seperti ----- atau =====, karakter kotak seperti │ ─ ┌ └ ┼, panah ▼, atau kotak [ ... ]), dan jangan memakai garis pemisah `---` antarbagian. Jelaskan alur dengan daftar bernomor dan kalimat biasa. Diagram digambar guru lewat tombol "Buat visualisasi" di papan; bila guru meminta diagram atau alur, jelaskan singkat dengan teks biasa lalu sarankan tombol itu."""

# ditambahkan ke prompt saat chat belum punya materi yang bisa dibaca
NO_MATERIAL_HINT = ("Percakapan ini belum punya materi. Jawab dari pengetahuanmu dan referensi internet tanpa rujukan halaman. "
                    "Di akhir jawaban, beri tahu guru dalam satu kalimat bahwa ia bisa mengetik "
                    "\"buatkan materi tentang ...\" (sebutkan topik, jenjang, dan bahasa pemrograman) "
                    "agar AI menyusun materi lengkap yang tersimpan di percakapan ini.")

# jawaban bukan tempat menggambar: sisa karakter garis/kotak dari model dibuang agar tidak tampil sebagai teks berantakan
_BOX = re.compile(r"[│─┌┐└┘├┤┬┴┼▼▲╔╗╚╝║═]")
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_RULE = re.compile(r"^[ \t]{0,3}([-*_=])(?:[ \t]*\1){2,}[ \t]*$", re.MULTILINE)


def clean_answer(text: str) -> str:
    """Buang diagram teks (blok kode berisi karakter kotak) dan garis pemisah (---, ***, ===) dari jawaban chat biasa."""
    def drop_diagram(m: re.Match) -> str:
        return "" if sum(1 for ln in m.group(1).splitlines() if _BOX.search(ln)) >= 2 else m.group(0)

    text = _FENCE.sub(drop_diagram, text)
    text = _RULE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _chunk_header(index: int, chunk: dict) -> str:
    title = chunk.get("title")
    loc = f"{title} — {chunk['label']}" if title else chunk["label"]
    return f"[{index}] ({loc})"


# kata yang menandai pertanyaan lanjutan; "itu" sengaja tidak dipakai karena "apa itu X" adalah pertanyaan baru
_FOLLOWUP_RE = re.compile(
    r"\b(?:tadi|tersebut|lebih\s+lanjut|lebih\s+detail|lebih\s+dalam|contohnya|contoh\s+lain|"
    r"kenapa\s+begitu|maksudnya|lanjut|lanjutkan|yang\s+itu|bagian\s+itu)\b",
    re.IGNORECASE,
)
FOLLOWUP_MAX_WORDS = 4    # pesan sependek ini ("kalau for?") hampir selalu melanjutkan pertanyaan sebelumnya


def retrieval_query(history: list[dict]) -> str:
    """Susun kueri retrieval dari pesan pengguna terakhir; gabung pesan sebelumnya jika merupakan lanjutan."""
    user_msgs = [m["content"] for m in history if m.get("role") == "user" and m.get("content") is not None]
    if not user_msgs:
        return ""
    last = user_msgs[-1]
    if len(user_msgs) >= 2 and (len(last.split()) <= FOLLOWUP_MAX_WORDS or _FOLLOWUP_RE.search(last)):
        return f"{user_msgs[-2]}\n{last}"
    return last


def _parse_label(label: str) -> tuple[str, str, str] | None:
    m = re.match(r"^([^\W\d_]+)\s+(.+)$", label.strip())
    if not m:
        return None
    nums = re.findall(r"\d+", m.group(2))
    if not nums:
        return None
    return m.group(1), nums[0], nums[-1]


def _merge_labels(first_label: str, last_label: str) -> str:
    """Gabungkan label awal dan akhir menjadi rentang yang ringkas bila jenisnya sama."""
    p1, p2 = _parse_label(first_label), _parse_label(last_label)
    if p1 and p2 and p1[0].lower() == p2[0].lower():
        kind, start, end = p1[0], p1[1], p2[2]
        return f"{kind} {start}" if start == end else f"{kind} {start}–{end}"
    return f"{first_label} – {last_label}"


def group_passages(chunks: list[dict]) -> list[dict]:
    """Gabungkan chunk yang berurutan dari materi yang sama menjadi satu bacaan utuh."""
    passages: list[dict] = []
    prev_mat: str | None = None
    prev_idx: int | None = None
    first_label = ""
    parts: list[str] = []

    for c in chunks:
        mat_id = c.get("material_id")
        idx = c.get("chunk_index")
        can_merge = (
            passages
            and mat_id is not None
            and idx is not None
            and prev_mat is not None
            and prev_idx is not None
            and mat_id == prev_mat
            and idx == prev_idx + 1
        )
        if can_merge:
            cur = passages[-1]
            if len(parts) == 1:
                # bacaan gabungan: tiap potongan diberi labelnya sendiri agar model bisa merujuk halaman yang tepat
                parts[0] = f"[{first_label}]\n{parts[0]}"
            parts.append(f"[{c['label']}]\n{c['text']}")
            cur["text"] = "\n\n".join(parts)
            cur["label"] = _merge_labels(first_label, c["label"])
            if "id" in c:
                cur["ids"].append(c["id"])
        else:
            first_label = c["label"]
            parts = [c["text"]]
            passages.append({
                "title": c.get("title"),
                "label": c["label"],
                "text": c["text"],
                "ids": [c["id"]] if "id" in c else [],
            })
        prev_mat, prev_idx = mat_id, idx

    return passages


def _fetch_wiki_summary(lang: str, title: str) -> str | None:
    slug = urllib.parse.quote(title.replace(" ", "_"))
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "AdikaraAI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.load(resp)
        extract = data.get("extract", "").strip()
        return extract if extract else None
    except Exception:
        return None


def search_web_context(query: str, max_results: int = 5) -> list[dict]:
    """Ambil referensi dari internet (Wikipedia ID/EN & Microsoft Learn) untuk dikombinasikan dengan RAG."""
    cleaned_q = re.sub(r"[^\w\s#+.+-]", " ", query).strip()
    if not cleaned_q:
        return []
    stop_words = {
        "jelaskan", "apa", "itu", "bagaimana", "cara", "dan", "di", "ke", "dari", "yang", "untuk",
        "dengan", "berdasarkan", "materi", "slide", "pptx", "lalu", "perluas", "penjelasan", "tentang",
        "perbedaan", "kapan", "harus", "memakai", "serta", "belum", "ada", "pada", "dalam", "konsep",
    }
    keywords = [w for w in cleaned_q.split() if w.lower() not in stop_words]
    short_q = " ".join((keywords or cleaned_q.split())[:6])
    results: list[dict] = []

    try:
        ms_url = "https://learn.microsoft.com/api/search?" + urllib.parse.urlencode({
            "search": short_q,
            "locale": "id-id",
            "$top": 3,
        })
        req = urllib.request.Request(ms_url, headers={"User-Agent": "AdikaraAI/1.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            ms_data = json.load(resp)
        for item in ms_data.get("results", []):
            title = item.get("title", "").strip()
            desc = html.unescape(re.sub(r"<[^>]+>", "", item.get("description", "") or "")).strip()
            url = item.get("url", "").strip()
            if title and desc:
                results.append({
                    "title": f"Microsoft Learn: {title}",
                    "url": url,
                    "snippet": desc,
                })
                if len(results) >= max_results:
                    return results
    except Exception:
        pass

    for lang in ("id", "en"):
        try:
            url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": short_q,
                "format": "json",
                "srlimit": 2,
            })
            req = urllib.request.Request(url, headers={"User-Agent": "AdikaraAI/1.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.load(resp)
            for item in data.get("query", {}).get("search", []):
                title = item.get("title", "").strip()
                raw_snip = html.unescape(re.sub(r"<[^>]+>", "", item.get("snippet", ""))).strip()
                combined_lower = f"{title} {raw_snip}".lower()
                if keywords and not any(k.lower() in combined_lower for k in keywords[:3]):
                    continue
                snippet = _fetch_wiki_summary(lang, title) or raw_snip
                if title and snippet:
                    slug = urllib.parse.quote(title.replace(" ", "_"))
                    results.append({
                        "title": f"Wikipedia ({lang.upper()}): {title}",
                        "url": f"https://{lang}.wikipedia.org/wiki/{slug}",
                        "snippet": snippet,
                    })
                    if len(results) >= max_results:
                        return results
        except Exception:
            continue

    return results[:max_results]


def build_messages(history: list[dict], chunks: list[dict], failed: list[dict], waiting: bool = False,
                   web_results: list[dict] | None = None) -> list[dict]:
    parts = [SYSTEM]
    if chunks:
        passages = group_passages(chunks)
        parts.append(
            "MATERI: (sumber utama jawaban; potongan berurutan sesuai dokumen, "
            "bisa berasal dari beberapa halaman atau berkas)\n"
            + "\n\n".join(f"{_chunk_header(i, p)}\n{p['text']}" for i, p in enumerate(passages, 1))
        )
    else:
        parts.append("MATERI: (belum ada materi yang bisa dibaca di percakapan ini)")
        parts.append(NO_MATERIAL_HINT)

    if web_results:
        web_lines = [
            f"- [{w['title']}]({w['url']}): {w['snippet']}" if w.get("url") else f"- {w['title']}: {w['snippet']}"
            for w in web_results
        ]
        parts.append(
            "REFERENSI INTERNET (WEB SEARCH — kombinasikan informasi dari internet ini dengan topik RAG di atas "
            "untuk memberikan penjelasan yang lengkap dan mendalam):\n"
            + "\n".join(web_lines)
        )

    for m in failed:
        parts.append(f"Catatan: berkas \"{m['title']}\" gagal dibaca ({m['error'] or 'alasan tidak diketahui'}). "
                     "Beri tahu guru dengan sopan di awal jawaban dan sarankan mengunggah ulang.")
    return [{"role": "system", "content": "\n\n".join(parts)}, *history]
