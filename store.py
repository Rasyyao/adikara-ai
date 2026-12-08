"""Memori RAG per chat di Postgres (pgvector).

Chunk disimpan per materi (sekali embed). Sebuah chat hanya membaca materi yang dilampirkan ke chat itu
(chat_materials), jadi chat satu tidak pernah melihat materi chat lain.
"""
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

import embed
import storage
from chunk import chunk_pages
from extract import extract_file

embed.load_env()


class StoreError(Exception):
    """Pesan aman untuk ditampilkan ke pengguna."""


def connect(autocommit: bool = False) -> psycopg.Connection:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise StoreError("DATABASE_URL belum diatur (lihat .env.example).")
    conn = psycopg.connect(url, autocommit=autocommit)
    register_vector(conn)
    return conn


def _embed_chunks(chunks: list[dict], model: str, endpoint: str) -> list:
    """Hitung vektor embedding untuk daftar chunk sebelum transaksi dibuka."""
    return embed.embed_documents(model, [c["embed_text"] for c in chunks], endpoint)


def _insert_chunks(conn: psycopg.Connection, material_id: str, chunks: list[dict],
                   vectors: list, model: str) -> list[str]:
    """Hapus chunk lama untuk model ini lalu sisipkan chunk baru berurutan; kembalikan daftar id."""
    conn.execute(
        "DELETE FROM material_chunks WHERE material_id = %s AND embedding_model = %s",
        (material_id, model),
    )
    ids: list[str] = []
    with conn.cursor() as cur:
        for c, v in zip(chunks, vectors):
            row = cur.execute(
                """INSERT INTO material_chunks
                   (id, material_id, chunk_index, label, text, embedding, embedding_model)
                   VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s)
                   RETURNING id::text""",
                (material_id, c["index"], c["label"], c["text"],
                 np.asarray(v, dtype=np.float32), model),
            ).fetchone()
            ids.append(row[0])
    return ids


def index_pages(conn: psycopg.Connection, material_id: str, pages: list[dict],
                model: str = embed.FINAL_MODEL, endpoint: str = "local") -> list[str]:
    """Pecah halaman menjadi chunk, hitung embedding, lalu ganti chunk materi untuk model ini."""
    chunks = chunk_pages(pages)
    if not chunks:
        raise StoreError("Materi tidak menghasilkan potongan teks.")
    vectors = _embed_chunks(chunks, model, endpoint)
    with conn.transaction():
        return _insert_chunks(conn, material_id, chunks, vectors, model)


def index_material(conn: psycopg.Connection, material_id: str, path: str | Path,
                   model: str = embed.FINAL_MODEL, endpoint: str = "local") -> int:
    """Ekstrak, pecah, embed, lalu simpan chunk materi sekali saja. Memanggil ulang menggantikan hasil model ini."""
    pages = extract_file(path)
    return len(index_pages(conn, material_id, pages, model, endpoint))


def save_generated_material(conn: psycopg.Connection, chat_id: str, title: str, markdown: str,
                            pages: list[dict], model: str = embed.FINAL_MODEL,
                            endpoint: str = "local") -> tuple[str, list[str]]:
    """Simpan materi hasil generate ke R2 dan Postgres (materials, chat_materials, chunks) secara atomik."""
    row = conn.execute("SELECT teacher_id::text FROM chats WHERE id = %s", (chat_id,)).fetchone()
    if row is None:
        raise StoreError("Percakapan sudah dihapus.")
    teacher_id = row[0]

    chunks = chunk_pages(pages)
    if not chunks:
        raise StoreError("Materi yang dibuat kosong.")
    vectors = _embed_chunks(chunks, model, endpoint)

    key = f"materials/{teacher_id}/{uuid4()}.md"
    storage.upload(key, markdown.encode("utf-8"), "text/markdown; charset=utf-8")
    try:
        with conn.transaction():
            material_id = conn.execute(
                """INSERT INTO materials
                   (id, teacher_id, title, file_path, file_type, extracted_text, status)
                   VALUES (gen_random_uuid(), %s, %s, %s, 'md', %s, 'extracted')
                   RETURNING id::text""",
                (teacher_id, title[:120], key, markdown),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO chat_materials (chat_id, material_id) VALUES (%s, %s)",
                (chat_id, material_id),
            )
            chunk_ids = _insert_chunks(conn, material_id, chunks, vectors, model)
    except Exception:
        try:
            storage.remove(key)
        except Exception:
            pass
        raise
    return material_id, chunk_ids


def _rows_to_chunks(rows: list[tuple]) -> list[dict]:
    return [
        {
            "id": r[0],
            "title": r[1],
            "label": r[2],
            "text": r[3],
            "score": float(r[4]),
            "material_id": str(r[5]),
            "chunk_index": int(r[6]),
        }
        for r in rows
    ]


def retrieve(conn: psycopg.Connection, chat_id: str, query: str, k: int = 4,
             model: str = embed.FINAL_MODEL, endpoint: str = "local",
             min_score: float = 0.0) -> list[dict]:
    """k chunk terdekat, hanya dari materi yang dilampirkan ke chat ini (chat_materials).
    Model harus sama dengan model saat indexing."""
    vec = np.asarray(embed.embed_query(model, query, endpoint), dtype=np.float32)
    rows = conn.execute(
        """SELECT mc.id::text, m.title, mc.label, mc.text, 1 - (mc.embedding <=> %s) AS score,
                  mc.material_id::text, mc.chunk_index
           FROM chat_materials cm
           JOIN materials m ON m.id = cm.material_id
           JOIN material_chunks mc ON mc.material_id = cm.material_id
           WHERE cm.chat_id = %s AND mc.embedding_model = %s
             AND 1 - (mc.embedding <=> %s) >= %s
           ORDER BY mc.embedding <=> %s
           LIMIT %s""",
        (vec, chat_id, model, vec, min_score, vec, k),
    ).fetchall()
    return _rows_to_chunks(rows)


def retrieve_material(conn: psycopg.Connection, material_id: str, query: str, k: int = 4,
                      model: str = embed.FINAL_MODEL, endpoint: str = "local",
                      min_score: float = 0.0) -> list[dict]:
    """k chunk terdekat langsung dari satu materi (tanpa perlu chat_materials)."""
    vec = np.asarray(embed.embed_query(model, query, endpoint), dtype=np.float32)
    rows = conn.execute(
        """SELECT mc.id::text, m.title, mc.label, mc.text, 1 - (mc.embedding <=> %s) AS score,
                  mc.material_id::text, mc.chunk_index
           FROM material_chunks mc
           JOIN materials m ON m.id = mc.material_id
           WHERE mc.material_id = %s AND mc.embedding_model = %s
             AND 1 - (mc.embedding <=> %s) >= %s
           ORDER BY mc.embedding <=> %s
           LIMIT %s""",
        (vec, material_id, model, vec, min_score, vec, k),
    ).fetchall()
    return _rows_to_chunks(rows)


def expand_neighbors(conn: psycopg.Connection, hits: list[dict], model: str,
                     neighbors: int = 1, max_chars: int = 12000) -> list[dict]:
    """Perluas hasil pencarian dengan chunk tetangga (±neighbors) dalam materi yang sama.

    Batas akses percakapan (chat_materials) tetap terjaga karena fungsi ini hanya membaca
    material_id yang sudah ada di `hits`.
    """
    if not hits:
        return []

    ordered_hits = sorted(
        ({**h, "hit": True} for h in hits),
        key=lambda c: c["score"],
        reverse=True,
    )
    hit_ids = {h["id"] for h in ordered_hits}

    neighbor_by_pos: dict[tuple[str, int], dict] = {}
    if neighbors > 0:
        wanted: set[tuple[str, int]] = set()
        for h in ordered_hits:
            idx = h["chunk_index"]
            for offset in range(-neighbors, neighbors + 1):
                if offset != 0 and idx + offset >= 0:
                    wanted.add((h["material_id"], idx + offset))
        if wanted:
            mat_ids = [m for m, _ in wanted]
            chunk_idxs = [i for _, i in wanted]
            rows = conn.execute(
                """SELECT mc.id::text, m.title, mc.label, mc.text, 0.0,
                          mc.material_id::text, mc.chunk_index
                   FROM unnest(%s::text[], %s::int[]) AS t(material_id, chunk_index)
                   JOIN material_chunks mc
                     ON mc.material_id = t.material_id::uuid AND mc.chunk_index = t.chunk_index
                   JOIN materials m ON m.id = mc.material_id
                   WHERE mc.embedding_model = %s""",
                (mat_ids, chunk_idxs, model),
            ).fetchall()
            for nb in _rows_to_chunks(rows):
                if nb["id"] in hit_ids:
                    continue
                best_hit_score = max(
                    h["score"] for h in ordered_hits
                    if h["material_id"] == nb["material_id"]
                    and abs(h["chunk_index"] - nb["chunk_index"]) <= neighbors
                )
                nb["score"] = best_hit_score - 0.001
                nb["hit"] = False
                neighbor_by_pos[(nb["material_id"], nb["chunk_index"])] = nb

    candidates: list[dict] = []
    seen_ids: set[str] = set()
    for h in ordered_hits:
        if h["id"] not in seen_ids:
            seen_ids.add(h["id"])
            candidates.append(h)
        if neighbors > 0:
            for idx in range(h["chunk_index"] - neighbors, h["chunk_index"] + neighbors + 1):
                if idx == h["chunk_index"]:
                    continue
                nb = neighbor_by_pos.get((h["material_id"], idx))
                if nb is not None and nb["id"] not in seen_ids:
                    seen_ids.add(nb["id"])
                    candidates.append(nb)

    kept: list[dict] = []
    total_chars = 0
    for i, c in enumerate(candidates):
        length = len(c["text"])
        if i == 0 or total_chars + length <= max_chars:
            kept.append(c)
            total_chars += length

    material_rank: dict[str, int] = {}
    for pos, h in enumerate(ordered_hits):
        material_rank.setdefault(h["material_id"], pos)
    kept.sort(key=lambda c: (material_rank[c["material_id"]], c["chunk_index"]))
    return kept


SCORE_MARGIN = 0.15   # hasil cari yang skornya jauh di bawah hasil terbaik biasanya topik lain; dibuang sebelum diperluas


def _close_hits(hits: list[dict], margin: float = SCORE_MARGIN) -> list[dict]:
    """Buang hasil yang skornya lebih dari `margin` di bawah skor terbaik."""
    if not hits:
        return hits
    best = max(h["score"] for h in hits)
    return [h for h in hits if h["score"] >= best - margin]


def retrieve_context(conn: psycopg.Connection, chat_id: str, query: str, k: int = 8,
                     model: str = embed.FINAL_MODEL, endpoint: str = "local",
                     neighbors: int = 1, max_chars: int = 12000,
                     min_score: float = 0.0) -> list[dict]:
    """Ambil top-k chunk untuk chat lalu perluas dengan chunk tetangga dalam batas karakter."""
    hits = _close_hits(retrieve(conn, chat_id, query, k=k, model=model, endpoint=endpoint, min_score=min_score))
    return expand_neighbors(conn, hits, model, neighbors=neighbors, max_chars=max_chars)


def retrieve_material_context(conn: psycopg.Connection, material_id: str, query: str, k: int = 8,
                              model: str = embed.FINAL_MODEL, endpoint: str = "local",
                              neighbors: int = 1, max_chars: int = 12000,
                              min_score: float = 0.0) -> list[dict]:
    """Ambil top-k chunk langsung dari satu materi lalu perluas dengan chunk tetangga."""
    hits = _close_hits(retrieve_material(conn, material_id, query, k=k, model=model, endpoint=endpoint,
                                         min_score=min_score))
    return expand_neighbors(conn, hits, model, neighbors=neighbors, max_chars=max_chars)


def retrieve_all(conn: psycopg.Connection, chat_id: str, model: str = embed.FINAL_MODEL) -> list[dict]:
    """Semua chunk dari materi yang dilampirkan ke chat ini, berurutan sesuai isi dokumen.
    Untuk tugas yang butuh cakupan utuh (mis. mindmap) di mana top-k similarity pasti menghilangkan bagian materi."""
    rows = conn.execute(
        """SELECT mc.id::text, m.title, mc.label, mc.text, 1.0,
                  mc.material_id::text, mc.chunk_index
           FROM chat_materials cm
           JOIN materials m ON m.id = cm.material_id
           JOIN material_chunks mc ON mc.material_id = cm.material_id
           WHERE cm.chat_id = %s AND mc.embedding_model = %s AND m.status = 'extracted'
           ORDER BY m.created_at, m.id, mc.chunk_index""",
        (chat_id, model),
    ).fetchall()
    return _rows_to_chunks(rows)


def retrieve_material_all(conn: psycopg.Connection, material_id: str, model: str = embed.FINAL_MODEL) -> list[dict]:
    """Semua chunk satu materi, berurutan sesuai isi dokumen (tanpa perlu chat_materials)."""
    rows = conn.execute(
        """SELECT mc.id::text, m.title, mc.label, mc.text, 1.0,
                  mc.material_id::text, mc.chunk_index
           FROM material_chunks mc
           JOIN materials m ON m.id = mc.material_id
           WHERE mc.material_id = %s AND mc.embedding_model = %s
           ORDER BY mc.chunk_index""",
        (material_id, model),
    ).fetchall()
    return _rows_to_chunks(rows)
