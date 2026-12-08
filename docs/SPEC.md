# adikara-ai — Specification

This spec was written after the code, from what the code does today (December 2026). Where the code and this file disagree, treat it as a bug in one of them and ask which one is right before changing either.

Status words: **MUST** is a hard rule that tests or the API depend on. **SHOULD** is the intended behaviour. **Open** marks something not yet decided.

## 1. Purpose

Adikara is a learning platform for teachers and students learning programming in Indonesian. This repo is the AI worker behind it. The API (separate `adikara` repo) owns users, the database schema and the UI. The worker:

1. reads uploaded teaching material and makes it searchable;
2. answers student and teacher chat messages using that material;
3. generates learning artefacts from it: mindmaps, pre/post-tests, visual diagrams, block-puzzle problems and session reports.

All text shown to users MUST be in Indonesian.

## 2. Boundaries

- The worker MUST NOT create or migrate tables. The schema belongs to the API.
- The worker communicates with the API only through Postgres: it reads `jobs`, writes results into the job's target table, and marks the job `done` or `failed`.
- Files are read from Cloudflare R2 by the key stored in `materials.file_path`.
- Output shapes MUST match what the API expects. The API types referenced in code are `apps/api/src/lib/block-puzzle.ts` and `ReportFeedback` in `apps/api/src/services/teacher/insights.service.ts`. Changing a shape needs a matching change in the API.

## 3. Job queue

### 3.1 Claiming

- Job types: `extract`, `chat_reply`, `generate_problem`, `generate_report`.
- The worker wakes on `NOTIFY jobs` and also sweeps every 30 s.
- A job is claimable when `status = 'queued'`, or when it is `running` with `locked_at` older than 10 minutes (abandoned by a dead worker).
- After a failed attempt, a job waits at least 15 s before it is retried. At most 3 attempts.
- Claims use `FOR UPDATE SKIP LOCKED`, oldest first, so several workers can run at once.
- `chat_reply` and `generate_problem` MUST wait until no material in that chat is still `uploaded` (not yet extracted).
- `chat_reply` MUST wait while another `chat_reply` for the same chat is running, so replies arrive in order.

### 3.2 Payloads

| Type | Payload | Writes to |
|---|---|---|
| `extract` | `{materialId}` | `material_chunks`, `materials.status` → `extracted` / `failed` |
| `chat_reply` | `{chatId, messageId, model?}` | new `chat_messages` row (role `assistant`, with `sources`); for a material request also `materials`, `chat_materials`, `material_chunks` |
| `generate_problem` | `{problemId, chatId, focus?}` | `block_problems` (title, story, challenge) |
| `generate_report` | `{reportId}` | `class_reports.feedback`, status `done` / `failed` |

On success `jobs.result_ref` is the material, problem or report id.

### 3.3 Errors

- Errors caused by the file itself (`ExtractionError`, `StorageError`, `StoreError`) are final: no retry, and their message is shown to the teacher, so it MUST be safe and in Indonesian.
- Errors from AI services (`EmbedError`, `LLMError`) are retried. The user only sees a generic message, because the raw error may contain server addresses or keys.
- When a job fails for good, the user MUST see a failure message in the right place: a chat message, `block_problems.generation_error`, `class_reports.error`, or `materials.error`.
- A cancelled `chat_reply` MUST NOT post a reply.

## 4. Ingestion (`extract`)

- Supported formats: `.pdf`, `.pptx`, `.docx`. The file content MUST match its extension (PDF magic bytes, valid Office zip); otherwise fail with a clear message.
- Text is extracted with MarkItDown, keeping slide and page numbers.
- Chunks are about 1000 characters. An intro line (ending with `:`) or a short heading MUST stay with the block after it.
- Embedding model: `qwen3-embedding:0.6b` on Ollama. Each chunk stores the model name. Re-indexing replaces the chunks of that model only.
- Embeddings are cached on disk in `cache/`.

## 5. Retrieval

- A chat can only see materials attached to it through `chat_materials`. One chat MUST NEVER read another chat's material.
- Normal questions use top-k similarity (k = 8 in the worker). Hits scoring more than 0.15 below the best hit are dropped. Each remaining hit brings its ±1 neighbour chunks from the same material, so a topic that continues on the next page stays whole. Chunks are sent in document order, capped at about 12 000 characters (best hits first).
- For a follow-up message (4 words or fewer, or words like "tadi", "contohnya", "lebih lanjut"), the retrieval query also includes the previous user message.
- Tasks that need the whole document (mindmap, assessment) MUST use whole-document retrieval in reading order, not top-k. Top-k drops sections and makes the output inconsistent between runs.
- The query embedding model MUST be the same as the indexing model.

## 6. Chat reply

- Context: the last 12 messages, retrieved chunks, and web references.
- Material is the primary basis of the answer. Consecutive chunks are merged into one passage whose header shows the page range, and each chunk inside keeps its own label so the model can cite exact pages. The model MUST cite pages for content taken from the material, e.g. `(Halaman 4)`.
- The model SHOULD then explain more deeply (why it works, runnable code with line-by-line explanation, common mistakes) using web references and its own knowledge, mark that as outside the material, and list the web sources it used at the end.
- Without material, the answer comes from knowledge and web references, and ends by telling the teacher they can ask "buatkan materi tentang …".
- The worker routes a message by intent, in this order:
  1. mentions "mindmap", "mind map" or "peta konsep" → mindmap;
  2. asks for a pre-test or post-test → assessment;
  3. asks for a visualization → visual diagram;
  (a mindmap request in a chat with no extracted material is built from internet sources, §7.1)
  4. explicitly asks to create material ("buatkan materi/bahan ajar/modul tentang …") → material generation (§7.6);
  5. otherwise → normal answer.
- Replies MUST NOT contain ASCII-art diagrams or separator lines. Structured output is JSON that the frontend renders.
- If `CHAT_MODEL` is not set, reply with a message telling the user to contact the admin.

## 7. Generators

Every generator asks the LLM for JSON, validates it, and retries up to its attempt limit if the JSON is invalid. Invalid output MUST NEVER reach the database.

### 7.1 Mindmap (`mindmap.py`)

- Exactly 4 levels: `root` → `materi` (5–7) → `cakupan` (1–3 per materi) → `contoh` (1–2 per cakupan).
- Temperature 0. The same material SHOULD give the same structure every time.
- Headings found in the material are used verbatim as labels, without page-number suffixes.
- Material above 9000 characters is summarised per section first (map-reduce).
- **No material in the chat:** the topic comes from the request (trigger words removed), else the previous user message or the last answer's heading; with no topic, reply asking for one without calling the AI. The model then searches the internet (OpenRouter web plugin, at most 6 results) for an outline of the topic. At least 2 cited http(s) sources are required, otherwise it is an AI error and retried. The mindmap is built only from that outline and the cited page excerpts. A node's `source` is the website domain it came from (any other value is removed). The reply is a short intro, the mindmap block, and a numbered "Sumber internet" link list. The sources are not saved as a material.

### 7.2 Assessment (`assessment.py`)

- Exactly 10 multiple-choice questions per test, options A–D, one correct key.
- All questions MUST come from the material.
- Pre-test: basic concepts and terms. Post-test: application, analysis, links between concepts.
- At most 14 000 characters of material are sent; above that, sections are sampled evenly across the document.

### 7.3 Visualization (`visualize.py`)

- Types: `concept` (everyday analogy, 2–5 columns), `comparison` (2–4 columns, 2–6 points), `timeline` (3–8 items), `flow` (3–14 nodes: `start`, `step`, `decision`, `end`), `trace` (step-by-step code run).
- `flow` is only for processes with branches or loops. `if/else` branches MUST rejoin.
- Labels at most 48 characters, details at most 120.
- If there is neither material, an earlier explanation, nor an analogy written by the teacher to draw from, ask the user for one instead of inventing content.
- Flow labels: decisions are short expressions ending with "?" (at most 28 characters), steps at most 32 characters.
- `illustration` (analogy picture): chosen when a visual request mentions an analogy ("analogi", "perumpamaan", "ibarat", "ilustrasi", "gambarkan", or the teacher's own "X seperti Y"); flow keywords win over it. A teacher's own analogy MUST be kept as written.
  - The text model plans `title`, `analogy`, `intro`, an English `scene` (objects and actions only, no text), `mapping` (2–5 pairs `thing` → `means` with `detail`) and optional `code` (2–8 real lines).
  - The picture comes from `IMAGE_MODEL` through OpenRouter's Images API (16:9, 1K), in a flat style with no text in it. It MUST be a real PNG/JPEG/WebP (magic bytes) of 1 KB–8 MB, at most 2 attempts (none more after an auth or credits error).
  - It is stored in R2 at `visuals/{teacher_id}/{uuid}.{png|jpg|webp}`; the reply holds `image: {key, mime, alt}` and never the `scene`. A cancelled job deletes the uploaded picture.
  - If no valid picture is made, the same plan is returned as a valid `concept` visual (one card per mapping pair).
  - The browser loads pictures only through the same-origin web route `/api/visual-images/{teacherId}/{file}`, which calls the API route `GET /visual-images/:teacherId/:file` (any logged-in user, because the picture can sit on a live board students see). The board accepts an `image` element only with a `src` under that path.

### 7.4 Block problem (`problem_gen.py`)

- One story and one task: a function to build (`code.fn`, `code.params`). Students build it themselves from free blocks (Blockly) or, when `allowCode` is on, write it in JavaScript. There are no predefined answer blocks or distractors.
- The task is graded only by input → output tests (`code.tests`): 6–8 tests with unique `args`. 2–3 are marked `example: true` and shown to students as Masukan → Keluaran. At least 2 are hidden; students only see how many of them pass.
- The JavaScript answer key (`code.reference`) MUST pass every test when run with `node` (10 s timeout). A problem that fails this is an AI error and is retried, never stored.
- `toolbox` lists the block groups students may use, from `variabel`, `matematika`, `logika`, `jika`, `ulangi`, `teks`, `daftar` (`Fungsi` and `Nilai` are always available). Unknown names are dropped, and groups the answer key obviously needs are added.
- Title at most 120 characters. SHOULD differ from the last 10 problem titles of the same material.
- Block answers are graded on the API server by a safe interpreter over the Blockly workspace JSON (`apps/api/src/lib/block-program`), never with `eval`. The worker does not grade.

### 7.5 Session report (`report_gen.py`)

- One report covers one finished session. The API queues it when a teacher ends a session with a handed-in quiz, and again when the teacher asks.
- Input: the session summary the API stores in `class_reports.input` (session date and material, quiz scores, most-missed questions, weak topics, students needing help, absent students).
- Output: feedback the teacher can act on, matching `ReportFeedback`. At most 6 items per list. Temperature 0.3. MUST NOT invent numbers that are not in the input, or describe trends across sessions.

### 7.6 Material generation (`material_gen.py`)

- Triggered by an explicit request to create material. Requests that use existing material ("buat soal dari materi", "ringkas materi ini") MUST NOT trigger it.
- Output JSON: `title` (≤ 120), `audience`, `objectives` (3–5), `sections` (4–8, each `heading` unique ≤ 100, `content` 300–2500 chars of Markdown, `key_points` 2–4), `exercises` (3–5, each with a full `answer`), `summary` (100–1200).
- Validation rejects unbalanced code fences, headings inside `content`, separator lines and box/ASCII-art characters outside code. Temperature 0.4, at most 2 attempts with the validation error fed back.
- Storage: a `.md` file in R2 at `materials/{teacher_id}/{uuid}.md`, then in one transaction a `materials` row (`file_type = 'md'`, `status = 'extracted'`, `extracted_text` = the Markdown), a `chat_materials` link, and `material_chunks` (one "Bagian" per section, plus Latihan and Ringkasan). Embeddings are computed before anything is written. If the transaction fails, the R2 object is removed.
- The reply is a short notice plus the full Markdown, with the new chunk ids as `sources`. After that, questions, mindmap and pre/post-test use the material like an uploaded file.
- The web app shows `md` materials as text (`FileKind` `MD`).

## 8. Models and providers

- Embeddings: Ollama, `qwen3-embedding:0.6b`.
- Teachers choose the model per chat: `gemini-3.8-flash` (default), `gemini-3.5-flash-lite`, `google/gemini-3.1-pro-preview`. The web remembers the choice per chat in the browser and sends it as `model` on `POST /chats/:id/messages`; the API validates it against `CHAT_MODELS` (`GET /chats/models` lists them) and puts it in the `chat_reply` payload. The worker uses it only if it is in `llm.CHAT_MODEL_CHOICES`, otherwise the default; the two lists MUST stay the same. The chosen model serves the whole reply (answer, mindmap, tests, visual, material); problem and report jobs use the default. Measured December 2026 for a mindmap from internet sources: Flash Lite ≈ 13 s / $0.02, 3.8 Flash ≈ 36 s / $0.03, 3.1 Pro ≈ 98 s / $0.15.
- Chat: `CHAT_MODEL` through `CHAT_ENDPOINT` (`openrouter` by default, or `local` Ollama). Gemini models also go through OpenRouter. Default `gemini-3.8-flash` (December 2026; previously `gemini-3.5-flash-lite`). The same model serves chat and every generator. Alternatives in use: `deepseek/deepseek-v4.1-flash`, `qwen/qwen3.8-flash`.
- Max output 6144 tokens, 300 s timeout.
- Pictures: `IMAGE_MODEL`, default `google/gemini-3.1-flash-image` (OpenRouter Images API). Measured December 2026: about 8–13 s and $0.067 per picture.
- API keys MUST NEVER appear in logs, errors shown to users, or commits. The startup log shows only whether a key is set and its last 4 characters.

## 9. Non-functional

- Logs: one line per job step with duration, tagged with the job id. Written to `logs/worker.log`.
- Secrets live only in `.env` (git-ignored) or real environment variables.
- Tests in `test/` (separate repo). Database tests need a real Postgres.

## 10. Open questions

- `test.go` at the repo root is unrelated to the worker. Keep, move, or delete?
- `requirements.txt` has no pinned versions.
- `GEMINI_API` is in `.env.example` but no code reads it. Remove it?
- There is no shared schema file here. Should a copy of the relevant tables be kept for reference?
