# adikara-ai: Architecture and AI Pipeline

This doc covers the system end to end, from a teacher uploading a file to a validated AI result in the database. Each diagram is Mermaid, so it renders on GitHub and can be the source for a custom visualization. The **Visualization brief** at the end lists the nodes, groups and edges in a form that is easy to turn into a diagram.

For the rules, see [SPEC.md](SPEC.md). For layering and the data model, see [../.agents/ARCHITECTURE.md](../.agents/ARCHITECTURE.md).

---

## 1. The big picture

adikara-ai is a **background worker with no HTTP server**. The Adikara API (a separate repo) writes jobs into Postgres. The worker picks them up, calls the AI models, and writes the results back. **Postgres is the only channel between the API and the worker.**

```mermaid
flowchart LR
    T([Teacher / Student]) --> WEB[Adikara Web]
    WEB --> API[Adikara API]
    API -- upload file --> R2[(Cloudflare R2)]
    API -- "INSERT jobs + NOTIFY" --> PG[(Postgres + pgvector)]
    PG -- LISTEN jobs --> W[adikara-ai worker]
    W -- download file / save images & .md --> R2
    W -- embeddings --> OL[Ollama<br/>qwen3-embedding:0.6b]
    W -- chat / JSON / web plugin / images --> OR[OpenRouter<br/>Gemini 3.8 Flash default]
    W -- web references --> WS[Wikipedia ID/EN<br/>Microsoft Learn]
    W -- run answer key --> NODE[node.js]
    W -- results + job status --> PG
    PG -- results --> API --> WEB
```

| Piece | Role |
|---|---|
| **Postgres + pgvector** | Job queue, material chunks with vectors, every result |
| **Cloudflare R2** | Uploaded files, generated `.md` materials, generated pictures |
| **Ollama** | Embeddings (`qwen3-embedding:0.6b`). Can also serve chat locally |
| **OpenRouter** | Every cloud chat model, the web-search plugin and the image model |
| **Wikipedia / MS Learn** | Free web references added to normal chat answers |
| **node** | Runs the JavaScript answer key of a generated block problem |

---

## 2. Four job types

| Job | Trigger (API side) | AI work | Writes to |
|---|---|---|---|
| `extract` | Teacher uploads a material | Extract, chunk, **embed** | `material_chunks`, `materials.status` |
| `chat_reply` | User sends a chat message | Intent routing, RAG, generators | `chat_messages` (+ `materials` for generated material) |
| `generate_problem` | Teacher asks for a block problem | Whole-document generation + node check | `block_problems` |
| `generate_report` | Teacher ends a session with a handed-in quiz, or asks again | Data interpretation + number checks | `class_reports.feedback` |

---

## 3. The job engine (worker loop)

```mermaid
flowchart TD
    S[worker.py start] --> L[LISTEN jobs on connection 1]
    L --> D[drain: claim jobs until none left]
    D --> WAIT{NOTIFY or 30 s sweep}
    WAIT --> D
    D --> C[claim: one SQL, FOR UPDATE SKIP LOCKED, oldest first]
    C --> TYPE{job.type}
    TYPE -- extract --> X[_process_extract]
    TYPE -- chat_reply --> CR[_process_chat_reply]
    TYPE -- generate_problem --> GP[_process_generate_problem]
    TYPE -- generate_report --> GR[_process_generate_report]
    X & CR & GP & GR --> OK{success?}
    OK -- yes --> DONE[status = done, result_ref, NOTIFY chat]
    OK -- "service error (EmbedError, LLMError), attempts < 3" --> RQ[status = queued, wait 15 s]
    OK -- "final error (file, storage, store) or 3rd failure" --> FAIL[status = failed + Indonesian message in the right place]
    RQ --> D
```

What `claim` enforces:

- A job is claimable when it is `queued`, or `running` with a lock older than **10 min** (its worker died).
- A retried job waits at least **15 s**. At most **3 attempts**.
- `chat_reply` and `generate_problem` wait until every material in the chat has finished extracting.
- `chat_reply` waits while another reply for the same chat is running, so replies arrive in order.

Error policy: **final** errors (bad file, missing config) are not retried and their message is safe to show. **Service** errors (AI or embedding down) are retried, and the user only sees a generic message so no server address or key leaks.

---

## 4. Pipeline A: ingestion (`extract`)

This step makes a material searchable. It runs once per material, and the result is shared by every chat the material is attached to.

```mermaid
flowchart LR
    A[R2 file_path] -->|storage.download| B[temp file]
    B -->|extract.extract_file| C{type check<br/>magic bytes / Office zip}
    C -- bad --> E[ExtractionError: final]
    C -- ok --> D[MarkItDown → pages<br/>slide / page / section labels]
    D -->|chunk.chunk_pages| F[chunks ≈1000 chars<br/>intro lines and short headings<br/>stay with the next block]
    F -->|embed.embed_documents| G[Ollama qwen3-embedding<br/>batches of 32, disk cache]
    G -->|store._insert_chunks| H[(material_chunks<br/>replace this model's rows<br/>in one transaction)]
    H --> I[materials.status = extracted]
```

| Step | Module | Output |
|---|---|---|
| Download | `storage.py` | Local temp file |
| Extract | `extract.py` | `[{number, kind, title, text}]` per page or slide |
| Chunk | `chunk.py` | `[{index, label, text, embed_text}]`. `embed_text` = header + text |
| Embed | `embed.py` | One vector per chunk (documents get no prefix, queries get an `Instruct:` prefix) |
| Store | `store.py` | Rows in `material_chunks` with `embedding_model` |

---

## 5. Pipeline B: chat reply (the main AI pipeline)

Each user message goes through four stages: **load context → detect intent → retrieve → generate and validate → save**.

### 5.1 Overview

```mermaid
flowchart TD
    J[chat_reply job<br/>chatId, messageId, model?] --> M[choose model<br/>teacher's pick if allowed, else CHAT_MODEL]
    M --> H[load last 12 messages<br/>+ failed materials + is any material ready?]
    H --> R{intent router<br/>checked in this order}

    R -- "1. 'mindmap' / 'peta konsep'" --> MM[Mindmap branch]
    R -- "2. pre-test / post-test" --> AS[Assessment branch]
    R -- "3. visualisasi / diagram / bagan" --> VI[Visual branch]
    R -- "4. 'buatkan materi …'" --> MG[Material generation branch]
    R -- "5. anything else" --> QA[RAG Q&A branch]

    MM & AS & VI & MG & QA --> CX{job cancelled<br/>by teacher?}
    CX -- yes --> DROP[discard reply,<br/>delete uploaded images]
    CX -- no --> SAVE[(INSERT chat_messages<br/>role=assistant, sources=chunk ids)]
    SAVE --> N[job done + NOTIFY chat]
```

The reply content is either Markdown text (Q&A, material) or a fenced JSON block that the web app renders:
`` ```mindmap ``, `` ```assessment ``, `` ```visual ``.

### 5.2 Retrieval: three strategies

| Branch | Retrieval | Why |
|---|---|---|
| RAG Q&A | `retrieve_context`: top-8 similarity, drop hits more than 0.15 below the best, add ±1 neighbour chunks, document order, cap 12 000 chars | Focused answer that keeps a topic whole when it continues on the next page |
| Mindmap, Assessment, Problem | `retrieve_all`: **every chunk** in reading order | Top-k skipped sections and made the output change between runs |
| Visual | `retrieve`: top-8, query = user message **+ last answer** | Requests like "visualisasikan penjelasan tadi" name no concept themselves |

All retrieval joins through `chat_materials`, so a chat never reads another chat's material. Follow-up messages (≤ 4 words, or "tadi", "contohnya", …) add the previous user question to the query.

```mermaid
flowchart LR
    Q[user query<br/>+ previous question if follow-up] --> QE[embed query<br/>Ollama, same model as index]
    QE --> V[(pgvector cosine search<br/>scoped by chat_materials)]
    V --> K[top-8 hits]
    K --> F[drop hits < best − 0.15]
    F --> N[add ±1 neighbour chunks]
    N --> O[sort in document order<br/>cap 12 000 chars]
    O --> P[group consecutive chunks<br/>into passages with page ranges]
```

### 5.3 Branch: RAG Q&A (`prompt.py`)

```mermaid
flowchart LR
    A[retrieve_context] --> B[search_web_context<br/>MS Learn + Wikipedia ID/EN<br/>≤ 5 results, 4 s timeout]
    B --> C[build_messages<br/>SYSTEM + MATERI passages<br/>+ REFERENSI INTERNET<br/>+ failed-file notes + history]
    C --> D[llm.chat<br/>provider default temperature]
    D --> E[clean_answer<br/>strip ASCII art, box chars,<br/>separator lines]
```

Answer rules: material first with page citations like `(Halaman 4)`, then a deeper explanation marked as outside the material, then the web sources used. With no material it answers from knowledge and web, and suggests "buatkan materi tentang …".

### 5.4 Branch: Mindmap (`mindmap.py`)

```mermaid
flowchart TD
    S{material ready?} -- yes --> A[retrieve_all]
    A --> H[extract_headings<br/>verbatim labels]
    A --> B{text > 9000 chars?}
    B -- no --> T[full text]
    B -- yes --> MAP[MAP: per 9000-char batch<br/>LLM outline JSON, temp 0]
    MAP --> RED[merged outline]
    T & RED & H --> G[REDUCE: LLM mindmap JSON, temp 0]

    S -- no --> TP{topic found?<br/>request / prev message / last heading}
    TP -- no --> ASK[reply: ask for a topic<br/>no AI call]
    TP -- yes --> WEB[OpenRouter web plugin<br/>≤ 6 results]
    WEB --> CHK{≥ 2 cited sources?}
    CHK -- no --> ERR[LLMError → job retried]
    CHK -- yes --> PC[outline + page excerpts<br/>as pseudo-chunks]
    PC --> G2[LLM mindmap JSON, temp 0]

    G & G2 --> VAL{validate:<br/>root → 5–7 materi →<br/>1–3 cakupan → 1–2 contoh}
    VAL -- invalid --> FIX[feed error back, retry<br/>max 2 attempts]
    FIX --> VAL
    VAL -- ok --> OUT[mindmap JSON<br/>web: source = domain only<br/>+ 'Sumber internet' list]
```

### 5.5 Branch: Assessment (`assessment.py`)

```mermaid
flowchart LR
    A[detect_kinds<br/>pretest / posttest / both] --> B{chunks?}
    B -- no --> H[reply: upload material first]
    B -- yes --> C[select_chunks<br/>≤ 14 000 chars, even sampling]
    C --> D[Pre-Test: LLM temp 0.3<br/>basic concepts]
    D --> V1{10 MCQ, A–D,<br/>1 key each?}
    V1 -- ok --> E[Post-Test: LLM temp 0.3<br/>application and analysis<br/>avoid pre-test questions]
    E --> V2{validate}
    V2 -- ok --> OUT[assessment JSON block]
```

### 5.6 Branch: Visualization (`visualize.py`)

```mermaid
flowchart TD
    A[retrieve top-8<br/>query + last answer] --> B{material, earlier answer<br/>or teacher's analogy?}
    B -- no --> ASK[reply: give me something to draw]
    B -- yes --> C{wants_illustration?<br/>analogi / ibarat / 'X seperti Y'}

    C -- no --> D[LLM visual JSON, temp 0.2]
    D --> V{validate type + limits<br/>concept · comparison · timeline<br/>flow · trace<br/>flow only for branches/loops}
    V -- invalid --> D
    V -- ok --> OUT[visual JSON block]

    C -- yes --> P[LLM illustration plan<br/>title, analogy, scene EN,<br/>mapping 2–5, code?]
    P --> IMG[OpenRouter Images API<br/>16:9, flat, no text<br/>≤ 2 attempts]
    IMG -- valid PNG/JPEG/WebP --> R2[(R2 visuals/teacher/uuid)]
    R2 --> OUT2[illustration JSON<br/>image: key, mime, alt]
    IMG -- failed --> FB[fallback: concept cards<br/>one per mapping pair]
    FB --> OUT
```

### 5.7 Branch: Material generation (`material_gen.py`)

```mermaid
flowchart LR
    A[wants_material<br/>explicit 'buatkan materi …'] --> B[description_from<br/>last 6 messages]
    B --> C[LLM material JSON, temp 0.4]
    C --> V{validate: 4–8 sections,<br/>3–5 objectives, exercises,<br/>no ASCII art / bad fences}
    V -- invalid, ≤ 2 tries --> C
    V -- ok --> MD[to_markdown + to_pages]
    MD --> EM[embed sections<br/>before any write]
    EM --> UP[(R2 materials/teacher/uuid.md)]
    UP --> TX[(one transaction:<br/>materials + chat_materials<br/>+ material_chunks)]
    TX -- fails --> RM[delete R2 object]
    TX -- ok --> REP[reply: notice + full Markdown]
```

After this, the generated material behaves like an uploaded file: Q&A, mindmap and tests can all use it.

---

## 6. Pipeline C: block problem (`generate_problem`)

```mermaid
flowchart LR
    A[problemId, chatId, focus?] --> B[retrieve_all]
    B --> C[last 10 problem titles<br/>to avoid duplicates]
    C --> D[LLM problem JSON, temp 0.6]
    D --> V{validate:<br/>fn + params,<br/>6–8 unique tests,<br/>2–3 examples, ≥ 2 hidden,<br/>toolbox groups}
    V --> N{run code.reference<br/>in node, 10 s:<br/>passes every test?}
    N -- no, ≤ 3 tries --> D
    V -- invalid, ≤ 3 tries --> D
    N -- yes --> S[(block_problems<br/>title, story, challenge)]
```

## 7. Pipeline D: session report (`generate_report`)

```mermaid
flowchart LR
    A[class_reports.input<br/>scores, missed questions,<br/>weak topics, absent students<br/>of one session] --> B[LLM feedback JSON, temp 0.3]
    B --> V{validate:<br/>≤ 6 items per list,<br/>percentages exist in input ±1,<br/>student names exist in input,<br/>practice questions not copied}
    V -- invalid, ≤ 3 tries --> B
    V -- ok --> S[(class_reports.feedback<br/>status = done)]
```

---

## 8. The shared generator pattern

Every AI output, whatever the branch, goes through the same loop. **Invalid output is never stored.**

```mermaid
flowchart LR
    P[build prompt<br/>system rules + MATERI + request] --> L[llm.chat<br/>json_mode=True, fixed temperature]
    L --> J[_clean_json<br/>strip fences, parse]
    J --> V{validate shape<br/>and limits}
    V -- ok --> R[return data]
    V -- rejected --> F[append raw output +<br/>'JSON ditolak: reason'<br/>to messages]
    F --> L
    V -- "out of attempts" --> E[raise LLMError → job retry]
```

| Generator | Temperature | Attempts | Context |
|---|---|---|---|
| Mindmap | 0.0 | 2 | Whole document (map-reduce above 9000 chars) or web |
| Visualization | 0.2 | 2 (+2 for the image) | Top-8 + last answer |
| Assessment | 0.3 | 2 | Whole document, ≤ 14 000 chars |
| Report | 0.3 | 3 | `class_reports.input` |
| Material | 0.4 | 2 | Last 6 messages |
| Problem | 0.6 | 3 | Whole document |
| RAG Q&A | provider default | job-level retry | Top-8 + neighbours + web |

---

## 9. The LLM layer (`llm.py`)

```mermaid
flowchart LR
    C[llm.chat model, messages] --> R{cloud prefix or<br/>endpoint = openrouter?}
    R -- yes --> OR[OpenRouter<br/>gemini-3.8-flash default<br/>gemini-3.5-flash-lite<br/>gemini-3.1-pro-preview<br/>deepseek / qwen]
    R -- no --> OL[Ollama local]
    OR -- quota error --> SH[retry with fewer tokens<br/>down to 512]
    OR & OL --> OUT[text / JSON]
    C2[chat_with_sources] --> ORW[OpenRouter + web plugin<br/>≤ 6 results, citations]
    C3[generate_image] --> ORI[OpenRouter Images API<br/>gemini-3.1-flash-image]
```

- Limits: 6144 output tokens, 300 s timeout.
- The teacher picks a model per chat. The worker accepts it only if it is in `llm.CHAT_MODEL_CHOICES`, otherwise it uses the default. Problem and report jobs always use the default.

---

## 10. End-to-end timeline (one material, one question)

```mermaid
sequenceDiagram
    actor U as Teacher
    participant API
    participant PG as Postgres
    participant W as Worker
    participant R2
    participant OL as Ollama
    participant OR as OpenRouter

    U->>API: upload modul.pdf
    API->>R2: store file
    API->>PG: INSERT extract job + NOTIFY
    PG-->>W: notify
    W->>R2: download
    W->>W: extract → chunk
    W->>OL: embed chunks
    W->>PG: material_chunks, status=extracted

    U->>API: "Apa itu perulangan?"
    API->>PG: INSERT chat_reply job + NOTIFY
    PG-->>W: notify (claimable: materials ready)
    W->>PG: last 12 messages
    W->>OL: embed query
    W->>PG: vector search (chat_materials scope)
    W->>W: web refs (Wikipedia, MS Learn)
    W->>OR: chat (MATERI + web + history)
    OR-->>W: answer
    W->>PG: INSERT assistant message + sources, NOTIFY chat
    PG-->>API: new message
    API-->>U: answer with page citations
```

---

## 11. Visualization brief

Use this as the data source for a custom diagram.

**Groups (swimlanes)**

1. *Clients*: Teacher/Student, Adikara Web, Adikara API
2. *Storage*: Postgres + pgvector, Cloudflare R2
3. *Worker core*: job loop, claim, retry/fail handler
4. *Ingestion*: download, extract, chunk, embed, store
5. *Chat pipeline*: context loader, intent router, retrieval, 5 branches, cancel check, save
6. *Generators*: mindmap, assessment, visualize, material_gen, problem_gen, report_gen, prompt
7. *AI providers*: Ollama (embed), OpenRouter (chat, web plugin, images), Wikipedia/MS Learn, node

**Main path (the spine)**

`Upload → R2 → extract job → Extract → Chunk → Embed → material_chunks → chat message → chat_reply job → Intent router → Retrieval → Generator → Validate → chat_messages → Web`

**Intent router edges** (checked in this order)

| # | Condition | Retrieval | Generator | Output block |
|---|---|---|---|---|
| 1 | mindmap / peta konsep | whole doc, or web search with no material | `mindmap.py` | ` ```mindmap ` |
| 2 | pre-test / post-test | whole doc | `assessment.py` | ` ```assessment ` |
| 3 | visualisasi / diagram | top-8 + last answer | `visualize.py` (+ image) | ` ```visual ` |
| 4 | buatkan materi … | none | `material_gen.py` → new material | Markdown |
| 5 | else | top-8 + neighbours + web | `prompt.py` + `llm.chat` | Markdown |

**Loops to draw**

- Job retry: service error → queued (15 s) → claim, at most 3 times.
- Generator retry: validation rejected → error fed back → LLM.
- Problem check: node answer key fails → LLM.
- Mindmap map-reduce: batches → outlines → one mindmap.

**Fallbacks and short-circuits to draw**

- No `CHAT_MODEL` → "contact admin" reply.
- Assessment with no material → "upload first" reply.
- Mindmap with no material and no topic → "which topic?" reply.
- Visual with nothing to draw from → "give me context" reply.
- Image fails → concept cards.
- Job cancelled → reply discarded, images deleted.
