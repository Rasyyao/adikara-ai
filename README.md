# adikara-ai

The AI worker for **Adikara**. It reads teaching material that teachers upload (PDF, PPTX, DOCX), indexes it in Postgres with pgvector, and answers jobs that the Adikara API puts in a queue:

| Job type | What it does | Main module |
|---|---|---|
| `extract` | Download the file from R2, extract text, chunk, embed, store in `material_chunks` | `extract.py`, `chunk.py`, `embed.py`, `store.py` |
| `chat_reply` | Answer a chat message with RAG. Detects requests for a mindmap, pre/post-test, or visualization | `worker.py`, `prompt.py`, `mindmap.py`, `assessment.py`, `visualize.py` |
| `generate_problem` | Build a block-puzzle + JavaScript problem from a material | `problem_gen.py` |
| `generate_report` | Turn one finished session's results into feedback for the teacher | `report_gen.py` |

The database schema belongs to the main `adikara` repo (the API). This repo only reads and writes tables that already exist: `jobs`, `materials`, `material_chunks`, `chats`, `chat_materials`, `chat_messages`, `block_problems`, `class_reports`, `teachers`.

See [docs/SPEC.md](docs/SPEC.md) for the full requirements, [.agents/ARCHITECTURE.md](.agents/ARCHITECTURE.md) for the design, and [.agents/AGENTS.md](.agents/AGENTS.md) for how AI coding agents work in this repo.

## Requirements

- Python 3.13
- Postgres with the `pgvector` extension, already migrated by the `adikara` API (default `localhost:5433`)
- [Ollama](https://ollama.com) running locally, for embeddings
- An OpenRouter API key, for chat models
- Cloudflare R2 bucket and keys (same as the API), for material files
- Node.js on `PATH`, used by `problem_gen.py` to run the teacher's JavaScript answer key

## Setup

```bash
# 1. Python environment
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Embedding model
ollama pull qwen3-embedding:0.6b

# 3. Configuration
cp .env.example .env
# then fill in DATABASE_URL, OPEN_ROUTER, R2_* and CHAT_MODEL
```

### Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `DATABASE_URL` | yes | Postgres connection, e.g. `postgresql://adikara:adikara@localhost:5433/adikara` |
| `OLLAMA_URL` | no | Ollama address. Default `http://localhost:11434` |
| `OPEN_ROUTER` | yes for chat | OpenRouter API key (`OPENROUTER_API_KEY` also works) |
| `CHAT_MODEL` | yes for chat | Chat model, default `gemini-3.8-flash` |
| `CHAT_ENDPOINT` | no | `openrouter` or `local` (Ollama) |
| `IMAGE_MODEL` | no | Picture model for analogy illustrations, default `google/gemini-3.1-flash-image` (OpenRouter) |
| `GEMINI_API` | no | Not used by the code. Gemini goes through OpenRouter |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET` | yes for `extract` | Cloudflare R2 storage |
| `R2_PUBLIC_URL` | no | Public read URL of the bucket |
| `OLLAMA_<NAME>_URL`, `OLLAMA_<NAME>_API_KEY` | no | Extra Ollama endpoints (e.g. `remote`) for evaluation |
| `LOG_LEVEL` | no | `DEBUG`, `INFO` (default), `WARNING` |

Real environment variables override `.env`. Never commit `.env`.

## Running

### The worker (what production runs)

```bash
source .venv/bin/activate
python worker.py
```

The worker `LISTEN`s on the Postgres channel `jobs`, processes queued jobs, and also sweeps every 30 seconds for jobs it missed or that a dead worker left `running` for more than 10 minutes. Logs go to the terminal and to `logs/worker.log` (rotating, 1 MB × 3). Each log line carries a job tag so you can `grep` one job.

You can run several workers at once. Jobs are claimed with `FOR UPDATE SKIP LOCKED`.

### Feeding it a job without the API

```bash
python enqueue.py data/test-modul.pdf [teacher-email]
```

This uploads the file to R2, creates a `materials` row and an `extract` job, and sends `NOTIFY jobs`. A running worker picks it up straight away.

### Command-line tools for development

All of these talk to the same Postgres and models as the worker.

```bash
# Check extraction and chunking of a file, no database needed. Writes chunks.txt
python main.py data/test-modul.pdf [max_chars]

# Full RAG round trip: index a file, search, answer
python search.py "Apa itu perulangan?" --file data/test-modul.pdf --k 5
python search.py "Apa itu perulangan?" --chat <chat-uuid> --k 5 --min-score 0.3
python search.py "Apa itu perulangan?" --no-llm          # retrieval only
python search.py "Apa itu perulangan?" --compare         # compare chat models

# Mindmap from a material
python mindmap.py --file data/test-modul.pdf --out mindmap.json

# Pre-test / post-test (10 multiple-choice questions each)
python assessment.py both --file data/test-modul.pdf --out assessment.json

# Generate teaching material from a description (prints Markdown)
python material_gen.py "Buatkan materi pengenalan array untuk SMK kelas 10, contoh JavaScript"

# Block-puzzle + JavaScript problem from a chat's material
python problem_gen.py --chat <chat-uuid> [--focus "perulangan"]
```

Run any of them with `--help` for all options.

## Tests

The tests live in `test/`. That folder is git-ignored here and tracked in its own repository, so clone it into `test/` if it is missing.

```bash
source .venv/bin/activate
python -m pytest test -q
```

`test_store.py`, `test_pipeline.py` and `test_problem_gen.py` need a real Postgres (`DATABASE_URL`) and Ollama. The others run without network access.

Evaluation scripts that are not unit tests:

```bash
python test/evaluate.py ...                 # compare embedding models / endpoints
python test/consistency_mindmap.py ...      # how stable mindmaps are across runs
```

## Project layout

```
worker.py        job loop, claim/finish/retry, chat_reply routing
enqueue.py       stand-in for the API upload route (testing)
extract.py       PDF/PPTX/DOCX -> pages (MarkItDown)
chunk.py         pages -> chunks (~1000 chars, keeps intro lines with what follows)
embed.py         Ollama embeddings, with a disk cache in cache/
store.py         pgvector indexing and retrieval (top-k and whole-document)
storage.py       Cloudflare R2 download
llm.py           chat over Ollama, OpenRouter or Gemini
prompt.py        system prompt, RAG context and web references
mindmap.py       4-level mindmap (root > materi > cakupan > contoh)
assessment.py    pre-test / post-test generation
visualize.py     structured diagrams: concept, comparison, timeline, flow, trace
material_gen.py  teaching material generated from a teacher's description (when there is no file)
problem_gen.py   block-puzzle + JavaScript problems, checked with node
report_gen.py    session report feedback for teachers
search.py, main.py   developer CLIs
data/            sample material
cache/           embedding cache (git-ignored)
logs/            worker logs (git-ignored)
```

## Troubleshooting

- **`DATABASE_URL belum diatur`**: `.env` is missing or not filled in.
- **Embedding jobs hang**: check that Ollama is running and `qwen3-embedding:0.6b` is pulled (`ollama list`).
- **`Penyimpanan belum diatur: R2_...`**: R2 variables are missing.
- **Chat reply says the model is not set**: set `CHAT_MODEL` and `OPEN_ROUTER`. The worker prints its model and whether the key is present at startup.
- **Chat reply waits forever**: `chat_reply` jobs wait until every material in that chat has left the `uploaded` state. Look for a stuck `extract` job.
