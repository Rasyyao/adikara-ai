# adikara-ai: Cost per request and per session

What one AI request costs, what a full teacher session costs, and how that grows with usage. The token counts come from our own worker log. The prices come from OpenRouter (checked 2026-12-04).

For the job flow behind these numbers, see [AI_PIPELINE.md](AI_PIPELINE.md).

---

## 1. TL;DR

| | Default model (Gemini 3.8 Flash, current price) | Same model after the 50 % promo ends |
|---|---|---|
| One chat answer | **$0.006** (~Rp 100) | $0.013 |
| One mindmap | **$0.040** (~Rp 670) | $0.081 |
| One typical session (§4) | **$0.16** (~Rp 2,600) | $0.32 |
| 1,000 sessions / month | **~$160** (~Rp 2.6 jt) | ~$320 |

- **Mindmaps and normal chat answers make up about 65 % of a session's cost.** Chat answers are cheap one at a time, but teachers send a lot of them. A mindmap makes about 5 LLM calls.
- **One analogy picture (~$0.067) costs about as much as 11 chat answers.** It is the most expensive single step.
- **Embeddings, Wikipedia, MS Learn and the node check cost nothing per request.** Embeddings run on our own Ollama, so they only cost the hardware.
- **Risk:** OpenRouter lists Gemini 3.8 Flash as "50 % off". If the promo ends, every LLM cost here doubles. §6 covers this.

IDR figures assume Rp 16,500 per USD.

---

## 2. Where the money goes

Only the red nodes cost money per request. The green ones are free per request.

```mermaid
flowchart LR
    REQ([Request]) --> W[worker.py]
    W --> EMB[Ollama embeddings<br/>qwen3-embedding:0.6b<br/>$0, local]
    W --> WIKI[Wikipedia / MS Learn<br/>$0]
    W --> NODE[node answer check<br/>$0]
    W --> R2[Cloudflare R2<br/>≈ $0, no egress fee]
    W --> LLM[OpenRouter chat model<br/>$ per token]
    W --> WEBP[OpenRouter web plugin<br/>~$0.007–0.014 per call]
    W --> IMG[OpenRouter image model<br/>~$0.067 per picture]
    classDef paid fill:#fde2e1,stroke:#c0392b,color:#000
    classDef free fill:#e3f4e1,stroke:#2e7d32,color:#000
    class LLM,WEBP,IMG paid
    class EMB,WIKI,NODE,R2 free
```

| Cost item | Used by | Price |
|---|---|---|
| Chat model tokens | every `chat_reply`, `generate_problem`, `generate_report` | per 1M tokens (§3) |
| Web plugin (`chat_with_sources`) | mindmap **without** material only | ~$0.007 (Exa) to $0.014 (Google grounding) per call. We use $0.014 to stay on the safe side |
| Image (`generate_image`, 1K) | visual requests that ask for an illustration | ~$0.067 per image (estimate: ~1,120 image tokens × $60/M) |
| Embeddings (Ollama) | `extract`, generated material | $0 per request |
| R2 storage | uploads, generated `.md`, pictures | $0.015/GB-month, no egress fee. Rounds to $0 per request |

---

## 3. Model prices (OpenRouter, per 1M tokens)

| Model | Role in code | Input | Output |
|---|---|---|---|
| `google/gemini-3.8-flash` | **default** (`CHAT_MODEL`) | $0.75 | $3.75 |
| ↳ list price after promo | | $1.50 | $7.50 |
| `google/gemini-3.5-flash-lite` | old default, teacher can pick it | $0.30 | $2.50 |
| `google/gemini-3.1-pro-preview` | teacher can pick it | $2.00 | $12.00 |
| `deepseek/deepseek-v4.1-flash` | comparison only | $0.30 | $1.20 |
| `qwen/qwen3.8-flash` | comparison only | $0.15 | $0.47 |

**Checked against our own bill:** the log has 3 calls with a real `biaya=` value. All 3 match $0.75 / $3.75 to the cent. For example, `generate_report` used 4,206 input and 3,016 output tokens and was billed $0.0144645.

Output tokens include the model's hidden reasoning tokens. That is why output is the larger part of the bill even though prompts are longer.

---

## 4. Cost per request

### Measured tokens per request

From `logs/worker.log`, 2026-10-28 → 2026-12-02: 90 jobs and 131 OpenRouter calls. The averages include validation retries, such as a mindmap rejected once and generated again.

| Request | Jobs seen | LLM calls / job | Input tokens (avg) | Output tokens (avg) |
|---|---|---|---|---|
| Chat answer (RAG + web refs) | 40 | 1.0 | 4,886 | 701 |
| Visual (flow/concept card) | 17 | 1.4 | 4,709 | 635 |
| Pre-test (10 questions) | 6 | 1.2 | 4,838 | 1,456 |
| Post-test (10 questions) | 8 | 1.3 | 5,338 | 1,865 |
| Mindmap from material | 6 | **4.7** | 12,394 | 8,309 |
| Block problem (`generate_problem`) | 11 | 1.8 | 8,521 | 1,529 |
| Class report (`generate_report`) | 2 | 1.0 | 3,557 | 2,240 |
| Mindmap from web \* | 0 | 2 | ~7,000 | ~4,500 |
| Generated material \* | 0 | 1–2 | ~2,500 | ~6,000 |
| Visual with picture \* | 0 | 1.4 + 1 image | 4,709 | 635 |

\* No runs of these paths in the log yet, so the numbers are estimates from the prompt sizes in the code and the `MAX_TOKENS = 6144` cap.

`extract` makes no LLM call. It only does embeddings, so it is $0.

### Cost per request by model (USD)

| Request | **3.8 Flash** | 3.8 Flash (list) | 3.5 Flash Lite | 3.1 Pro | DeepSeek V4.1 | Qwen3.8 |
|---|---|---|---|---|---|---|
| Chat answer | **0.0063** | 0.0126 | 0.0032 | 0.0182 | 0.0023 | 0.0011 |
| Visual | **0.0059** | 0.0118 | 0.0030 | 0.0170 | 0.0022 | 0.0010 |
| Visual + picture \* | **0.0729** | 0.0788 | 0.0700 | 0.0840 | 0.0692 | 0.0680 |
| Pre-test | **0.0091** | 0.0182 | 0.0051 | 0.0272 | 0.0032 | 0.0014 |
| Post-test | **0.0110** | 0.0220 | 0.0063 | 0.0331 | 0.0038 | 0.0017 |
| Mindmap (material) | **0.0405** | 0.0809 | 0.0245 | 0.1245 | 0.0137 | 0.0058 |
| Mindmap (web) \* | **0.0361** | 0.0583 | 0.0274 | 0.0820 | 0.0215 | 0.0172 |
| Generated material \* | **0.0244** | 0.0488 | 0.0158 | 0.0770 | 0.0080 | 0.0032 |
| Block problem | **0.0121** | 0.0243 | 0.0064 | 0.0354 | 0.0044 | 0.0020 |
| Class report | **0.0111** | 0.0221 | 0.0067 | 0.0340 | 0.0038 | 0.0016 |

```mermaid
xychart-beta
    title "Cost per request, Gemini 3.8 Flash (US cents)"
    x-axis ["Answer", "Visual", "Pre-test", "Post-test", "Report", "Problem", "Material*", "Web mindmap*", "Mindmap", "Visual+pic*"]
    y-axis "cents" 0 --> 8
    bar [0.63, 0.59, 0.91, 1.10, 1.11, 1.21, 2.44, 3.61, 4.05, 7.29]
```

---

## 5. Cost per session

The session profiles below are assumptions, not measurements. Swap in real counts once the API tracks them.

| Profile | What happens |
|---|---|
| **Light** | 1 upload, 5 chat answers, 1 mindmap |
| **Typical** | 1 upload, 10 chat answers, 1 mindmap, 2 visuals, 1 pre-test, 1 post-test, 1 block problem, 1 class report |
| **Heavy** | Typical, plus 15 more answers, 1 more mindmap, 1 web mindmap, 3 visuals **with pictures** instead of 2 plain ones, 1 generated material, 2 more block problems |

| Profile | **3.8 Flash** | 3.8 Flash (list) | 3.5 Flash Lite | 3.1 Pro | DeepSeek V4.1 | Qwen3.8 |
|---|---|---|---|---|---|---|
| Light | **$0.072** | $0.144 | $0.041 | $0.215 | $0.025 | $0.011 |
| Typical | **$0.159** | $0.317 | $0.087 | $0.470 | $0.056 | $0.025 |
| Heavy | **$0.585** | $0.955 | $0.420 | $1.315 | $0.346 | $0.273 |

The heavy session costs much more mostly because of the 3 pictures ($0.20). Image cost is the same whatever chat model is picked, which is why Qwen and DeepSeek save less in that row.

### What makes up a typical session (3.8 Flash)

```mermaid
pie showData
    title Typical session = $0.159
    "10 chat answers" : 6.29
    "1 mindmap" : 4.05
    "1 block problem" : 1.21
    "2 visuals" : 1.18
    "1 class report" : 1.11
    "1 post-test" : 1.10
    "1 pre-test" : 0.91
```

(Values are US cents.)

### Typical session by model

```mermaid
xychart-beta
    title "Typical session cost by model (US cents)"
    x-axis ["Qwen3.8 Flash", "DeepSeek V4.1", "3.5 Flash Lite", "3.8 Flash", "3.8 Flash list", "3.1 Pro"]
    y-axis "cents" 0 --> 50
    bar [2.5, 5.6, 8.7, 15.9, 31.7, 47.0]
```

---

## 6. Monthly projection

Monthly cost = sessions × $0.159 (promo) or × $0.317 (list), typical profile.

| Sessions / month | 3.8 Flash (promo) | 3.8 Flash (list) | 3.1 Pro |
|---|---|---|---|
| 100 | $16 | $32 | $47 |
| 500 | $79 | $159 | $235 |
| 1,000 | $159 | $317 | $470 |
| 5,000 | $793 | $1,585 | $2,350 |
| 10,000 | $1,585 | $3,170 | $4,700 |

```mermaid
xychart-beta
    title "Monthly cost vs sessions (USD, typical session)"
    x-axis ["100", "500", "1k", "5k", "10k"]
    y-axis "USD / month" 0 --> 5000
    line [16, 79, 159, 793, 1585]
    line [32, 159, 317, 1585, 3170]
    line [47, 235, 470, 2350, 4700]
```

Lines from bottom to top: 3.8 Flash promo, 3.8 Flash list, 3.1 Pro.

Fixed costs are not included: the Postgres host, the Ollama embedding machine and R2 storage.

---

## 7. Ways to cut the cost

| Lever | Effect | Trade-off |
|---|---|---|
| Send bulk jobs (block problems, reports) through OpenRouter's `:batch` variant | −50 % on those jobs | Results arrive later, not in real time |
| Prompt caching for the whole-document context (mindmap, assessment) | Cache reads cost $0.075/M instead of $0.75/M | Needs the same prefix to be reused within a few minutes |
| Use 3.5 Flash Lite for the mindmap outline (map) stage only | Mindmap ~−40 % | Need to re-run `test/consistency_mindmap.py` (prompt/model change) |
| Show a confirm button before making a picture | Avoids the $0.067 picture on misfires | One extra click |
| Cap `MAX_TOKENS` per job type (the default 6144 is for long answers) | Bounds the worst case | Too low a cap truncates JSON and triggers a retry |

---

## 8. How to recompute

`llm.py` logs every OpenRouter call as `openrouter <- OK ... token: prompt=N jawaban=M biaya=$`. Since 2026-12-02 it also logs the real billed amount.

```bash
# total real spend logged so far
grep -o "biaya=[0-9.]*" logs/worker.log | cut -d= -f2 | paste -sd+ - | bc

# calls per job type
grep "openrouter <- OK" logs/worker.log | grep -oE "[0-9a-f]{8} [a-z_]+ #" | awk '{print $2}' | sort | uniq -c
```

Re-check prices on the OpenRouter model pages before using these numbers for billing. Gemini preview and promo prices change.

## 9. Limits of this estimate

- 128 of the 131 logged calls used **3.5 Flash Lite**, the default at the time. The 3.8 Flash costs above apply Flash Lite's token counts to the 3.8 Flash price. 3.8 Flash may reason more and produce more output tokens, so treat the 3.8 numbers as a floor.
- The sample is small: 2 reports and 6 mindmaps from material.
- The image price per 1K picture is derived from the token rate, not from a bill.
- The price of the web plugin depends on which search engine OpenRouter picks for Gemini.

## Sources

- [OpenRouter: Gemini 3.8 Flash](https://openrouter.ai/google/gemini-3.8-flash) · [batch variant](https://openrouter.ai/google/gemini-3.8-flash:batch) · [report on the 50 % promo](https://stackfutures.com/blog/gemini-38-flash-openrouter-pricing-2026/)
- [OpenRouter: Gemini 3.5 Flash Lite](https://openrouter.ai/google/gemini-3.5-flash-lite)
- [OpenRouter: Gemini 3.1 Pro Preview](https://openrouter.ai/models/google/gemini-3.1-pro-preview)
- [OpenRouter: Gemini 3.1 Flash Image](https://openrouter.ai/models/google/gemini-3.1-flash-image) · [preview pricing](https://openrouter.ai/models/google/gemini-3.1-flash-image-preview)
- [OpenRouter: DeepSeek V4.1 Flash vs Qwen3.8 Flash](https://openrouter.ai/compare/deepseek/deepseek-v4.1-flash/qwen/qwen3.8-flash)
- [OpenRouter web search docs](https://openrouter.ai/docs/guides/features/plugins/web-search)
