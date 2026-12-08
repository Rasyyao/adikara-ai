import base64
import binascii
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request

import embed

log = logging.getLogger("llm")

TIMEOUT = 300
NUM_CTX = 8192
MAX_TOKENS = 6144
MIN_TOKENS_ON_RETRY = 512   # lebih kecil dari ini balasan tidak berguna; langsung gagal dengan pesan kuota
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_LITE_MODEL = "gemini-3.5-flash-lite"   # model lama; tetap ada untuk perbandingan
DEFAULT_DEEPSEEK_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_QWEN_MODEL = "qwen/qwen3.8-flash"
DEFAULT_CHAT_MODEL = DEFAULT_GEMINI_MODEL
DEFAULT_IMAGE_MODEL = "google/gemini-3.1-flash-image"
GEMINI_PRO_MODEL = "google/gemini-3.1-pro-preview"

# model yang boleh dipilih guru di chat (id -> nama tampilan); id lain dari payload job tidak pernah dipakai
CHAT_MODEL_CHOICES: dict[str, str] = {
    DEFAULT_GEMINI_MODEL: "Gemini 3.8 Flash",
    GEMINI_LITE_MODEL: "Gemini 3.5 Flash Lite",
    GEMINI_PRO_MODEL: "Gemini 3.1 Pro",
}
IMAGE_TIMEOUT = 180
IMAGE_MAX_BYTES = 8_000_000
IMAGE_MIN_BYTES = 1_000

COMPARE_MODELS: tuple[str, ...] = (
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_QWEN_MODEL,
    GEMINI_LITE_MODEL,
    DEFAULT_GEMINI_MODEL,
)

MODEL_ALIASES: dict[str, str] = {
    "deepseek": DEFAULT_DEEPSEEK_MODEL,
    "deepseek-v4.1-flash": DEFAULT_DEEPSEEK_MODEL,
    "deepseek v4.1 flash": DEFAULT_DEEPSEEK_MODEL,
    "deepseek v 4.1 flash": DEFAULT_DEEPSEEK_MODEL,
    "deepseek-v-4.1-flash": DEFAULT_DEEPSEEK_MODEL,
    "qwen": DEFAULT_QWEN_MODEL,
    "qwen-3.8-flash": DEFAULT_QWEN_MODEL,
    "qwen 3.8 flash": DEFAULT_QWEN_MODEL,
    "qwen3.8-flash": DEFAULT_QWEN_MODEL,
    "qwen3.8 flash": DEFAULT_QWEN_MODEL,
    "gemini": DEFAULT_GEMINI_MODEL,
    "gemini-3.8-flash": DEFAULT_GEMINI_MODEL,
    "gemini 3.8 flash": DEFAULT_GEMINI_MODEL,
    "gemini 3.8-flash": DEFAULT_GEMINI_MODEL,
    "gemini-3.5-flash-lite": GEMINI_LITE_MODEL,
    "gemini 3.5-flash-lite": GEMINI_LITE_MODEL,
    "gemini 3.5 flash lite": GEMINI_LITE_MODEL,
    "gemini-3.1-pro": GEMINI_PRO_MODEL,
    "gemini 3.1 pro": GEMINI_PRO_MODEL,
    "gemini-3.1-pro-preview": GEMINI_PRO_MODEL,
}

OPENROUTER_PREFIXES = (
    "openrouter/",
    "deepseek/",
    "qwen/",
    "google/",
    "anthropic/",
    "meta-llama/",
    "mistralai/",
    "openai/",
    "x-ai/",
)


# Pesan yang boleh dilihat guru untuk tiap jenis kegagalan (pesan teknisnya hanya masuk log).
USER_MESSAGES: dict[str, str] = {
    "credits": "Kuota layanan AI sudah habis. Hubungi admin untuk menambah saldo, lalu coba lagi.",
    "auth": "Kunci layanan AI tidak valid atau dicabut. Hubungi admin.",
    "rate_limit": "Layanan AI sedang sibuk. Coba lagi sebentar lagi.",
    "upstream": "Layanan AI sedang gangguan. Coba lagi beberapa saat lagi.",
    "network": "Server tidak bisa menjangkau layanan AI. Coba lagi beberapa saat lagi.",
}

# Saran untuk pengembang, ikut tercetak di log agar penyebabnya langsung terlihat.
HINTS: dict[str, str] = {
    "credits": "saldo/limit key OpenRouter habis -> top up di https://openrouter.ai/settings/credits atau naikkan limit key",
    "auth": "OPEN_ROUTER di .env salah/dicabut -> buat key baru di https://openrouter.ai/settings/keys",
    "rate_limit": "terkena rate limit -> tunggu sebentar atau pakai model lain",
    "upstream": "penyedia model sedang bermasalah -> coba lagi nanti atau ganti CHAT_MODEL",
    "network": "tidak ada koneksi keluar -> cek internet/proxy/DNS dari mesin worker",
    "bad_request": "permintaan ditolak -> cek nama model (CHAT_MODEL) dan ukuran prompt",
    "invalid_json": "model mengembalikan JSON rusak -> cek log 'TERPOTONG' (max_tokens habis) atau model mengulang teks",
}


class LLMError(Exception):
    """Kegagalan layanan AI. str(e) teknis (untuk log); `user_message` aman ditampilkan ke guru."""

    def __init__(self, message: str, kind: str = "unknown", status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status

    @property
    def user_message(self) -> str | None:
        return USER_MESSAGES.get(self.kind)

    @property
    def hint(self) -> str | None:
        return HINTS.get(self.kind)


def _classify_http(status: int) -> str:
    if status == 402:
        return "credits"
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    if status in (408, 500, 502, 503, 504):
        return "upstream"
    return "bad_request"


def _error_text(body: str) -> str:
    """Ambil pesan inti dari body error OpenRouter ({"error": {"message": ...}}); kalau bukan JSON, potong saja."""
    try:
        data = json.loads(body)
        message = data.get("error", {}).get("message") if isinstance(data, dict) else None
        if isinstance(message, str) and message.strip():
            return message.strip()
    except ValueError:
        pass
    return body[:500]


def _affordable_tokens(message: str) -> int | None:
    """OpenRouter 402: 'You requested up to 6144 tokens, but can only afford 5921' -> 5921."""
    match = re.search(r"can only afford (\d+)", message)
    return int(match.group(1)) if match else None


def resolve_model(model: str) -> str:
    cleaned = model.strip()
    key = re.sub(r"\s+", " ", cleaned.lower())
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    key_hyphen = key.replace(" ", "-")
    if key_hyphen in MODEL_ALIASES:
        return MODEL_ALIASES[key_hyphen]
    return cleaned


def openrouter_api_key() -> str | None:
    embed.load_env()
    return (
        os.environ.get("OPEN_ROUTER", "").strip()
        or os.environ.get("OPENROUTER_API_KEY", "").strip()
        or os.environ.get("OPEN_ROUTER_API_KEY", "").strip()
        or None
    )


def _is_openrouter(model: str, endpoint: str) -> bool:
    """Semua model cloud (termasuk Gemini) lewat OpenRouter; hanya endpoint Ollama yang tetap lokal."""
    ep = endpoint.strip().lower()
    if ep in ("openrouter", "open_router", "gemini"):
        return True
    m = resolve_model(model).lower()
    return m.startswith(OPENROUTER_PREFIXES + ("gemini", "models/gemini"))


def provider_name(model: str, endpoint: str = "local") -> str:
    if _is_openrouter(model, endpoint):
        return "openrouter"
    return endpoint or "local"


def _chat_ollama(model: str, messages: list[dict], endpoint: str = "local", json_mode: bool = False,
                 temperature: float | None = None) -> str:
    try:
        base, api_key, key_var = embed._endpoint_config(endpoint)
        headers = embed._auth_headers(base, api_key, key_var)
    except embed.EmbedError as e:
        raise LLMError(str(e)) from e
    req_body: dict = {"model": model, "messages": messages, "stream": False,
                      "options": {"num_ctx": NUM_CTX}}
    if temperature is not None:
        req_body["options"]["temperature"] = temperature
    if json_mode:
        req_body["format"] = "json"
    body = json.dumps(req_body).encode("utf-8")
    request = urllib.request.Request(f"{base}/api/chat", data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace").strip()
        raise LLMError(f"Ollama menolak permintaan untuk model '{model}' (HTTP {e.code}): {detail}") from e
    except OSError as e:
        raise LLMError(f"Tidak bisa terhubung ke Ollama di {base}: {getattr(e, 'reason', e)}") from e
    except (http.client.HTTPException, ValueError) as e:
        raise LLMError(f"Respons dari Ollama tidak bisa dibaca: {e}") from e

    message = payload.get("message") if isinstance(payload, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise LLMError(f"Ollama tidak mengembalikan jawaban untuk model '{model}'.")
    # model "thinking" menaruh penalarannya di <think>...</think>; guru hanya perlu jawabannya
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not content:
        raise LLMError("Model mengembalikan jawaban kosong.")
    return content


def _chat_openrouter(model: str, messages: list[dict], json_mode: bool = False,
                     temperature: float | None = None) -> str:
    return _openrouter_message(model, messages, json_mode=json_mode, temperature=temperature)[0]


def _openrouter_message(model: str, messages: list[dict], json_mode: bool = False,
                        temperature: float | None = None, plugins: list[dict] | None = None) -> tuple[str, dict]:
    """Satu panggilan chat OpenRouter; mengembalikan (isi jawaban, pesan lengkap) agar anotasi sumber bisa dibaca."""
    api_key = openrouter_api_key()
    if not api_key:
        raise LLMError("OPEN_ROUTER belum diatur di .env.", kind="auth")
    clean_model = resolve_model(model).removeprefix("openrouter/").removeprefix("models/").strip()
    if clean_model.startswith("gemini"):
        clean_model = f"google/{clean_model}"
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
    max_tokens = MAX_TOKENS
    payload = None
    for attempt in (1, 2):
        req_body: dict = {"model": clean_model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            req_body["temperature"] = temperature
        if json_mode:
            req_body["response_format"] = {"type": "json_object"}
        if plugins:
            req_body["plugins"] = plugins
        body = json.dumps(req_body).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST", headers=headers)
        log.info("    openrouter -> model=%s pesan=%d prompt=%d karakter max_tokens=%d json=%s web=%s (percobaan %d)",
                 clean_model, len(messages), prompt_chars, max_tokens, json_mode, bool(plugins), attempt)
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace").strip()
            text = _error_text(raw)
            kind = _classify_http(e.code)
            log.warning("    openrouter <- HTTP %d (%s) setelah %.2fs: %s", e.code, kind, time.perf_counter() - started, text)
            afford = _affordable_tokens(text) if kind == "credits" else None
            if afford is not None and attempt == 1:
                # saldo cukup untuk jawaban yang lebih pendek: coba sekali lagi dengan batas token yang sanggup dibayar
                reduced = int(afford * 0.97)
                if reduced >= MIN_TOKENS_ON_RETRY:
                    log.warning("    saldo hanya cukup %d token; mencoba ulang dengan max_tokens=%d (jawaban bisa lebih pendek)",
                                afford, reduced)
                    max_tokens = reduced
                    continue
            raise LLMError(f"OpenRouter menolak permintaan untuk model '{clean_model}' (HTTP {e.code}): {text}",
                           kind=kind, status=e.code) from e
        except OSError as e:
            log.warning("    openrouter x gagal terhubung setelah %.2fs: %s", time.perf_counter() - started, getattr(e, "reason", e))
            raise LLMError(f"Tidak bisa terhubung ke OpenRouter API: {getattr(e, 'reason', e)}", kind="network") from e
        except (http.client.HTTPException, ValueError) as e:
            raise LLMError(f"Respons dari OpenRouter tidak bisa dibaca: {e}", kind="upstream") from e

    choices = payload.get("choices") if isinstance(payload, dict) else None
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    finish = first.get("finish_reason")
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
        reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
        log.info("    openrouter <- OK %.2fs token: prompt=%s jawaban=%s (penalaran=%s) biaya=%s selesai=%s",
                 time.perf_counter() - started, usage.get("prompt_tokens"), usage.get("completion_tokens"),
                 reasoning, usage.get("cost"), finish)
    else:
        log.info("    openrouter <- OK %.2fs selesai=%s", time.perf_counter() - started, finish)
    if finish == "length":
        # batas max_tokens tercapai: jawaban terpotong; JSON hampir pasti tidak lengkap
        log.warning("    openrouter jawaban TERPOTONG di max_tokens=%d (json=%s)", max_tokens, json_mode)

    if not isinstance(choices, list) or not choices:
        raise LLMError(f"OpenRouter tidak mengembalikan pilihan jawaban untuk model '{clean_model}'.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    if not isinstance(content, str):
        raise LLMError(f"Format jawaban OpenRouter untuk model '{clean_model}' tidak dikenali.")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not content:
        raise LLMError(f"Model OpenRouter '{clean_model}' mengembalikan jawaban kosong.")
    return content, message


WEB_RESULTS = 6
MAX_CITATIONS = 8


def _citations(message: dict) -> list[dict]:
    """Sumber web dari anotasi url_citation: unik per URL, hanya http(s), paling banyak MAX_CITATIONS."""
    out: list[dict] = []
    seen: set[str] = set()
    for ann in message.get("annotations") or []:
        cite = ann.get("url_citation") if isinstance(ann, dict) and ann.get("type") == "url_citation" else None
        url = str(cite.get("url") or "").strip() if isinstance(cite, dict) else ""
        if not url.startswith(("https://", "http://")) or url in seen:
            continue
        seen.add(url)
        out.append({"url": url, "title": " ".join(str(cite.get("title") or url).split())[:200],
                    "content": str(cite.get("content") or "").strip()})
        if len(out) >= MAX_CITATIONS:
            break
    return out


def chat_with_sources(model: str, messages: list[dict], endpoint: str = "openrouter",
                      max_results: int = WEB_RESULTS) -> tuple[str, list[dict]]:
    """Jawaban model yang lebih dulu mencari di internet (plugin web OpenRouter), beserta sumber yang dikutip:
    (isi, [{url, title, content}]). Hanya untuk model lewat OpenRouter; Ollama lokal tidak bisa mencari web."""
    resolved = resolve_model(model)
    if not _is_openrouter(resolved, endpoint):
        raise LLMError(f"Pencarian internet hanya tersedia lewat OpenRouter, bukan endpoint '{endpoint}'.")
    content, message = _openrouter_message(resolved, messages, plugins=[{"id": "web", "max_results": max_results}])
    return content, _citations(message)


def chat(model: str, messages: list[dict], endpoint: str = "local", json_mode: bool = False,
         temperature: float | None = None) -> str:
    resolved = resolve_model(model)
    # temperature hanya diteruskan bila diminta, sehingga jalur chat biasa tidak berubah
    extra = {} if temperature is None else {"temperature": temperature}
    if _is_openrouter(resolved, endpoint):
        return _chat_openrouter(resolved, messages, json_mode=json_mode, **extra)
    return _chat_ollama(resolved, messages, endpoint, json_mode=json_mode, **extra)


def image_model() -> str:
    """Ambil nama model gambar dari IMAGE_MODEL di .env, atau gunakan model bawaan."""
    embed.load_env()
    return os.environ.get("IMAGE_MODEL", "").strip() or DEFAULT_IMAGE_MODEL


def _image_mime(data: bytes) -> str | None:
    """Deteksi tipe MIME gambar dari magic bytes; None bila bukan PNG/JPEG/WebP."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def generate_image(prompt: str, model: str | None = None, aspect_ratio: str = "16:9",
                   resolution: str = "1K") -> tuple[bytes, str]:
    """Buat satu gambar lewat endpoint /images OpenRouter dan kembalikan (bytes, mime)."""
    api_key = openrouter_api_key()
    if not api_key:
        raise LLMError("OPEN_ROUTER belum diatur di .env.", kind="auth")
    chosen = (model or image_model()).strip()
    url = f"{OPENROUTER_BASE_URL}/images"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req_body = {
        "model": chosen,
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "response_format": "b64_json",
    }
    body = json.dumps(req_body).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST", headers=headers)
    log.info("    openrouter image -> model=%s prompt=%d karakter", chosen, len(prompt))
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=IMAGE_TIMEOUT) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace").strip()
        text = _error_text(raw)
        kind = _classify_http(e.code)
        log.warning("    openrouter image <- HTTP %d (%s) setelah %.2fs: %s",
                    e.code, kind, time.perf_counter() - started, text)
        raise LLMError(f"OpenRouter menolak permintaan gambar untuk model '{chosen}' (HTTP {e.code}): {text}",
                       kind=kind, status=e.code) from e
    except OSError as e:
        log.warning("    openrouter image x gagal terhubung setelah %.2fs: %s",
                    time.perf_counter() - started, getattr(e, "reason", e))
        raise LLMError(f"Tidak bisa terhubung ke OpenRouter API: {getattr(e, 'reason', e)}", kind="network") from e
    except (http.client.HTTPException, ValueError) as e:
        raise LLMError(f"Respons gambar dari OpenRouter tidak bisa dibaca: {e}", kind="upstream") from e

    items = payload.get("data") if isinstance(payload, dict) else None
    first = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else None
    b64 = first.get("b64_json") if first else None
    if not isinstance(b64, str) or not b64.strip():
        raise LLMError("Model gambar tidak mengembalikan gambar.", kind="upstream")
    try:
        data = base64.b64decode(b64.strip(), validate=True)
    except (binascii.Error, ValueError) as e:
        raise LLMError(f"Data gambar base64 tidak valid: {e}", kind="upstream") from e
    mime = _image_mime(data)
    if not (IMAGE_MIN_BYTES <= len(data) <= IMAGE_MAX_BYTES) or mime is None:
        raise LLMError("Gambar dari model tidak valid.", kind="upstream")

    usage = payload.get("usage") if isinstance(payload, dict) else None
    cost = usage.get("cost") if isinstance(usage, dict) else None
    log.info("    openrouter image <- OK %.2fs biaya=%s", time.perf_counter() - started, cost)
    return data, mime
