"""OpenRouter video generation client used by the ComfyUI node.

No ComfyUI imports here so it can be tested on its own.
The API key is never a node input: it would be saved into workflow JSON and
PNG/MP4 metadata. Lookup order: $OPENROUTER_API_KEY, then KEY_FILE, which the
Settings panel (Settings > OpenRouter API key) writes. The browser never gets
the full key back, only a masked form.
"""
from __future__ import annotations

import asyncio
import os
import re
import ssl
from typing import Awaitable, Callable

import aiohttp

# One key per machine, shared with the comfyui-openrouter MCP server.
KEY_FILE = os.path.expanduser("~/.config/comfyui-mcp/openrouter_key")
KEY_RE = re.compile(r"^sk-or-[A-Za-z0-9_-]{10,200}$")
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
PENDING = {"pending", "in_progress"}
DONE = "completed"
FAILED = {"failed", "cancelled", "expired"}

# Used when the live model list can't be fetched at startup.
FALLBACK_MODELS = [
    "bytedance/seedance-2.5-flash",
    "bytedance/seedance-2.5",
    "bytedance/seedance-2.0",
    "bytedance/seedance-2.0-fast",
    "bytedance/seedance-2.0-mini",
    "google/veo-3.1",
    "google/veo-3.1-fast",
    "google/veo-3.1-lite",
    "minimax/hailuo-2.3",
    "alibaba/wan-3.0",
    "x-ai/grok-imagine-video-1.5",
    "runway/gen-4.5",
]
DEFAULT_MODEL = "bytedance/seedance-2.5-flash"
POLL_INTERVAL = 5.0  # seconds between status checks


class OpenRouterError(Exception):
    pass


def friendly_network_errors(what: str, timeout_hint: str = ""):
    """Turn bare timeouts / connection errors (which have empty messages) into readable ones."""
    import functools

    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except OpenRouterError:
                raise
            except asyncio.TimeoutError as e:
                raise OpenRouterError(f"{what} timed out: OpenRouter didn't respond in time. {timeout_hint}".strip()) from e
            except aiohttp.ClientError as e:
                detail = str(e) or e.__class__.__name__
                raise OpenRouterError(f"{what} failed: couldn't reach OpenRouter ({detail}). "
                                      "Check your internet connection and try again.") from e
        return wrapper
    return deco


def base_url() -> str:
    return os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")


def read_saved_key() -> str:
    try:
        with open(KEY_FILE, encoding="utf-8") as f:
            return f.readline().strip()
    except OSError:
        return ""


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip() or read_saved_key()
    if not key:
        raise OpenRouterError(
            "No OpenRouter API key. Add it in ComfyUI: Settings > OpenRouter API key, "
            "or set the OPENROUTER_API_KEY environment variable."
        )
    return key


def mask_key(key: str) -> str:
    """'sk-or-v1-a2b…17f' style, like OpenRouter's own key labels."""
    key = (key or "").strip()
    return f"{key[:12]}…{key[-3:]}" if len(key) > 18 else "…"


def key_info() -> dict:
    env = os.environ.get("OPENROUTER_API_KEY", "").strip()
    saved = read_saved_key()
    active, source = (env, "env") if env else ((saved, "saved") if saved else ("", "none"))
    return {"configured": bool(active), "source": source,
            "masked": mask_key(active) if active else None,
            "saved": bool(saved), "saved_masked": mask_key(saved) if saved else None,
            "env_overrides_saved": bool(env and saved)}


def validate_key_format(key: str) -> str:
    key = (key or "").strip()
    if not KEY_RE.match(key):
        raise OpenRouterError("That doesn't look like an OpenRouter key (it should start with 'sk-or-').")
    return key


def save_key(key: str) -> None:
    """Write the key to KEY_FILE atomically, readable only by the current user."""
    key = validate_key_format(key)
    directory = os.path.dirname(KEY_FILE)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    tmp = f"{KEY_FILE}.tmp-{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(key + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, KEY_FILE)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def remove_key() -> bool:
    try:
        os.remove(KEY_FILE)
        return True
    except FileNotFoundError:
        return False


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _session(timeout: float) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout),
        connector=aiohttp.TCPConnector(ssl=_ssl_context()),
    )


def _headers(with_key: bool = True) -> dict:
    h = {"X-Title": "comfyui-openrouter-video"}
    if with_key:
        h["Authorization"] = f"Bearer {api_key()}"
    return h


async def _error_message(resp: aiohttp.ClientResponse) -> str:
    try:
        data = await resp.json(content_type=None)
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            return data["error"].get("message") or str(data["error"])
        return str(data)[:500]
    except Exception:
        return (await resp.text())[:500]


async def fetch_video_models(timeout: float = 8.0) -> dict[str, dict]:
    """Return {model_id: metadata} from /videos/models (no key needed)."""
    async with _session(timeout) as s:
        async with s.get(f"{base_url()}/videos/models", headers=_headers(with_key=False)) as resp:
            if resp.status != 200:
                raise OpenRouterError(f"HTTP {resp.status}: {await _error_message(resp)}")
            data = await resp.json(content_type=None)
    return {m["id"]: m for m in data.get("data", []) if isinstance(m, dict) and m.get("id")}


def build_request(model: str, prompt: str, *, duration: int | None = None,
                  resolution: str | None = None, aspect_ratio: str | None = None,
                  generate_audio: bool | None = None, seed: int | None = None,
                  first_frame_url: str | None = None, last_frame_url: str | None = None,
                  reference_urls: list[str] | None = None) -> dict:
    model, prompt = (model or "").strip(), (prompt or "").strip()
    if not model:
        raise OpenRouterError("Choose a model.")
    if not prompt:
        raise OpenRouterError("Write a prompt.")
    body: dict = {"model": model, "prompt": prompt}
    if duration is not None and duration != 0:
        body["duration"] = int(duration)
    if resolution:
        body["resolution"] = resolution
    if aspect_ratio and aspect_ratio != "auto":
        body["aspect_ratio"] = aspect_ratio
    if generate_audio is not None:
        body["generate_audio"] = bool(generate_audio)
    if seed:
        body["seed"] = int(seed)
    frames = []
    for frame_type, url in (("first_frame", first_frame_url), ("last_frame", last_frame_url)):
        if url:
            frames.append({"type": "image_url", "frame_type": frame_type, "image_url": {"url": url}})
    if frames:
        body["frame_images"] = frames
    if reference_urls:
        # Guides people/setting without pinning the opening frame.
        body["input_references"] = [{"type": "image_url", "image_url": {"url": u}} for u in reference_urls]
    return body


# Reference-image rules OpenRouter's model list doesn't expose, from the providers' docs.
# Veo 3.1 (Google): at most 3 reference images, and reference-to-video only renders 8 s clips.
REFERENCE_RULES = {
    "google/veo-3.1": {"max": 3, "durations": [8]},
    "google/veo-3.1-fast": {"max": 3, "durations": [8]},
}


def validate_references(body: dict) -> None:
    refs = body.get("input_references") or []
    rule = REFERENCE_RULES.get(body.get("model"))
    if not refs or not rule:
        return
    if len(refs) > rule["max"]:
        raise OpenRouterError(f"{body['model']} accepts at most {rule['max']} reference images; got {len(refs)}. "
                              "Disconnect some, or use a model like alibaba/wan-3.0 or bytedance/seedance-2.5.")
    if rule.get("durations") and body.get("duration") not in rule["durations"]:
        raise OpenRouterError(f"{body['model']} only makes {rule['durations']}-second videos when using reference "
                              f"images; set duration to {rule['durations'][0]}.")


def validate_request(body: dict, meta: dict | None) -> None:
    """Catch settings the model doesn't support before any credits are spent."""
    validate_references(body)
    if not meta:
        return  # unknown model metadata: let the API decide
    name = meta.get("name") or body["model"]

    def check(field, supported, label):
        value = body.get(field)
        if value is not None and supported and value not in supported:
            raise OpenRouterError(f"{name} doesn't support {label} {value!r}. Supported: {supported}")

    check("resolution", meta.get("supported_resolutions"), "resolution")
    check("aspect_ratio", meta.get("supported_aspect_ratios"), "aspect ratio")
    check("duration", meta.get("supported_durations"), "duration")
    supported_frames = meta.get("supported_frame_images") or []
    for frame in body.get("frame_images", []):
        if frame["frame_type"] not in supported_frames:
            raise OpenRouterError(f"{name} doesn't accept a {frame['frame_type']} image. "
                                  f"Supported: {supported_frames or 'none'}")
    if body.get("generate_audio") and meta.get("generate_audio") is False:
        raise OpenRouterError(f"{name} can't generate audio; turn generate_audio off.")


@friendly_network_errors("Submitting the video job", "The job may still have been created (and billed); check https://openrouter.ai/activity before running again.")
async def submit(body: dict, timeout: float = 300) -> str:
    async with _session(timeout) as s:
        async with s.post(f"{base_url()}/videos", json=body, headers=_headers()) as resp:
            if resp.status >= 300:
                raise OpenRouterError(f"Submit failed (HTTP {resp.status}): {await _error_message(resp)}")
            data = await resp.json(content_type=None)
    job_id = str(data.get("id") or "")
    if not JOB_ID_RE.match(job_id):
        raise OpenRouterError(f"Unexpected submit response: {str(data)[:300]}")
    return job_id


@friendly_network_errors("Checking the video job status")
async def wait_for_job(job_id: str, *, max_wait: float, poll_interval: float | None = None,
                       on_progress: Callable[[dict], None] | None = None,
                       check_cancel: Callable[[], None] | None = None,
                       sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> dict:
    """Poll until the job finishes. check_cancel may raise to abort (the job keeps
    running on OpenRouter's side)."""
    poll_interval = POLL_INTERVAL if poll_interval is None else poll_interval
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max_wait
    async with _session(60) as s:
        while True:
            async with s.get(f"{base_url()}/videos/{job_id}", headers=_headers()) as resp:
                if resp.status != 200:
                    raise OpenRouterError(f"Status check failed (HTTP {resp.status}): {await _error_message(resp)}")
                job = await resp.json(content_type=None)
            status = str(job.get("status") or "").lower()
            if on_progress:
                on_progress(job)
            if status == DONE:
                return job
            if status in FAILED:
                raise OpenRouterError(f"Video job {job_id} {status}: {job.get('error') or 'no details'}")
            if loop.time() >= deadline:
                raise OpenRouterError(
                    f"Gave up waiting after {int(max_wait)}s; job {job_id} is still {status or 'unknown'}. "
                    "It may still finish (and be billed) on OpenRouter."
                )
            # Sleep in short steps so a cancel in ComfyUI is noticed quickly.
            waited = 0.0
            while waited < poll_interval:
                if check_cancel:
                    check_cancel()
                step = min(0.5, poll_interval - waited)
                await sleep(step)
                waited += step


@friendly_network_errors("Downloading the video", "The video is still on OpenRouter; run again with the same inputs only after checking https://openrouter.ai/activity.")
async def download(job_id: str, dest_path: str, timeout: float = 600) -> int:
    """Stream the first output to dest_path atomically. Returns the byte count."""
    tmp = dest_path + ".part"
    size = 0
    try:
        async with _session(timeout) as s:
            async with s.get(f"{base_url()}/videos/{job_id}/content", params={"index": "0"},
                             headers=_headers()) as resp:
                if resp.status != 200:
                    raise OpenRouterError(f"Download failed (HTTP {resp.status}): {await _error_message(resp)}")
                ctype = resp.headers.get("Content-Type", "")
                if "json" in ctype or "text" in ctype:
                    raise OpenRouterError(f"Expected a video but got {ctype}: {(await resp.text())[:300]}")
                with open(tmp, "wb") as f:
                    async for chunk in resp.content.iter_chunked(1024 * 1024):
                        f.write(chunk)
                        size += len(chunk)
        if size == 0:
            raise OpenRouterError("Downloaded video is empty.")
        os.replace(tmp, dest_path)
        return size
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ------------------------------------------------------------------ images

DEFAULT_IMAGE_MODEL = "bytedance-seed/seedream-5-5"
FALLBACK_IMAGE_MODELS = [
    "bytedance-seed/seedream-5-5",
    "bytedance-seed/seedream-5-0-flash",
    "bytedance-seed/seedream-5-0-lite",
    "bytedance-seed/seedream-4.5",
    "google/gemini-3-pro-image",
    "google/gemini-3.1-flash-image",
    "openai/gpt-image-2",
    "openai/gpt-image-1-mini",
]
MAX_FILE_BYTES = 20 * 1024 * 1024


async def fetch_image_models(timeout: float = 8.0) -> dict[str, dict]:
    """Return {model_id: metadata} from /images/models (no key needed)."""
    async with _session(timeout) as s:
        async with s.get(f"{base_url()}/images/models", headers=_headers(with_key=False)) as resp:
            if resp.status != 200:
                raise OpenRouterError(f"HTTP {resp.status}: {await _error_message(resp)}")
            data = await resp.json(content_type=None)
    return {m["id"]: m for m in data.get("data", []) if isinstance(m, dict) and m.get("id")}


def file_to_data_url(path: str) -> str:
    """Exact bytes of a local file as a data URL (no re-encoding), or pass a URL through."""
    import base64
    import mimetypes
    src = (path or "").strip()
    if src.startswith(("http://", "https://", "data:")):
        return src
    src = os.path.expanduser(src)
    if not os.path.isfile(src):
        raise OpenRouterError(f"Image file not found: {src}")
    mime = mimetypes.guess_type(src)[0]
    if not mime or not mime.startswith("image/"):
        raise OpenRouterError(f"Not an image file: {src}")
    if os.path.getsize(src) > MAX_FILE_BYTES:
        raise OpenRouterError(f"Image file larger than {MAX_FILE_BYTES // (1024 * 1024)} MB: {src}")
    with open(src, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode('ascii')}"


def split_files(value: str | None) -> list[str]:
    return [line.strip() for line in (value or "").splitlines() if line.strip()]


def build_image_request(model: str, prompt: str, *, aspect_ratio: str | None = None,
                        resolution: str | None = None, n: int = 1, seed: int | None = None,
                        reference_urls: list[str] | None = None, meta: dict | None = None) -> dict:
    model, prompt = (model or "").strip(), (prompt or "").strip()
    if not model:
        raise OpenRouterError("Choose a model.")
    if not prompt:
        raise OpenRouterError("Write a prompt.")
    body: dict = {"model": model, "prompt": prompt}
    if aspect_ratio and aspect_ratio != "auto":
        body["aspect_ratio"] = aspect_ratio
    if resolution and resolution != "auto":
        body["resolution"] = resolution
    if n and int(n) > 1:
        body["n"] = int(n)
    # Seed is only sent to models that accept it; it still forces a rerun in ComfyUI.
    params = (meta or {}).get("supported_parameters") or {}
    if seed and (meta is None or "seed" in params):
        body["seed"] = int(seed)
    if reference_urls:
        body["input_references"] = [{"type": "image_url", "image_url": {"url": u}} for u in reference_urls]
    return body


def validate_image_request(body: dict, meta: dict | None) -> None:
    if not meta:
        return
    name = meta.get("name") or body["model"]
    params = meta.get("supported_parameters") or {}
    for field in ("aspect_ratio", "resolution"):
        value = body.get(field)
        spec = params.get(field)
        if value is None:
            continue
        if spec is None:
            raise OpenRouterError(f"{name} doesn't take a {field.replace('_', ' ')} setting; set it to auto.")
        if spec.get("type") == "enum" and value not in spec.get("values", []):
            raise OpenRouterError(f"{name} doesn't support {field.replace('_', ' ')} {value!r}. "
                                  f"Supported: {spec.get('values')}")

    def check_range(field, count, label):
        spec = params.get(field)
        if spec and spec.get("type") == "range":
            lo, hi = spec.get("min", 0), spec.get("max")
            if hi is not None and not (lo <= count <= hi):
                raise OpenRouterError(f"{name} accepts {lo}-{hi} {label}; got {count}.")

    check_range("n", body.get("n", 1), "images per run")
    refs = len(body.get("input_references", []))
    if refs:
        if "input_references" not in params and "image" not in (meta.get("architecture") or {}).get("input_modalities", []):
            raise OpenRouterError(f"{name} doesn't accept reference images.")
        check_range("input_references", refs, "reference images")


@friendly_network_errors("Generating the image",
                         "It may still have been generated and billed: check https://openrouter.ai/activity.")
async def generate_images(body: dict, timeout: float = 900) -> tuple[list[tuple[bytes, str]], dict]:
    """Return ([(image_bytes, media_type), ...], usage)."""
    import base64
    async with _session(timeout) as s:
        async with s.post(f"{base_url()}/images", json=body, headers=_headers()) as resp:
            if resp.status >= 300:
                raise OpenRouterError(f"Image generation failed (HTTP {resp.status}): {await _error_message(resp)}")
            data = await resp.json(content_type=None)
        images = []
        for item in data.get("data") or []:
            media_type = item.get("media_type") or "image/png"
            if item.get("b64_json"):
                images.append((base64.b64decode(item["b64_json"]), media_type))
            elif item.get("url"):
                async with s.get(item["url"]) as r:
                    if r.status != 200:
                        raise OpenRouterError(f"Downloading generated image failed (HTTP {r.status}).")
                    images.append((await r.read(), r.headers.get("Content-Type") or media_type))
    if not images:
        raise OpenRouterError(f"No image returned: {str(data)[:300]}")
    return images, data.get("usage") or {}


# ------------------------------------------------------------------ key check

async def check_key(key: str | None = None, timeout: float = 15) -> dict:
    """Ask OpenRouter whether a key works. Uses the configured key when none is given.
    Never returns the key itself."""
    source = "entered"
    if not (key or "").strip():
        key, source = api_key(), "saved"
    headers = {"X-Title": "comfyui-openrouter-byok", "Authorization": f"Bearer {key.strip()}"}
    async with _session(timeout) as s:
        async with s.get(f"{base_url()}/auth/key", headers=headers) as resp:
            if resp.status != 200:
                return {"valid": False, "source": source, "http_status": resp.status,
                        "error": await _error_message(resp)}
            data = (await resp.json(content_type=None)).get("data") or {}
    return {"valid": True, "source": source, "usage_usd": data.get("usage"),
            "limit_remaining_usd": data.get("limit_remaining"), "is_free_tier": data.get("is_free_tier")}


# ------------------------------------------------------------------ speech (TTS)

DEFAULT_SPEECH_MODEL = "heygen/heygen-voice-1-turbo"
FALLBACK_SPEECH_MODELS = [
    "heygen/heygen-voice-1-turbo",
    "heygen/heygen-voice-1",
    "elevenlabs/eleven-v3",
    "elevenlabs/eleven-flash-v2.5",
    "google/gemini-2.5-flash-tts",
    "microsoft/mai-voice-2.1",
    "hexgrad/kokoro-82m",
]
FORMAT_PREFERENCE = ("wav", "pcm", "mp3")  # lossless with a header, lossless raw, lossy


async def fetch_speech_models(timeout: float = 8.0) -> dict[str, dict]:
    """Return {model_id: metadata} from /audio/speech/models (no key needed)."""
    async with _session(timeout) as s:
        async with s.get(f"{base_url()}/audio/speech/models", headers=_headers(with_key=False)) as resp:
            if resp.status != 200:
                raise OpenRouterError(f"HTTP {resp.status}: {await _error_message(resp)}")
            data = await resp.json(content_type=None)
    return {m["id"]: m for m in data.get("data", []) if isinstance(m, dict) and m.get("id")}


def speech_params(meta: dict | None) -> dict:
    """The speech output parameters a model supports (voice, response_format, speed, instructions)."""
    for out in (meta or {}).get("output_modalities") or []:
        if out.get("type") == "speech":
            return out.get("supported_parameters") or {}
    return {}


def speech_input(meta: dict | None, kind: str) -> dict | None:
    for item in (meta or {}).get("input_modalities") or []:
        if item.get("type") == kind:
            return item
    return None


def pick_format(meta: dict | None) -> str:
    values = (speech_params(meta).get("response_format") or {}).get("values") or []
    for fmt in FORMAT_PREFERENCE:
        if fmt in values:
            return fmt
    return values[0] if values else "mp3"


def build_speech_request(model: str, text: str, *, voice: str | None = None, speed: float | None = None,
                         instructions: str | None = None, response_format: str | None = None,
                         reference_audio_url: str | None = None, reference_text: str | None = None,
                         meta: dict | None = None) -> dict:
    model, text = (model or "").strip(), (text or "").strip()
    if not model:
        raise OpenRouterError("Choose a model.")
    if not text:
        raise OpenRouterError("Write the text to speak.")
    params = speech_params(meta)
    body: dict = {"model": model, "input": text, "response_format": response_format or pick_format(meta)}
    voice = (voice or "").strip()
    voice_spec = params.get("voice") or {}
    # Some models ignore the preset voice when cloning from a reference clip.
    if voice and not (reference_audio_url and voice_spec.get("references") == "excluded"):
        body["voice"] = voice
    if speed is not None and abs(float(speed) - 1.0) > 1e-6:
        body["speed"] = round(float(speed), 3)
    if (instructions or "").strip():
        body["instructions"] = instructions.strip()
    if reference_audio_url:
        refs = [{"type": "input_audio", "input_audio": {"data": reference_audio_url}}]
        if (reference_text or "").strip():
            refs.append({"type": "text", "text": reference_text.strip()})
        body["input_references"] = refs
    return body


def validate_speech_request(body: dict, meta: dict | None) -> None:
    if not meta:
        return
    name = meta.get("name") or body["model"]
    params = speech_params(meta)
    voice_spec = params.get("voice") or {}
    if "voice" in body and voice_spec.get("type") == "enum" and body["voice"] not in voice_spec.get("values", []):
        raise OpenRouterError(f"{name} has no voice {body['voice']!r}.")
    if "speed" in body:
        spec = params.get("speed")
        if not spec:
            raise OpenRouterError(f"{name} has no speed control; leave speed at 1.0.")
        lo, hi = spec.get("min", 0), spec.get("max", 100)
        if not lo <= body["speed"] <= hi:
            raise OpenRouterError(f"{name} supports speed {lo}-{hi}; got {body['speed']}.")
    if "instructions" in body and "instructions" not in params:
        raise OpenRouterError(f"{name} doesn't take delivery instructions.")
    if "input_references" in body and not speech_input(meta, "audio"):
        raise OpenRouterError(f"{name} can't clone a voice from reference audio.")
    formats = (params.get("response_format") or {}).get("values")
    if formats and body["response_format"] not in formats:
        raise OpenRouterError(f"{name} can't return {body['response_format']}; supported: {formats}")


def parse_pcm_format(content_type: str, default_rate: int = 24000) -> tuple[int, int]:
    """'audio/pcm;rate=44100;channels=1' -> (44100, 1)."""
    rate, channels = default_rate, 1
    for part in (content_type or "").split(";")[1:]:
        k, _, v = part.strip().partition("=")
        if k.strip().lower() in ("rate", "sample_rate", "samplerate") and v.strip().isdigit():
            rate = int(v)
        elif k.strip().lower() == "channels" and v.strip().isdigit():
            channels = int(v)
    return rate, channels


@friendly_network_errors("Generating the voice")
async def synthesize(body: dict, timeout: float = 300) -> tuple[bytes, str]:
    """Return (audio_bytes, content_type)."""
    async with _session(timeout) as s:
        async with s.post(f"{base_url()}/audio/speech", json=body, headers=_headers()) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if resp.status >= 300:
                raise OpenRouterError(f"Voice generation failed (HTTP {resp.status}): {await _error_message(resp)}")
            if "json" in ctype:  # url delivery or an unexpected error body
                data = await resp.json(content_type=None)
                url = data.get("url") if isinstance(data, dict) else None
                if not url:
                    raise OpenRouterError(f"Expected audio but got: {str(data)[:300]}")
                async with s.get(url) as r:
                    if r.status != 200:
                        raise OpenRouterError(f"Downloading generated audio failed (HTTP {r.status}).")
                    return await r.read(), data.get("media_type") or r.headers.get("Content-Type", "")
            audio = await resp.read()
    if not audio:
        raise OpenRouterError("OpenRouter returned empty audio.")
    return audio, ctype


# ------------------------------------------------------------------ prices (dropdown labels)

def _usd(x: float) -> str:
    if x >= 100:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:.2f}".rstrip("0").rstrip(".")
    if x >= 0.01:
        s = f"{x:.3f}".rstrip("0")
        return "$" + (s + "0" if len(s.split(".")[1]) < 2 else s)  # $0.20, $0.05, $0.067
    return f"${x:.4f}".rstrip("0").rstrip(".") if x >= 0.0001 else f"${x:.2g}"


def _per_m(x: float) -> str:
    v = x * 1_000_000
    return f"${v:,.2f}".rstrip("0").rstrip(".") if v < 100 else f"${v:,.0f}"


def _float(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f


def video_price_label(meta: dict) -> str:
    """'from $0.05/s' using the cheapest per-second SKU. Token-priced models (Seedance) are
    estimated at their smallest size, 24 fps, 1024 px per token."""
    skus = meta.get("pricing_skus") or {}
    per_second = []
    for key, value in skus.items():
        price = _float(value)
        if price is None or price <= 0 or any(s in key for s in ("image_input", "input_images", "reference_input")):
            continue
        if key.startswith("cents_per") and "second" in key:
            per_second.append(price / 100)
        elif key.startswith(("duration_seconds", "long_duration_seconds", "reference_duration_seconds")):
            per_second.append(price)
    if per_second:
        return f"from {_usd(min(per_second))}/s"
    token_price = _float(skus.get("video_tokens"))
    sizes = []
    for s in meta.get("supported_sizes") or []:
        w, _, h = str(s).partition("x")
        if w.isdigit() and h.isdigit():
            sizes.append(int(w) * int(h))
    if token_price and sizes:
        return f"≈ from {_usd(min(sizes) * 24 / 1024 * token_price)}/s"
    return ""


def image_price_label(endpoint_pricing: list[dict]) -> str:
    out = [p for p in endpoint_pricing or [] if p.get("billable") == "output_image" and _float(p.get("cost_usd"))]
    per_image = [float(p["cost_usd"]) for p in out if p.get("unit") == "image"]
    if per_image:
        prefix = "from " if len(set(per_image)) > 1 else ""
        return f"{prefix}{_usd(min(per_image))}/image"
    per_token = [float(p["cost_usd"]) for p in out if p.get("unit") == "token"]
    if per_token:
        return f"{_per_m(min(per_token))}/M image tokens"
    other = sorted((float(p["cost_usd"]), p.get("unit")) for p in out if p.get("unit"))
    return f"from {_usd(other[0][0])}/{other[0][1]}" if other else ""


def speech_price_label(pricing: dict) -> str:
    prompt, completion = _float(pricing.get("prompt")) or 0, _float(pricing.get("completion")) or 0
    if prompt and completion:
        return f"{_per_m(prompt)} in + {_per_m(completion)} out /M tokens"
    if prompt:
        return f"{_per_m(prompt)}/M input tokens"
    if completion:
        return f"{_per_m(completion)}/M output tokens"
    return ""


async def fetch_image_prices(model_ids: list[str], timeout: float = 20.0, concurrency: int = 8) -> dict[str, str]:
    sem = asyncio.Semaphore(concurrency)
    labels: dict[str, str] = {}
    async with _session(timeout) as s:
        async def one(mid: str):
            async with sem:
                try:
                    async with s.get(f"{base_url()}/images/models/{mid}/endpoints",
                                     headers=_headers(with_key=False)) as resp:
                        if resp.status != 200:
                            return
                        data = await resp.json(content_type=None)
                except Exception:
                    return
            data = data.get("data", data) if isinstance(data, dict) else data
            endpoints = data.get("endpoints", []) if isinstance(data, dict) else data
            pricing = []
            for ep in endpoints if isinstance(endpoints, list) else []:
                pricing += ep.get("pricing") or []
            label = image_price_label(pricing)
            if label:
                labels[mid] = label
        await asyncio.gather(*(one(m) for m in model_ids))
    return labels


async def fetch_speech_prices(timeout: float = 10.0) -> dict[str, str]:
    async with _session(timeout) as s:
        async with s.get(f"{base_url()}/models", params={"output_modalities": "speech"},
                         headers=_headers(with_key=False)) as resp:
            if resp.status != 200:
                return {}
            data = await resp.json(content_type=None)
    labels = {}
    for m in data.get("data", []):
        label = speech_price_label(m.get("pricing") or {})
        if label and m.get("id"):
            labels[m["id"]] = label
    return labels
