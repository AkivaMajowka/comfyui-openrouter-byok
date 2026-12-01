"""ComfyUI nodes: generate images and videos with OpenRouter models using your own key."""
from __future__ import annotations

import base64
import json
import io as _io
import logging
import mimetypes
import os
import re
import time

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl, io

from . import client

log = logging.getLogger("openrouter-byok")


# {model_id: metadata}; filled at startup by load_models().
MODELS: dict[str, dict] = {}
IMAGE_MODELS: dict[str, dict] = {}
SPEECH_MODELS: dict[str, dict] = {}

RESOLUTIONS = ["480p", "720p", "1080p", "2K", "4K"]
ASPECT_RATIOS = ["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
IMAGE_ASPECT_RATIOS = ["auto", "1:1", "4:3", "3:4", "5:4", "4:5", "3:2", "2:3", "16:9", "9:16", "21:9", "2:1", "1:2"]
IMAGE_RESOLUTIONS = ["auto", "1K", "1.5K", "2K", "4K"]
MAX_INLINE_IMAGE_BYTES = 8 * 1024 * 1024
REFERENCE_SLOTS = 9  # separate reference inputs on the video node (each may be a batch)
MAX_REFERENCES = 16  # sanity cap on images per request; providers enforce their own limits


async def load_models() -> None:
    for label, target, fetch in (("video", MODELS, client.fetch_video_models),
                                 ("image", IMAGE_MODELS, client.fetch_image_models),
                                 ("voice", SPEECH_MODELS, client.fetch_speech_models)):
        try:
            target.update(await fetch())
            log.info("[openrouter] loaded %d %s models", len(target), label)
        except Exception as e:  # offline startup must not break ComfyUI
            log.warning("[openrouter] could not fetch %s model list (%s); using built-in list", label, e)


def _options(loaded: dict, fallback: list[str], default: str) -> list[str]:
    ids = sorted(loaded) if loaded else list(fallback)
    if default in ids:
        ids.remove(default)
    return [default] + ids


def model_options() -> list[str]:
    return _options(MODELS, client.FALLBACK_MODELS, client.DEFAULT_MODEL)


def image_model_options() -> list[str]:
    return _options(IMAGE_MODELS, client.FALLBACK_IMAGE_MODELS, client.DEFAULT_IMAGE_MODEL)


def image_to_data_url(image, index: int = 0, jpeg: bool = False) -> str:
    """One image of a ComfyUI IMAGE batch ([B,H,W,C] floats 0..1) -> data URL (re-encoded).
    jpeg=True sends a high-quality JPEG (several times smaller; fine for references)."""
    arr = image[index].detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)[index]
    arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    img = Image.fromarray(arr).convert("RGB")
    buf = _io.BytesIO()
    if jpeg:
        img.save(buf, format="JPEG", quality=92)
        return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    img.save(buf, format="PNG")
    mime = "image/png"
    if buf.tell() > MAX_INLINE_IMAGE_BYTES:
        buf = _io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def reference_image_list(slots) -> list:
    """Autogrow slots {'image_1': IMAGE, 'image_2': IMAGE, ...} -> single images in slot order
    (batches are split into their images)."""
    if not slots:
        return []
    def slot_number(name):
        digits = "".join(ch for ch in str(name) if ch.isdigit())
        return int(digits) if digits else 0
    images = []
    for name in sorted(slots, key=slot_number):
        tensor = slots[name]
        if tensor is None:
            continue
        images += [tensor[i:i + 1] for i in range(int(tensor.shape[0]))]
    return images


def batch_to_data_urls(image, limit: int) -> list[str]:
    """Several references go as high-quality JPEG (PNGs of 2K images are several MB each and make
    slow models time out); a single image to edit stays lossless when it fits."""
    count = min(int(image.shape[0]), limit)
    return [image_to_data_url(image, i, jpeg=count > 1) for i in range(count)]


def bytes_to_tensor_batch(blobs: list[bytes]) -> torch.Tensor:
    """Decode image bytes into a ComfyUI IMAGE batch; later images are resized to the first's size."""
    frames, size = [], None
    for blob in blobs:
        img = ImageOps.exif_transpose(Image.open(_io.BytesIO(blob))).convert("RGB")
        size = size or img.size
        if img.size != size:
            img = img.resize(size, Image.LANCZOS)
        frames.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0))
    return torch.stack(frames)


def _pick(image_input, file_input, label):
    if image_input is not None and file_input:
        raise client.OpenRouterError(f"Connect either {label} or {label}_file, not both.")
    if file_input:
        return client.file_to_data_url(file_input)
    if image_input is not None:
        return image_to_data_url(image_input)
    return None


class OpenRouterVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OpenRouterVideoBYOK",
            display_name="OpenRouter Video (my key)",
            category="OpenRouter",
            description=(
                "Generate a video with an OpenRouter video model (Seedance, Veo, Hailuo, Wan...) "
                "billed to your own OpenRouter key. Each run spends credits; ComfyUI won't rerun "
                "it unless an input changes."
            ),
            inputs=[
                io.Combo.Input("model", options=model_options(), default=client.DEFAULT_MODEL,
                               tooltip="OpenRouter video model."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="What should happen in the video."),
                io.Int.Input("duration", default=5, min=-1, max=60,
                             tooltip="Seconds. 0 = model default, -1 = let the model choose (if supported)."),
                io.Combo.Input("resolution", options=RESOLUTIONS, default="720p"),
                io.Combo.Input("aspect_ratio", options=ASPECT_RATIOS, default="16:9",
                               tooltip="'auto' lets the model decide (e.g. follow the first frame)."),
                io.Boolean.Input("generate_audio", default=True),
                io.Int.Input("seed", default=0, min=0, max=2147483647,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="0 = no seed. Changing it forces a new (paid) generation."),
                io.Int.Input("max_wait_minutes", default=15, min=1, max=60, advanced=True,
                             tooltip="Stop waiting after this long. The job may still finish on OpenRouter."),
                io.Image.Input("first_frame", optional=True, tooltip="Optional start frame (image-to-video)."),
                io.Image.Input("last_frame", optional=True, tooltip="Optional end frame."),
                io.Autogrow.Input(
                    "reference_images",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, REFERENCE_SLOTS + 1)],
                        min=0,
                    ),
                    tooltip="Optional reference images for people, products, style or setting. Connect one and "
                            "another slot appears (up to 9; a batch counts as several). Unlike first_frame, the "
                            "video doesn't have to start on them. How many a model accepts varies by provider.",
                ),
                io.String.Input("first_frame_file", optional=True, force_input=True,
                                tooltip="Start frame as an exact file (e.g. the 'files' output of OpenRouter "
                                        "Image). Sent byte-for-byte, which Seedance needs for Seedream faces."),
                io.String.Input("last_frame_file", optional=True, force_input=True,
                                tooltip="End frame as an exact file."),
                io.String.Input("reference_files", optional=True, force_input=True,
                                tooltip="Reference image files, one path per line, sent byte-for-byte. Added after "
                                        "the reference_images."),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
                io.String.Output(display_name="job_id"),
            ],
        )

    @classmethod
    async def execute(cls, model, prompt, duration, resolution, aspect_ratio, generate_audio, seed,
                      max_wait_minutes=15, first_frame=None, last_frame=None, reference_images=None,
                      first_frame_file=None, last_frame_file=None, reference_files=None) -> io.NodeOutput:
        images = reference_image_list(reference_images)
        files = client.split_files(reference_files)
        if len(images) + len(files) > MAX_REFERENCES:
            raise client.OpenRouterError(
                f"Too many reference images ({len(images) + len(files)}); the limit here is {MAX_REFERENCES}.")
        refs = [image_to_data_url(img, jpeg=True) for img in images] + [client.file_to_data_url(p) for p in files]
        body = client.build_request(
            model, prompt, duration=duration, resolution=resolution, aspect_ratio=aspect_ratio,
            generate_audio=generate_audio, seed=seed,
            first_frame_url=_pick(first_frame, first_frame_file, "first_frame"),
            last_frame_url=_pick(last_frame, last_frame_file, "last_frame"),
            reference_urls=refs or None,
        )
        client.validate_request(body, MODELS.get(model))
        client.api_key()  # fail before submitting if no key is configured

        upload_mb = len(json.dumps(body)) / 1e6
        log.info("[openrouter-video] submitting %s (%d reference image(s), %.1f MB upload)",
                 model, len(body.get("input_references") or []), upload_mb)
        job_id = await client.submit(body)
        log.info("[openrouter-video] submitted %s with %s", job_id, model)
        pbar = comfy.utils.ProgressBar(100)

        def on_progress(job):
            progress = job.get("progress")
            if isinstance(progress, (int, float)):
                pbar.update_absolute(min(int(progress), 99))

        await client.wait_for_job(
            job_id, max_wait=max_wait_minutes * 60, on_progress=on_progress,
            check_cancel=comfy.model_management.throw_exception_if_processing_interrupted,
        )
        out_dir = os.path.join(folder_paths.get_output_directory(), "openrouter")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{job_id}.mp4")
        size = await client.download(job_id, path)
        pbar.update_absolute(100)
        log.info("[openrouter-video] saved %s (%d bytes)", path, size)
        return io.NodeOutput(InputImpl.VideoFromFile(path), job_id)


class OpenRouterImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OpenRouterImageBYOK",
            display_name="OpenRouter Image (my key)",
            category="OpenRouter",
            description=(
                "Generate or edit images with an OpenRouter image model (Seedream, GPT Image, Nano Banana...) "
                "billed to your own OpenRouter key. Each run spends credits; ComfyUI won't rerun it unless "
                "an input changes."
            ),
            inputs=[
                io.Combo.Input("model", options=image_model_options(), default=client.DEFAULT_IMAGE_MODEL,
                               tooltip="OpenRouter image model."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="The image to create, or the edit to make to the reference image(s)."),
                io.Combo.Input("aspect_ratio", options=IMAGE_ASPECT_RATIOS, default="auto",
                               tooltip="'auto' lets the model decide (often follows the reference image)."),
                io.Combo.Input("resolution", options=IMAGE_RESOLUTIONS, default="auto",
                               tooltip="Size tier. 'auto' uses the model default. Not every model has one."),
                io.Int.Input("images", default=1, min=1, max=10,
                             tooltip="How many images to ask for (each is billed). Many models only make 1."),
                io.Int.Input("seed", default=0, min=0, max=2147483647,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="0 = no seed. Only sent to models that support it; changing it always "
                                     "forces a new (paid) generation."),
                io.Image.Input("reference_image", optional=True,
                               tooltip="Optional image(s) to edit or take guidance from. Every image in the "
                                       "batch is sent."),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.String.Output(display_name="files",
                                 tooltip="Paths of the original files, one per line. Connect to the video "
                                         "node's *_file inputs to send them unmodified."),
            ],
        )

    @classmethod
    async def execute(cls, model, prompt, aspect_ratio, resolution, images, seed,
                      reference_image=None) -> io.NodeOutput:
        meta = IMAGE_MODELS.get(model)
        refs = batch_to_data_urls(reference_image, 16) if reference_image is not None else None
        body = client.build_image_request(model, prompt, aspect_ratio=aspect_ratio, resolution=resolution,
                                          n=images, seed=seed, reference_urls=refs, meta=meta)
        client.validate_image_request(body, meta)
        client.api_key()

        results, usage = await client.generate_images(body)
        out_dir = os.path.join(folder_paths.get_output_directory(), "openrouter", "images")
        os.makedirs(out_dir, exist_ok=True)
        stem = f"{re.sub(r'[^A-Za-z0-9]+', '-', model).strip('-')}_{time.strftime('%Y%m%d-%H%M%S')}"
        paths = []
        for i, (blob, media_type) in enumerate(results):
            ext = (mimetypes.guess_extension(media_type.split(";")[0].strip()) or ".png").replace(".jpe", ".jpg")
            path = os.path.join(out_dir, f"{stem}_{i + 1}{ext}")
            with open(path, "wb") as f:  # original bytes, untouched
                f.write(blob)
            paths.append(path)
        log.info("[openrouter-image] %s -> %d image(s), cost %s", model, len(paths), usage.get("cost"))
        return io.NodeOutput(bytes_to_tensor_batch([b for b, _ in results]), "\n".join(paths))


# ------------------------------------------------------------------ voice (TTS)

def _speech_option(model_id: str, meta: dict | None) -> io.DynamicCombo.Option:
    """Per-model inputs: that model's voice list, plus speed/instructions only if supported."""
    params = client.speech_params(meta)
    inputs = []
    voice = params.get("voice") or {}
    if voice.get("type") == "enum" and voice.get("values"):
        inputs.append(io.Combo.Input("voice", options=list(voice["values"]), default=voice["values"][0],
                                     tooltip="Preset voice for this model."))
    else:
        inputs.append(io.String.Input("voice", default="", tooltip="Voice id for this model (optional for "
                                      "some providers). Leave empty for the provider default."))
    speed = params.get("speed")
    if speed:
        lo, hi = float(speed.get("min", 0.5)), float(speed.get("max", 2.0))
        inputs.append(io.Float.Input("speed", default=min(max(1.0, lo), hi), min=lo, max=hi, step=0.05,
                                     tooltip=f"Speaking speed ({lo}-{hi})."))
    if "instructions" in params:
        inputs.append(io.String.Input("instructions", multiline=True, default="",
                                      tooltip="Delivery directions, e.g. 'warm, excited, slightly fast'."))
    return io.DynamicCombo.Option(model_id, inputs)


def speech_model_options() -> list[io.DynamicCombo.Option]:
    ids = _options(SPEECH_MODELS, client.FALLBACK_SPEECH_MODELS, client.DEFAULT_SPEECH_MODEL)
    return [_speech_option(i, SPEECH_MODELS.get(i)) for i in ids]


def audio_to_wav_data_url(audio: dict) -> str:
    """ComfyUI AUDIO -> 16-bit WAV data URL (for voice-clone references)."""
    import wave
    waveform = audio["waveform"]
    rate = int(audio.get("sample_rate") or audio.get("sampler_rate") or 44100)
    data = waveform[0].detach().cpu().float().clamp(-1, 1).numpy()  # [channels, samples]
    pcm = (data.T * 32767.0).round().astype("<i2")
    buf = _io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(data.shape[0])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode_audio(blob: bytes, content_type: str) -> tuple[dict, bytes, str]:
    """Return (ComfyUI AUDIO, bytes to save, file extension). Raw PCM is saved as WAV."""
    import wave
    ctype = (content_type or "").lower()
    if ctype.startswith("audio/pcm") or ctype.startswith("audio/l16") or ctype == "application/octet-stream":
        rate, channels = client.parse_pcm_format(content_type)
        usable = len(blob) - len(blob) % (2 * channels)
        samples = np.frombuffer(blob[:usable], dtype="<i2").astype(np.float32) / 32768.0
        waveform = torch.from_numpy(samples.reshape(-1, channels).T.copy())[None]
        buf = _io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(channels)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(blob[:usable])
        return {"waveform": waveform, "sample_rate": rate}, buf.getvalue(), ".wav"
    import av
    with av.open(_io.BytesIO(blob)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate or stream.rate
        chunks = []
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.dtype.kind == "i":
                arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
            if frame.format.is_packed:  # interleaved [1, samples*channels]
                arr = arr.reshape(-1, len(frame.layout.channels)).T
            chunks.append(arr.astype(np.float32))
    if not chunks:
        raise client.OpenRouterError("The returned audio contained no samples.")
    waveform = torch.from_numpy(np.concatenate(chunks, axis=1))[None]
    ext = ".mp3" if "mpeg" in ctype or "mp3" in ctype else (".wav" if "wav" in ctype else ".audio")
    return {"waveform": waveform, "sample_rate": int(rate)}, blob, ext


class OpenRouterVoice(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OpenRouterVoiceBYOK",
            display_name="OpenRouter Voice (my key)",
            category="OpenRouter",
            description=(
                "Text-to-speech with an OpenRouter voice model (HeyGen, ElevenLabs, Gemini, MAI Voice, "
                "Kokoro...) billed to your own OpenRouter key. Pick a model to see its voices."
            ),
            inputs=[
                io.String.Input("text", multiline=True, default="", tooltip="What to say."),
                io.DynamicCombo.Input("model", options=speech_model_options(),
                                      tooltip="OpenRouter voice model; its voices and options appear below."),
                io.Int.Input("seed", default=0, min=0, max=2147483647,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Not sent to the API. Change it to force a new (paid) take."),
                io.Audio.Input("reference_audio", optional=True,
                               tooltip="Optional voice sample to clone (models that support it, e.g. HeyGen). "
                                       "Only use voices you have the right to use."),
                io.String.Input("reference_transcript", optional=True, default="", multiline=True,
                                tooltip="Optional: the exact words spoken in reference_audio (improves cloning)."),
            ],
            outputs=[
                io.Audio.Output(display_name="audio"),
                io.String.Output(display_name="file", tooltip="Path of the saved audio file."),
            ],
        )

    @classmethod
    async def execute(cls, text, model, seed=0, reference_audio=None, reference_transcript="") -> io.NodeOutput:
        model_id = model["model"]
        meta = SPEECH_MODELS.get(model_id)
        body = client.build_speech_request(
            model_id, text, voice=model.get("voice"), speed=model.get("speed"),
            instructions=model.get("instructions"),
            reference_audio_url=audio_to_wav_data_url(reference_audio) if reference_audio is not None else None,
            reference_text=reference_transcript, meta=meta,
        )
        client.validate_speech_request(body, meta)
        client.api_key()

        blob, content_type = await client.synthesize(body)
        audio, file_bytes, ext = decode_audio(blob, content_type)
        out_dir = os.path.join(folder_paths.get_output_directory(), "openrouter", "audio")
        os.makedirs(out_dir, exist_ok=True)
        voice = re.sub(r"[^A-Za-z0-9]+", "-", str(body.get("voice") or "default")).strip("-")[:40]
        stem = f"{re.sub(r'[^A-Za-z0-9]+', '-', model_id).strip('-')}_{voice}_{time.strftime('%Y%m%d-%H%M%S')}"
        path = os.path.join(out_dir, stem + ext)
        with open(path, "wb") as f:
            f.write(file_bytes)
        seconds = audio["waveform"].shape[-1] / audio["sample_rate"]
        log.info("[openrouter-voice] %s (%s) -> %.1fs, saved %s", model_id, body.get("voice"), seconds, path)
        return io.NodeOutput(audio, path)
