"""Tests for the OpenRouter image and video nodes, using ComfyUI's real custom-node loader and a
fake OpenRouter server (no network, no credits).

Run from the ComfyUI folder with its venv:
  .venv/bin/python -m unittest discover -s custom_nodes/comfyui-openrouter-byok/tests -v
"""
import asyncio
import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))
sys.path.insert(0, COMFY_ROOT)

GOOD_KEY = "sk-or-v1-" + "a2b" + "0" * 58 + "17f"
BAD_KEY = "sk-or-v1-" + "dead" * 16
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"v" * 4096
MODELS = {"data": [
    {"id": "bytedance/seedance-2.5-flash", "name": "ByteDance: Seedance 2.5 Flash",
     "supported_resolutions": ["480p", "720p"], "supported_aspect_ratios": ["16:9", "9:16", "1:1"],
     "supported_durations": [-1, 4, 5, 6], "supported_frame_images": ["first_frame", "last_frame"],
     "generate_audio": True},
    {"id": "google/veo-3.1", "name": "Google: Veo 3.1", "supported_resolutions": ["720p", "1080p"],
     "supported_durations": [4, 6, 8], "supported_frame_images": ["first_frame"], "generate_audio": True},
    {"id": "silent/model", "name": "Silent", "generate_audio": False},
]}


def _png(color, size=(10, 6)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


IMAGE_MODELS = {"data": [
    {"id": "bytedance-seed/seedream-5-5", "name": "Seedream 5.5",
     "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
     "supported_parameters": {"resolution": {"type": "enum", "values": ["1K", "1.5K", "2K"]},
                              "aspect_ratio": {"type": "enum", "values": ["1:1", "4:3", "5:4", "auto"]},
                              "n": {"type": "range", "min": 1, "max": 1},
                              "input_references": {"type": "range", "min": 0, "max": 2}}},
    {"id": "bytedance-seed/seedream-4.5", "name": "Seedream 4.5",
     "architecture": {"input_modalities": ["image", "text"], "output_modalities": ["image"]},
     "supported_parameters": {"aspect_ratio": {"type": "enum", "values": ["1:1", "4:3"]},
                              "resolution": {"type": "enum", "values": ["1K", "2K", "4K"]},
                              "n": {"type": "range", "min": 1, "max": 4}, "seed": {"type": "boolean"}}},
    {"id": "openai/gpt-image-1-mini", "name": "GPT Image 1 Mini",
     "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
     "supported_parameters": {"aspect_ratio": {"type": "enum", "values": ["1:1", "3:2", "auto"]},
                              "n": {"type": "range", "min": 1, "max": 10}}},
]}


def _speech_model(mid, name, voices=None, formats=("mp3", "pcm"), speed=None, instructions=False,
                  audio_refs=False):
    params = {"response_format": {"type": "enum", "values": list(formats)}}
    params["voice"] = ({"type": "enum", "values": voices, "references": "excluded"} if voices
                       else {"type": "unknown"})
    if speed:
        params["speed"] = {"type": "range", "min": speed[0], "max": speed[1]}
    if instructions:
        params["instructions"] = {"type": "unknown"}
    inputs = [{"type": "text"}] + ([{"type": "audio", "supported_inputs": {"references": {"min": 1, "max": 1}}}]
                                   if audio_refs else [])
    return {"id": mid, "name": name, "input_modalities": inputs,
            "output_modalities": [{"type": "speech", "supported_parameters": params}]}


SPEECH_MODELS = {"data": [
    _speech_model("heygen/heygen-voice-1-turbo", "HeyGen Voice Turbo", ["nadine", "bram"], ("pcm",), audio_refs=True),
    _speech_model("hexgrad/kokoro-82m", "Kokoro", ["af_heart", "am_adam"], speed=(0.25, 4)),
    _speech_model("google/gemini-2.5-flash-tts", "Gemini TTS", ["Kore", "Puck"], ("pcm", "wav"), instructions=True),
    _speech_model("fish-audio/s1", "Fish S1", None, speed=(0.5, 2), instructions=True),
]}


def _tone_pcm(seconds=0.25, rate=44100):
    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * 440 * t) * 12000).astype("<i2").tobytes()


def _wav(seconds=0.5, rate=24000, channels=1):
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(_tone_pcm(seconds, rate) * channels if channels == 1 else _tone_pcm(seconds, rate * channels))
    return buf.getvalue()


class Fake(BaseHTTPRequestHandler):
    requests = []
    jobs = {}  # job_id -> list of statuses returned on successive polls
    content = {}  # job_id -> (content_type, bytes)
    png_out = []
    mp3 = b""
    url_image = b""

    def log_message(self, *a):
        pass

    def _send(self, code, payload, ctype="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        Fake.requests.append(("GET", self.path, dict(self.headers), None))
        path, _, query = self.path.partition("?")
        if path == "/videos/models":
            return self._send(200, MODELS)
        if path == "/auth/key":
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {GOOD_KEY}" or auth == "Bearer sk-or-v1-test":
                return self._send(200, {"data": {"label": "x", "usage": 0.67, "limit_remaining": None,
                                                 "is_free_tier": False}})
            return self._send(401, {"error": {"code": 401, "message": "User not found."}})
        if path == "/images/models":
            return self._send(200, IMAGE_MODELS)
        if path == "/audio/speech/models":
            return self._send(200, SPEECH_MODELS)
        if path.startswith("/images/models/") and path.endswith("/endpoints"):
            mid = path[len("/images/models/"):-len("/endpoints")]
            pricing = {"bytedance-seed/seedream-5-5": [{"billable": "output_image", "unit": "image", "cost_usd": 0.02},
                                                       {"billable": "output_image", "unit": "image", "cost_usd": 0.035,
                                                        "variant": "high_resolution"},
                                                       {"billable": "input_image", "unit": "image", "cost_usd": 0.008}],
                       "openai/gpt-image-1-mini": [{"billable": "output_image", "unit": "token", "cost_usd": 8e-06}]}
            if mid not in pricing:
                return self._send(404, {"error": {"message": "nope"}})
            return self._send(200, {"data": {"id": mid, "endpoints": [{"provider_name": "X", "pricing": pricing[mid]}]}})
        if path == "/models" and "output_modalities=speech" in query:
            return self._send(200, {"data": [
                {"id": "heygen/heygen-voice-1-turbo", "pricing": {"prompt": "0.000004", "completion": "0"}},
                {"id": "google/gemini-2.5-flash-tts", "pricing": {"prompt": "0.0000005", "completion": "0.00001"}}]})
        if path == "/files/generated.jpg":
            return self._send(200, Fake.url_image, "image/jpeg")
        parts = path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "videos" and parts[1] in Fake.jobs:
            seq = Fake.jobs[parts[1]]
            status = seq.pop(0) if len(seq) > 1 else seq[0]
            job = {"id": parts[1], "status": status}
            if status == "in_progress":
                job["progress"] = 40
            if status == "failed":
                job["error"] = "content moderation"
            return self._send(200, job)
        if len(parts) == 3 and parts[2] == "content" and parts[1] in Fake.content:
            ctype, data = Fake.content[parts[1]]
            return self._send(200, data, ctype)
        return self._send(404, {"error": {"code": 404, "message": "Not Found"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        Fake.requests.append(("POST", self.path, dict(self.headers), body))
        if self.path == "/audio/speech":
            if body["input"].startswith("fail"):
                return self._send(400, {"error": {"code": 400, "message": "text too long for this voice"}})
            if body["response_format"] == "pcm":
                return self._send(200, _tone_pcm(), "audio/pcm;rate=44100;channels=1")
            if body["response_format"] == "wav":
                return self._send(200, _wav(), "audio/wav")
            return self._send(200, Fake.mp3, "audio/mpeg")
        if self.path == "/images":
            prompt = body["prompt"]
            if prompt.startswith("fail"):
                return self._send(400, {"error": {"code": 400, "message": "prompt rejected by provider"}})
            if prompt.startswith("url"):
                return self._send(200, {"created": 1, "data": [
                    {"url": f"http://127.0.0.1:{self.server.server_address[1]}/files/generated.jpg",
                     "media_type": "image/jpeg"}]})
            n = body.get("n", 1)
            data = [{"b64_json": base64.b64encode(Fake.png_out[i % len(Fake.png_out)]).decode(),
                     "media_type": "image/png"} for i in range(n)]
            return self._send(200, {"created": 1, "data": data, "usage": {"cost": 0.04}})
        if self.path == "/videos":
            if body["prompt"].startswith("sloooow"):
                import time as _t
                _t.sleep(1.0)
            job_id = "gen-vid-" + body["prompt"].split()[0]
            return self._send(202, {"id": job_id, "status": "pending"})
        return self._send(404, {"error": {"message": "nope"}})


class NodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        os.environ["OPENROUTER_BASE_URL"] = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-test"

        import folder_paths
        import nodes as comfy_nodes
        cls.tmp = tempfile.TemporaryDirectory()
        folder_paths.set_output_directory(cls.tmp.name)
        cls.loaded = asyncio.run(comfy_nodes.load_custom_node(PKG_DIR))
        cls.node_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("OpenRouterVideoBYOK")
        cls.display = comfy_nodes.NODE_DISPLAY_NAME_MAPPINGS.get("OpenRouterVideoBYOK")
        pkg_name = os.path.basename(PKG_DIR)
        pkg = sys.modules[next(m for m in sys.modules if m == pkg_name or m.endswith(os.sep + pkg_name)
                               or m.endswith("." + pkg_name))]
        cls.client = sys.modules[pkg.__name__ + ".client"]
        cls.nodes_mod = sys.modules[pkg.__name__ + ".nodes"]
        cls.client.POLL_INTERVAL = 0.01
        cls.image_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("OpenRouterImageBYOK")
        cls.voice_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("OpenRouterVoiceBYOK")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def setUp(self):
        Fake.requests.clear()
        Fake.jobs.clear()
        Fake.content.clear()
        Fake.png_out = [_png((255, 0, 0)), _png((0, 0, 255))]
        os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-test"
        self._key_file = self.client.KEY_FILE
        self.client.KEY_FILE = os.path.join(tempfile.mkdtemp(dir=self.tmp.name), "cfg", "openrouter_key")

    def tearDown(self):
        self.client.KEY_FILE = self._key_file

    def run_node(self, **kw):
        args = dict(model="bytedance/seedance-2.5-flash", prompt="fox running", duration=5,
                    resolution="720p", aspect_ratio="16:9", generate_audio=True, seed=0,
                    max_wait_minutes=1)
        args.update(kw)
        return asyncio.run(self.node_cls.execute(**args))

    def submitted(self):
        return [r[3] for r in Fake.requests if r[0] == "POST" and r[1] == "/videos"]

    # -- loading -------------------------------------------------------------
    def test_loads_through_comfyui_loader(self):
        self.assertTrue(self.loaded)
        self.assertIsNotNone(self.node_cls)
        self.assertEqual(self.display, "OpenRouter Video (my key)")

    def test_model_list_comes_from_api_with_default_first(self):
        inputs = self.node_cls.INPUT_TYPES()
        options = inputs["required"]["model"][0]
        if isinstance(options, str):  # newer COMBO format
            options = inputs["required"]["model"][1]["options"]
        self.assertEqual(options[0], "bytedance/seedance-2.5-flash")
        self.assertIn("google/veo-3.1", options)
        self.assertIn("first_frame", inputs["optional"])
        self.assertIn("last_frame", inputs["optional"])
        self.assertNotIn("api_key", json.dumps(inputs))  # key must never be a widget

    def test_outputs(self):
        self.assertEqual(tuple(self.node_cls.RETURN_TYPES), ("VIDEO", "STRING"))

    # -- request building / validation -----------------------------------------
    def test_build_request_omits_defaults(self):
        body = self.client.build_request("m", " hi ", duration=0, resolution="720p",
                                         aspect_ratio="auto", generate_audio=False, seed=0)
        self.assertEqual(body, {"model": "m", "prompt": "hi", "resolution": "720p", "generate_audio": False})

    def test_build_request_requires_prompt(self):
        with self.assertRaises(self.client.OpenRouterError):
            self.client.build_request("m", "   ")

    def test_validation_rejects_unsupported_settings(self):
        meta = {m["id"]: m for m in MODELS["data"]}
        cases = [
            dict(model="bytedance/seedance-2.5-flash", resolution="1080p"),
            dict(model="bytedance/seedance-2.5-flash", duration=30),
            dict(model="bytedance/seedance-2.5-flash", aspect_ratio="21:9"),
            dict(model="google/veo-3.1", last_frame_url="data:image/png;base64,AA"),
            dict(model="silent/model", generate_audio=True),
        ]
        for c in cases:
            model = c.pop("model")
            body = self.client.build_request(model, "p", **c)
            with self.assertRaises(self.client.OpenRouterError, msg=c):
                self.client.validate_request(body, meta[model])
        self.client.validate_request(self.client.build_request("unknown/x", "p", resolution="8K"), None)

    def test_image_to_data_url(self):
        import torch
        from PIL import Image
        img = torch.zeros((2, 8, 12, 4))
        img[..., 0] = 1.0
        url = self.nodes_mod.image_to_data_url(img)
        self.assertTrue(url.startswith("data:image/png;base64,"))
        decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        self.assertEqual(decoded.size, (12, 8))
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.getpixel((0, 0)), (255, 0, 0))

    # -- execute -------------------------------------------------------------
    def test_execute_end_to_end(self):
        import torch
        Fake.jobs["gen-vid-fox"] = ["pending", "in_progress", "completed"]
        Fake.content["gen-vid-fox"] = ("video/mp4", FAKE_MP4)
        out = self.run_node(prompt="fox running", seed=42, first_frame=torch.rand((1, 16, 16, 3)))
        video, job_id = out.result
        self.assertEqual(job_id, "gen-vid-fox")
        path = os.path.join(self.tmp.name, "openrouter", "gen-vid-fox.mp4")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), FAKE_MP4)
        self.assertEqual(type(video).__name__, "VideoFromFile")
        body = self.submitted()[0]
        self.assertEqual(body["seed"], 42)
        self.assertEqual(body["duration"], 5)
        self.assertEqual(body["frame_images"][0]["frame_type"], "first_frame")
        self.assertTrue(body["frame_images"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
        auth = [r[2].get("Authorization") for r in Fake.requests]
        self.assertTrue(all(a == "Bearer sk-or-v1-test" for a in auth if a), auth)
        models_req = [r for r in Fake.requests if r[1] == "/videos/models"]
        self.assertFalse(models_req)  # model list is fetched at load, not per run

    def test_reference_images_sent_without_first_frame(self):
        import torch
        Fake.jobs["gen-vid-ref"] = ["completed"]
        Fake.content["gen-vid-ref"] = ("video/mp4", FAKE_MP4)
        self.run_node(prompt="ref walk", model="bytedance/seedance-2.5-flash", resolution="720p", duration=4,
                      aspect_ratio="16:9", reference_images={"image_1": torch.rand((6, 8, 8, 3))})
        body = self.submitted()[0]
        self.assertNotIn("frame_images", body)
        self.assertEqual(len(body["input_references"]), 6)  # a batch counts as several, no 4-image cap
        self.assertTrue(all(r["type"] == "image_url" and r["image_url"]["url"].startswith("data:image/jpeg;base64,")
                            for r in body["input_references"]))  # references go as compact JPEG

    def test_veo_reference_rules_checked_before_submit(self):
        import torch
        four = {"image_1": torch.rand((4, 8, 8, 3))}
        with self.assertRaisesRegex(self.client.OpenRouterError, "at most 3 reference images; got 4"):
            self.run_node(prompt="veo many", model="google/veo-3.1", resolution="720p", duration=8,
                          reference_images=four)
        with self.assertRaisesRegex(self.client.OpenRouterError, "set duration to 8"):
            self.run_node(prompt="veo short", model="google/veo-3.1", resolution="720p", duration=4,
                          reference_images={"image_1": torch.rand((2, 8, 8, 3))})
        self.assertEqual(self.submitted(), [])
        # within the rules it goes through
        Fake.jobs["gen-vid-veo"] = ["completed"]
        Fake.content["gen-vid-veo"] = ("video/mp4", FAKE_MP4)
        self.run_node(prompt="veo ok", model="google/veo-3.1", resolution="720p", duration=8,
                      reference_images={"image_1": torch.rand((3, 8, 8, 3))})
        self.assertEqual(len(self.submitted()[0]["input_references"]), 3)

    def test_submit_timeout_is_readable(self):
        body = self.client.build_request("m/v", "sloooow submit")
        with self.assertRaisesRegex(self.client.OpenRouterError, r"timed out.*openrouter.ai/activity"):
            asyncio.run(self.client.submit(body, timeout=0.3))

    def test_unreachable_openrouter_is_readable(self):
        old = os.environ["OPENROUTER_BASE_URL"]
        os.environ["OPENROUTER_BASE_URL"] = "http://127.0.0.1:1"
        try:
            with self.assertRaisesRegex(self.client.OpenRouterError, "couldn't reach OpenRouter"):
                asyncio.run(self.client.submit(self.client.build_request("m/v", "hello")))
            with self.assertRaisesRegex(self.client.OpenRouterError, "Generating the voice failed"):
                asyncio.run(self.client.synthesize({"model": "x", "input": "hi", "response_format": "mp3"}))
        finally:
            os.environ["OPENROUTER_BASE_URL"] = old

    def test_multiple_reference_slots_in_order(self):
        import torch
        from PIL import Image
        Fake.jobs["gen-vid-slots"] = ["completed"]
        Fake.content["gen-vid-slots"] = ("video/mp4", FAKE_MP4)
        red, green = torch.zeros((1, 10, 20, 3)), torch.zeros((2, 30, 15, 3))
        red[..., 0] = 1.0
        green[..., 1] = 1.0
        blue = torch.zeros((1, 5, 5, 3)); blue[..., 2] = 1.0
        # slots arrive unordered and with a gap (image_2 disconnected); sizes all differ
        self.run_node(prompt="slots go", model="bytedance/seedance-2.5-flash", resolution="720p", duration=4,
                      reference_images={"image_10": None, "image_3": blue, "image_1": red, "image_2": None,
                                        "image_4": green})
        refs = self.submitted()[0]["input_references"]
        colors, sizes = [], []
        for r in refs:
            img = Image.open(io.BytesIO(base64.b64decode(r["image_url"]["url"].split(",", 1)[1])))
            colors.append(img.getpixel((0, 0))); sizes.append(img.size)
        expected = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (0, 255, 0)]
        for got, want in zip(colors, expected):  # JPEG: allow small rounding
            self.assertTrue(all(abs(g - w) <= 8 for g, w in zip(got, want)), (got, want))
        self.assertEqual(sizes, [(20, 10), (5, 5), (15, 30), (15, 30)])

    def test_reference_images_input_is_growing_slots(self):
        types = self.node_cls.INPUT_TYPES()
        spec = types["required"]["reference_images"]  # container is listed as required; min=0 keeps slots optional
        self.assertEqual(spec[0], "COMFY_AUTOGROW_V3")
        names = spec[1]["template"]["names"]
        self.assertEqual(names[0], "image_1")
        self.assertEqual(len(names), 9)
        self.assertEqual(spec[1]["template"]["min"], 0)
        self.assertNotIn("reference_image", types["optional"])
        self.assertNotIn("reference_image", types["required"])

    def test_failed_job_raises_with_reason(self):
        Fake.jobs["gen-vid-bad"] = ["pending", "failed"]
        with self.assertRaisesRegex(self.client.OpenRouterError, "content moderation"):
            self.run_node(prompt="bad thing")

    def test_validation_error_spends_nothing(self):
        with self.assertRaises(self.client.OpenRouterError):
            self.run_node(resolution="4K")
        self.assertEqual(self.submitted(), [])

    def test_missing_key_spends_nothing(self):
        os.environ.pop("OPENROUTER_API_KEY")
        with self.assertRaisesRegex(self.client.OpenRouterError, "Settings > OpenRouter"):
            self.run_node()
        self.assertEqual(self.submitted(), [])

    def test_web_extension_registered(self):
        import nodes as comfy_nodes
        web_dirs = [d for d in comfy_nodes.EXTENSION_WEB_DIRS.values() if d.startswith(PKG_DIR)]
        self.assertTrue(web_dirs, comfy_nodes.EXTENSION_WEB_DIRS)
        with open(os.path.join(web_dirs[0], "openrouter_byok.js")) as f:
            js = f.read()
        self.assertIn('"OpenRouterBYOK.Key"', js)
        self.assertIn('type: "password"', js)
        self.assertIn('"/openrouter_byok/key"', js)

    def test_cancel_in_comfyui_stops_waiting(self):
        import comfy.model_management as mm
        Fake.jobs["gen-vid-slow"] = ["in_progress"]
        mm.interrupt_processing = True
        try:
            with self.assertRaises(mm.InterruptProcessingException):
                self.run_node(prompt="slow one")
        finally:
            mm.interrupt_processing = False

    def test_timeout_reports_job_id(self):
        Fake.jobs["gen-vid-stuck"] = ["in_progress"]

        async def go():
            await self.client.wait_for_job("gen-vid-stuck", max_wait=0.05, poll_interval=0.01)
        with self.assertRaisesRegex(self.client.OpenRouterError, "gen-vid-stuck"):
            asyncio.run(go())

    def test_non_video_download_leaves_no_file(self):
        Fake.jobs["gen-vid-json"] = ["completed"]
        Fake.content["gen-vid-json"] = ("application/json", b'{"error":{"message":"gone"}}')
        with self.assertRaisesRegex(self.client.OpenRouterError, "Expected a video"):
            self.run_node(prompt="json please")
        leftovers = os.listdir(os.path.join(self.tmp.name, "openrouter"))
        self.assertFalse([f for f in leftovers if "gen-vid-json" in f], leftovers)


    # -- image node ------------------------------------------------------------
    def run_image(self, **kw):
        args = dict(model="bytedance-seed/seedream-5-5", prompt="family under an oreo tree",
                    aspect_ratio="auto", resolution="auto", images=1, seed=0)
        args.update(kw)
        return asyncio.run(self.image_cls.execute(**args))

    def image_posts(self):
        return [r[3] for r in Fake.requests if r[0] == "POST" and r[1] == "/images"]

    def test_image_node_loads_with_live_model_list(self):
        self.assertIsNotNone(self.image_cls)
        inputs = self.image_cls.INPUT_TYPES()
        options = inputs["required"]["model"][1].get("options") or inputs["required"]["model"][0]
        self.assertEqual(options[0], "bytedance-seed/seedream-5-5")
        self.assertIn("openai/gpt-image-1-mini", options)
        self.assertEqual(tuple(self.image_cls.RETURN_TYPES), ("IMAGE", "STRING"))

    def test_image_generate_saves_original_bytes(self):
        out = self.run_image(aspect_ratio="5:4", resolution="2K")
        image, files = out.result
        self.assertEqual(tuple(image.shape), (1, 6, 10, 3))
        self.assertAlmostEqual(float(image[0, 0, 0, 0]), 1.0)
        paths = files.splitlines()
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].startswith(os.path.join(self.tmp.name, "openrouter", "images")))
        with open(paths[0], "rb") as f:
            self.assertEqual(f.read(), Fake.png_out[0])  # untouched
        body = self.image_posts()[0]
        self.assertEqual((body["aspect_ratio"], body["resolution"]), ("5:4", "2K"))
        self.assertNotIn("n", body)
        self.assertNotIn("seed", body)

    def test_image_batch_and_seed_only_when_supported(self):
        out = self.run_image(model="bytedance-seed/seedream-4.5", images=2, seed=9, aspect_ratio="4:3")
        image, files = out.result
        self.assertEqual(image.shape[0], 2)
        self.assertEqual(len(files.splitlines()), 2)
        body = self.image_posts()[0]
        self.assertEqual((body["n"], body["seed"]), (2, 9))
        Fake.requests.clear()
        self.run_image(model="openai/gpt-image-1-mini", seed=9, prompt="no seed here")
        self.assertNotIn("seed", self.image_posts()[0])

    def test_image_reference_images_sent(self):
        import torch
        self.run_image(reference_image=torch.rand((2, 8, 8, 3)), prompt="edit this")
        refs = self.image_posts()[0]["input_references"]
        self.assertEqual(len(refs), 2)
        # several references -> compact JPEG; a single image to edit stays lossless PNG
        self.assertTrue(refs[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        Fake.requests.clear()
        self.run_image(reference_image=torch.rand((1, 8, 8, 3)), prompt="edit this")
        ref = self.image_posts()[0]["input_references"][0]
        self.assertTrue(ref["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_image_url_response_is_downloaded(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (0, 255, 0)).save(buf, format="JPEG")
        Fake.url_image = buf.getvalue()
        image, files = self.run_image(prompt="url please").result
        self.assertTrue(files.endswith(".jpg"))
        with open(files, "rb") as f:
            self.assertEqual(f.read(), Fake.url_image)
        self.assertEqual(tuple(image.shape), (1, 4, 4, 3))

    def test_image_validation_spends_nothing(self):
        import torch
        bad = [dict(aspect_ratio="21:9"), dict(resolution="4K"), dict(images=3),
               dict(model="openai/gpt-image-1-mini", resolution="2K"),
               dict(reference_image=torch.rand((3, 4, 4, 3)))]
        for kw in bad:
            with self.assertRaises(self.client.OpenRouterError, msg=kw):
                self.run_image(**kw)
        self.assertEqual(self.image_posts(), [])

    def test_image_provider_error_is_readable(self):
        with self.assertRaisesRegex(self.client.OpenRouterError, "prompt rejected by provider"):
            self.run_image(prompt="fail this")

    def test_mixed_sizes_are_resized_to_first(self):
        batch = self.nodes_mod.bytes_to_tensor_batch([_png((1, 2, 3), (10, 6)), _png((4, 5, 6), (20, 30))])
        self.assertEqual(tuple(batch.shape), (2, 6, 10, 3))

    # -- exact files into the video node ----------------------------------------
    def test_video_first_frame_file_sent_byte_for_byte(self):
        Fake.jobs["gen-vid-file"] = ["completed"]
        Fake.content["gen-vid-file"] = ("video/mp4", FAKE_MP4)
        _, files = self.run_image().result
        with open(files, "rb") as f:
            original = f.read()
        self.run_node(prompt="file frame", aspect_ratio="auto", first_frame_file=files)
        frame = self.submitted()[0]["frame_images"][0]
        self.assertEqual(frame["frame_type"], "first_frame")
        self.assertEqual(frame["image_url"]["url"], "data:image/png;base64," + base64.b64encode(original).decode())

    def test_video_reference_files_and_limits(self):
        import torch
        Fake.jobs["gen-vid-refs"] = ["completed"]
        Fake.content["gen-vid-refs"] = ("video/mp4", FAKE_MP4)
        _, f1 = self.run_image(prompt="a").result
        _, f2 = self.run_image(prompt="b").result
        self.run_node(prompt="refs files", model="google/veo-3.1", resolution="720p", duration=8,
                      reference_files=f"{f1}\n\n{f2}\n", reference_images={"image_1": torch.rand((1, 4, 4, 3))})
        refs = self.submitted()[0]["input_references"]
        self.assertEqual(len(refs), 3)
        with open(f1, "rb") as f:  # images first, then exact files
            self.assertEqual(refs[1]["image_url"]["url"], "data:image/png;base64," + base64.b64encode(f.read()).decode())
        Fake.requests.clear()
        with self.assertRaisesRegex(self.client.OpenRouterError, "Too many reference images"):
            self.run_node(prompt="too many", reference_files=f"{f1}\n{f2}",
                          reference_images={"image_1": torch.rand((15, 4, 4, 3))})
        self.assertEqual(self.submitted(), [])

    def test_video_rejects_image_and_file_for_same_frame(self):
        import torch
        _, files = self.run_image().result
        with self.assertRaisesRegex(self.client.OpenRouterError, "not both"):
            self.run_node(prompt="both", first_frame=torch.rand((1, 4, 4, 3)), first_frame_file=files)
        with self.assertRaisesRegex(self.client.OpenRouterError, "not found"):
            self.run_node(prompt="missing", first_frame_file="/nope/x.png")
        self.assertEqual(self.submitted(), [])


    # -- key storage + settings API ---------------------------------------------
    def test_mask_key(self):
        self.assertEqual(self.client.mask_key(GOOD_KEY), "sk-or-v1-a2b…17f")
        self.assertEqual(self.client.mask_key("short"), "…")

    def test_save_read_remove_key_file(self):
        self.client.save_key("  " + GOOD_KEY + "\n")
        self.assertEqual(self.client.read_saved_key(), GOOD_KEY)
        self.assertEqual(os.stat(self.client.KEY_FILE).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(self.client.KEY_FILE)).st_mode & 0o777, 0o700)
        self.assertEqual([f for f in os.listdir(os.path.dirname(self.client.KEY_FILE)) if "tmp" in f], [])
        for bad in ("", "hello", "sk-or-v1-has space inside", "sk-ant-abcdefghijklmnop"):
            with self.assertRaises(self.client.OpenRouterError):
                self.client.save_key(bad)
        self.assertEqual(self.client.read_saved_key(), GOOD_KEY)  # unchanged by bad attempts
        self.assertTrue(self.client.remove_key())
        self.assertFalse(self.client.remove_key())
        self.assertEqual(self.client.read_saved_key(), "")

    def test_key_info_sources(self):
        os.environ.pop("OPENROUTER_API_KEY")
        self.assertEqual(self.client.key_info()["source"], "none")
        self.client.save_key(GOOD_KEY)
        info = self.client.key_info()
        self.assertEqual((info["source"], info["masked"], info["env_overrides_saved"]),
                         ("saved", "sk-or-v1-a2b…17f", False))
        self.assertEqual(self.client.api_key(), GOOD_KEY)
        os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-" + "e" * 40
        info = self.client.key_info()
        self.assertEqual((info["source"], info["env_overrides_saved"]), ("env", True))
        self.assertNotIn(GOOD_KEY, json.dumps(info))

    def _api(self, method, body=None, query=""):
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        routes = sys.modules[self.client.__name__.rsplit(".", 1)[0] + ".routes"]

        async def go():
            app = web.Application()
            routes.add_routes(app.router)
            async with TestClient(TestServer(app)) as c:
                resp = await c.request(method, "/openrouter_byok/key" + query, json=body)
                return resp.status, await resp.text()
        status, text = asyncio.run(go())
        return status, json.loads(text), text

    def test_settings_api_save_get_remove(self):
        os.environ.pop("OPENROUTER_API_KEY")
        status, data, _ = self._api("GET", query="?check=1")
        self.assertEqual((status, data["configured"], data["saved"]), (200, False, False))

        status, data, raw = self._api("POST", {"key": GOOD_KEY})
        self.assertEqual((status, data["saved"], data["saved_masked"]), (200, True, "sk-or-v1-a2b…17f"))
        self.assertTrue(data["check"]["valid"])
        self.assertNotIn(GOOD_KEY, raw)
        self.assertEqual(self.client.read_saved_key(), GOOD_KEY)

        status, data, raw = self._api("GET", query="?check=1")
        self.assertEqual((data["source"], data["check"]["usage_usd"]), ("saved", 0.67))
        self.assertNotIn(GOOD_KEY, raw)

        status, data, _ = self._api("DELETE")
        self.assertEqual((status, data["removed"], data["configured"]), (200, True, False))
        self.assertFalse(os.path.exists(self.client.KEY_FILE))

    def test_settings_api_rejects_bad_keys_without_saving(self):
        os.environ.pop("OPENROUTER_API_KEY")
        self.client.save_key(GOOD_KEY)
        status, data, _ = self._api("POST", {"key": "not-a-key"})
        self.assertEqual((status, data["saved"]), (400, False))
        status, data, raw = self._api("POST", {"key": BAD_KEY})
        self.assertEqual((status, data["saved"]), (400, False))
        self.assertIn("User not found", data["error"])
        self.assertNotIn(BAD_KEY, raw)
        status, _, _ = self._api("POST", None)
        self.assertEqual(status, 400)
        self.assertEqual(self.client.read_saved_key(), GOOD_KEY)  # previous key kept


    # -- voice node ------------------------------------------------------------
    def run_voice(self, text="Hello from ComfyUI.", model="heygen/heygen-voice-1-turbo", **opts):
        extra = {k: opts.pop(k) for k in ("reference_audio", "reference_transcript") if k in opts}
        return asyncio.run(self.voice_cls.execute(text=text, model={"model": model, **opts}, seed=0, **extra))

    def speech_posts(self):
        return [r[3] for r in Fake.requests if r[0] == "POST" and r[1] == "/audio/speech"]

    def voice_options(self):
        spec = self.voice_cls.INPUT_TYPES()["required"]["model"]
        return {o["key"]: o["inputs"] for o in spec[1]["options"]}

    def test_voice_node_per_model_options(self):
        self.assertIsNotNone(self.voice_cls)
        opts = self.voice_options()
        self.assertEqual(list(opts)[0], "heygen/heygen-voice-1-turbo")  # default first
        heygen = opts["heygen/heygen-voice-1-turbo"]["required"]
        self.assertIn("nadine", json.dumps(heygen["voice"]))
        self.assertNotIn("speed", heygen)
        self.assertNotIn("instructions", heygen)
        kokoro = opts["hexgrad/kokoro-82m"]["required"]
        self.assertEqual((kokoro["speed"][1]["min"], kokoro["speed"][1]["max"]), (0.25, 4.0))
        self.assertIn("instructions", opts["google/gemini-2.5-flash-tts"]["required"])
        self.assertEqual(opts["fish-audio/s1"]["required"]["voice"][0], "STRING")
        self.assertEqual(tuple(self.voice_cls.RETURN_TYPES), ("AUDIO", "STRING"))

    def test_voice_heygen_pcm_decoded_and_saved_as_wav(self):
        import wave
        audio, path = self.run_voice(voice="nadine").result
        self.assertEqual(audio["sample_rate"], 44100)
        self.assertEqual(tuple(audio["waveform"].shape), (1, 1, int(0.25 * 44100)))
        self.assertLess(float(audio["waveform"].abs().max()), 1.0)
        self.assertTrue(path.endswith(".wav") and "nadine" in path)
        with wave.open(path) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getnframes()), (44100, 1, int(0.25 * 44100)))
        body = self.speech_posts()[0]
        self.assertEqual((body["response_format"], body["voice"], body["input"]), ("pcm", "nadine", "Hello from ComfyUI."))
        self.assertNotIn("speed", body)

    def test_voice_prefers_wav_and_sends_instructions(self):
        audio, path = self.run_voice(model="google/gemini-2.5-flash-tts", voice="Kore",
                                     instructions="warm and playful").result
        body = self.speech_posts()[0]
        self.assertEqual((body["response_format"], body["instructions"]), ("wav", "warm and playful"))
        self.assertEqual(audio["sample_rate"], 24000)
        self.assertEqual(audio["waveform"].shape[-1], 12000)
        with open(path, "rb") as f:
            self.assertEqual(f.read()[:4], b"RIFF")

    def test_voice_speed_and_free_text_voice(self):
        self.run_voice(model="fish-audio/s1", voice="  my-custom-voice  ", speed=1.25)
        body = self.speech_posts()[0]
        self.assertEqual((body["voice"], body["speed"]), ("my-custom-voice", 1.25))
        Fake.requests.clear()
        self.run_voice(model="fish-audio/s1", voice="", speed=1.0)
        body = self.speech_posts()[0]
        self.assertNotIn("voice", body)
        self.assertNotIn("speed", body)

    def test_voice_mp3_decoding(self):
        import av
        buf = io.BytesIO()
        try:
            with av.open(buf, "w", format="mp3") as out:
                s = out.add_stream("libmp3lame", rate=24000, layout="mono")
                import numpy as np
                samples = (np.sin(np.arange(24000) / 24000 * 2 * np.pi * 300) * 0.3).astype(np.float32)[None]
                frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono"); frame.sample_rate = 24000
                for p in s.encode(frame): out.mux(p)
                for p in s.encode(None): out.mux(p)
        except Exception as e:
            self.skipTest(f"no mp3 encoder: {e}")
        Fake.mp3 = buf.getvalue()
        audio, path = self.run_voice(model="hexgrad/kokoro-82m", voice="af_heart", speed=1.0).result
        self.assertEqual(self.speech_posts()[0]["response_format"], "pcm")  # pcm preferred over lossy mp3
        self.assertTrue(path.endswith(".wav"))
        mod = self.nodes_mod
        decoded, raw, ext = mod.decode_audio(Fake.mp3, "audio/mpeg")
        self.assertEqual((decoded["sample_rate"], ext, raw), (24000, ".mp3", Fake.mp3))
        self.assertGreater(decoded["waveform"].shape[-1], 20000)

    def test_voice_clone_reference(self):
        import torch
        ref = {"waveform": torch.zeros((1, 1, 4410)), "sample_rate": 44100}
        self.run_voice(voice="nadine", reference_audio=ref, reference_transcript="I used to rule the world.")
        body = self.speech_posts()[0]
        self.assertNotIn("voice", body)  # HeyGen ignores presets when cloning
        refs = body["input_references"]
        self.assertEqual(refs[0]["type"], "input_audio")
        self.assertTrue(refs[0]["input_audio"]["data"].startswith("data:audio/wav;base64,UklGR"))
        self.assertEqual(refs[1], {"type": "text", "text": "I used to rule the world."})

    def test_voice_validation_spends_nothing(self):
        import torch
        ref = {"waveform": torch.zeros((1, 1, 100)), "sample_rate": 16000}
        bad = [dict(text="   "),
               dict(model="hexgrad/kokoro-82m", voice="af_heart", speed=9.0),
               dict(model="heygen/heygen-voice-1-turbo", voice="nadine", speed=1.5),
               dict(model="hexgrad/kokoro-82m", voice="af_heart", instructions="whisper"),
               dict(model="hexgrad/kokoro-82m", voice="nobody"),
               dict(model="hexgrad/kokoro-82m", voice="af_heart", reference_audio=ref)]
        for kw in bad:
            with self.assertRaises(self.client.OpenRouterError, msg=kw):
                self.run_voice(**kw)
        self.assertEqual(self.speech_posts(), [])

    def test_voice_provider_error_is_readable(self):
        with self.assertRaisesRegex(self.client.OpenRouterError, "text too long"):
            self.run_voice(text="fail please", voice="nadine")

    def test_parse_pcm_format(self):
        p = self.client.parse_pcm_format
        self.assertEqual(p("audio/pcm;rate=44100;channels=1"), (44100, 1))
        self.assertEqual(p("audio/pcm; rate=16000; channels=2"), (16000, 2))
        self.assertEqual(p("audio/pcm"), (24000, 1))


    # -- prices in dropdowns -----------------------------------------------------
    def test_video_price_labels(self):
        c = self.client
        seedance = {"pricing_skus": {"video_tokens": "0.000007", "video_tokens_with_video_input": "0.0000043"},
                    "supported_sizes": ["854x480", "1280x720"]}
        self.assertEqual(c.video_price_label(seedance), "≈ from $0.067/s")  # OpenRouter lists $0.06726/s
        self.assertEqual(c.video_price_label({"pricing_skus": {"duration_seconds_480p": "0.05",
                                                               "duration_seconds_720p": "0.1"}}), "from $0.05/s")
        self.assertEqual(c.video_price_label({"pricing_skus": {"cents_per_image_input": "1",
                                                               "cents_per_video_output_second_480p": "2"}}),
                         "from $0.02/s")
        self.assertEqual(c.video_price_label({"pricing_skus": {"reference_input_images": "0.04",
                                                               "duration_seconds_480p": "0.02"}}), "from $0.02/s")
        self.assertEqual(c.video_price_label({"pricing_skus": {}}), "")

    def test_image_and_voice_price_labels(self):
        c = self.client
        self.assertEqual(c.image_price_label([{"billable": "output_image", "unit": "image", "cost_usd": 0.04},
                                              {"billable": "input_image", "unit": "image", "cost_usd": 0}]),
                         "$0.04/image")
        self.assertEqual(c.image_price_label([{"billable": "output_image", "unit": "token", "cost_usd": 3e-05}]),
                         "$30/M image tokens")
        self.assertEqual(c.image_price_label([{"billable": "output_image", "unit": "megapixel", "cost_usd": 0.03}]),
                         "from $0.03/megapixel")
        self.assertEqual(c._usd(0.2), "$0.20")
        self.assertEqual(c._usd(0.067), "$0.067")
        self.assertEqual(c._usd(1.5), "$1.5")
        self.assertEqual(c.speech_price_label({"prompt": "0.000004", "completion": "0"}), "$4/M input tokens")
        self.assertEqual(c.speech_price_label({"prompt": "0.0000005", "completion": "0.00001"}),
                         "$0.5 in + $10 out /M tokens")
        self.assertEqual(c.speech_price_label({}), "")

    def test_prices_endpoint(self):
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        routes = sys.modules[self.client.__name__.rsplit(".", 1)[0] + ".routes"]
        routes._prices["data"] = None

        async def go():
            app = web.Application()
            routes.add_routes(app.router)
            async with TestClient(TestServer(app)) as c:
                r = await c.get("/openrouter_byok/prices")
                return r.status, await r.json()
        status, data = asyncio.run(go())
        self.assertEqual(status, 200)
        self.assertEqual(data["image"]["bytedance-seed/seedream-5-5"], "from $0.02/image")
        self.assertEqual(data["image"]["openai/gpt-image-1-mini"], "$8/M image tokens")
        self.assertNotIn("bytedance-seed/seedream-4.5", data["image"])  # 404 endpoint -> no label
        self.assertEqual(data["voice"]["heygen/heygen-voice-1-turbo"], "$4/M input tokens")
        self.assertEqual(set(data), {"video", "image", "voice"})
        Fake.requests.clear()
        asyncio.run(go())  # cached: no new upstream calls
        self.assertFalse([r for r in Fake.requests if "/endpoints" in r[1] or r[1].startswith("/models")])

    def test_dropdown_labels_keep_model_id_as_value(self):
        import nodes as comfy_nodes
        web_dir = [d for d in comfy_nodes.EXTENSION_WEB_DIRS.values() if d.startswith(PKG_DIR)][0]
        with open(os.path.join(web_dir, "openrouter_byok.js")) as f:
            js = f.read()
        self.assertIn("getOptionLabel", js)
        self.assertIn('"/openrouter_byok/prices"', js)
        for node_id in ("OpenRouterVideoBYOK", "OpenRouterImageBYOK", "OpenRouterVoiceBYOK"):
            self.assertIn(node_id, js)


if __name__ == "__main__":
    unittest.main()
