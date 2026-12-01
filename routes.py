"""Local API behind the Settings panel's key manager.

GET    /openrouter_byok/key[?check=1]  status with a masked key (optionally verified)
POST   /openrouter_byok/key {"key"}    verify with OpenRouter, then save
DELETE /openrouter_byok/key            remove the saved key
GET    /openrouter_byok/prices         price labels for the model dropdowns (cached 6h)

The full key is never sent back to the browser.
"""
import asyncio
import logging
import time

from aiohttp import web

from . import client

log = logging.getLogger("openrouter-byok")
PATH = "/openrouter_byok/key"


async def _verify(key=None) -> dict:
    try:
        return await client.check_key(key)
    except client.OpenRouterError as e:
        return {"valid": False, "error": str(e)}
    except Exception as e:  # network trouble etc.
        return {"valid": False, "unreachable": True, "error": f"Couldn't reach OpenRouter: {e}"}


async def get_key(request: web.Request) -> web.Response:
    info = client.key_info()
    if request.query.get("check") and info["configured"]:
        info["check"] = await _verify()
    return web.json_response(info)


async def save_key(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    raw = body.get("key") if isinstance(body, dict) else None
    try:
        key = client.validate_key_format(raw if isinstance(raw, str) else "")
    except client.OpenRouterError as e:
        return web.json_response({"saved": False, "error": str(e)}, status=400)
    check = await _verify(key)
    if not check.get("valid"):
        status = 502 if check.get("unreachable") else 400
        return web.json_response({"saved": False, "error": check.get("error") or "OpenRouter rejected the key."},
                                 status=status)
    client.save_key(key)
    log.info("[openrouter-byok] API key saved (%s)", client.mask_key(key))
    return web.json_response({"saved": True, **client.key_info(), "check": check})


async def delete_key(request: web.Request) -> web.Response:
    removed = client.remove_key()
    if removed:
        log.info("[openrouter-byok] saved API key removed")
    return web.json_response({"removed": removed, **client.key_info()})


PRICES_PATH = "/openrouter_byok/prices"
PRICES_TTL = 6 * 3600
_prices = {"at": 0.0, "data": None}
_prices_lock = asyncio.Lock()


async def build_prices() -> dict:
    from . import nodes  # model metadata loaded at startup
    video = {mid: client.video_price_label(meta) for mid, meta in nodes.MODELS.items()}
    image_ids = list(nodes.IMAGE_MODELS) or list(client.FALLBACK_IMAGE_MODELS)
    image, voice = await asyncio.gather(client.fetch_image_prices(image_ids), client.fetch_speech_prices(),
                                        return_exceptions=True)
    return {"video": {k: v for k, v in video.items() if v},
            "image": image if isinstance(image, dict) else {},
            "voice": voice if isinstance(voice, dict) else {}}


async def get_prices(request: web.Request) -> web.Response:
    async with _prices_lock:
        if _prices["data"] is None or time.time() - _prices["at"] > PRICES_TTL:
            try:
                _prices["data"], _prices["at"] = await build_prices(), time.time()
            except Exception as e:
                log.warning("[openrouter-byok] couldn't load prices: %s", e)
                return web.json_response({"video": {}, "image": {}, "voice": {}})
    return web.json_response(_prices["data"])


HANDLERS = [("GET", PATH, get_key), ("POST", PATH, save_key), ("DELETE", PATH, delete_key),
            ("GET", PRICES_PATH, get_prices)]


def add_routes(router) -> None:
    """Works with aiohttp's app.router and with PromptServer's RouteTableDef."""
    for method, path, handler in HANDLERS:
        if hasattr(router, "add_route"):
            router.add_route(method, path, handler)
        else:
            router.route(method, path)(handler)


def register() -> bool:
    try:
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception as e:  # loaded outside a running ComfyUI (tests)
        log.debug("routes not registered: %s", e)
        return False
    add_routes(routes)
    return True
