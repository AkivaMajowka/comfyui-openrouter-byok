"""OpenRouter image, video and voice generation for ComfyUI, billed to your own OpenRouter key.

Key: ComfyUI Settings > OpenRouter API key, or $OPENROUTER_API_KEY,
or ~/.config/comfyui-mcp/openrouter_key
"""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from . import routes
from .nodes import OpenRouterImage, OpenRouterVideo, OpenRouterVoice, load_models

routes.register()

# Frontend extension that adds the API key field to the Settings dialog.
WEB_DIRECTORY = "./web"


class OpenRouterVideoExtension(ComfyExtension):
    @override
    async def on_load(self) -> None:
        await load_models()

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [OpenRouterImage, OpenRouterVideo, OpenRouterVoice]


async def comfy_entrypoint() -> OpenRouterVideoExtension:
    return OpenRouterVideoExtension()
