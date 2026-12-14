# OpenRouter (my key) for ComfyUI

Three ComfyUI nodes that generate images, videos and voice with any [OpenRouter](https://openrouter.ai) model,
billed to **your own OpenRouter API key** (not Comfy credits).

| Node | What it does | Outputs |
| --- | --- | --- |
| **OpenRouter Image (my key)** | Text-to-image and image editing: Seedream, GPT Image, Nano Banana, ... | `image`, `files` (paths of the untouched originals) |
| **OpenRouter Video (my key)** | Text-to-video, image-to-video (first/last frame), reference-to-video: Seedance, Veo, Wan, Hailuo, ... | `video`, `job_id` |
| **OpenRouter Voice (my key)** | Text-to-speech and voice cloning: HeyGen, ElevenLabs, Gemini TTS, MAI Voice, Kokoro, ... Pick a model to get its own voice list, speed range and delivery-instructions field. | `audio`, `file` |

All nodes are in the **OpenRouter** category. Model lists are loaded live from OpenRouter at startup,
and each model in the dropdown shows its OpenRouter price (e.g. `from $0.05/s`, `$0.04/image`,
`$4/M input tokens`; refreshed every 6 hours). Only the label changes, so saved workflows keep working
when prices change. Seedance prices are estimates (OpenRouter bills it per video token).

## Install

**ComfyUI-Manager:** search for **OpenRouter (my key)** in the Custom Nodes Manager and click Install,
or use **Install via Git URL** with `https://github.com/AkivaMajowka/comfyui-openrouter-byok`.

**comfy-cli:**

```bash
comfy node install comfyui-openrouter-byok
```

**Manually:** clone into `ComfyUI/custom_nodes/` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/AkivaMajowka/comfyui-openrouter-byok.git
```

No extra Python packages are needed.

## API key

Open **Settings → OpenRouter API key**, paste your key from <https://openrouter.ai/keys> and click
**Save**. The key is checked with OpenRouter first and only saved if it works. Afterwards the panel
shows it masked (`sk-or-v1-a2b…17f`) with your usage, and offers **Replace** and **Remove**.

The key is stored in `~/.config/comfyui-mcp/openrouter_key` (readable only by you). It is never put in
workflows or in the metadata of generated files, and the browser never receives the full key back.
If the `OPENROUTER_API_KEY` environment variable is set, it takes priority over the saved key.

## Cost safety

- Every run spends OpenRouter credits. ComfyUI only re-runs a node when an input changes,
  so pressing Run again does not charge again; changing `seed` does.
- Settings the selected model doesn't support (resolution, duration, aspect ratio, frame images,
  number of images, ...) are rejected **before** anything is sent.
- Cancelling in ComfyUI stops waiting, but a video job that was already submitted keeps running
  (and is billed) on OpenRouter.
- Results are always saved to `output/openrouter/` (videos), `output/openrouter/images/` and
  `output/openrouter/audio/` (raw PCM voice output is saved as WAV).

## Tips

- **Start a video on a picture:** connect it to `first_frame`.
- **Keep the people/product/setting but not the opening shot:** connect images to `reference_images`
  instead. Connect one and the next slot appears (up to 9 slots, any sizes; a batch counts as several).
  How many references a model accepts depends on the provider.
- **Send a generated image byte-for-byte** (needed for some provider checks): connect the image
  node's `files` output to the video node's `first_frame_file` / `reference_files`.
- **Voice cloning:** connect a clip to the voice node's `reference_audio` (models such as HeyGen support it),
  optionally with its transcript. Only clone voices you have the right to use.
- **Voice → video:** the voice node's `audio` output works with any ComfyUI audio node (Save Audio,
  video combine nodes, ...).
- ByteDance Seedance rejects inputs that look like real people. Models such as Alibaba Wan accept them.

## Tests

From the ComfyUI folder, using its Python environment:

```bash
python -m unittest discover -s custom_nodes/comfyui-openrouter-byok/tests -v
```

The tests use a fake OpenRouter server, so they need no network and spend no credits.

## License

MIT, see [LICENSE](LICENSE).
