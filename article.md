# Moving Beyond One-Shot Prompts: Building Iterative, Layer-Aware Image Workflows with Nano Banana 3 on Gemini Enterprise Agent Platform

*A hands-on guide to `gemini-nano-banana-3` using the `google-genai` Python SDK, Application Default Credentials, native RGBA transparency, layer decomposition, and live editable SVGs.*

![Nano Banana 3 Layered Image Editing cover graphic](assets/00_cover_hero.png)

---

## The Problem with "One-Shot" Image Generation

If you have ever wired an image generation model into a product UI, design pipeline, or marketing automation tool, you know the core limitation of one-shot prompting: **every edit risks regenerating the entire canvas**.

Change the color of a product bottle, nudge a headline font, or swap a mascot's accessory, and a traditional flat-pixel model often shifts the camera angle, alters the desk texture, or warps adjacent typography. Worse, flat raster outputs lock downstream tooling out of basic layer operations. You cannot hide a foreground object to reveal the backdrop, export an alpha-transparent sticker without matting halos, or update a label's copy in the browser without re-invoking the model.

**Nano Banana 3** (`gemini-nano-banana-3`) addresses this shift directly. Instead of treating image synthesis as a single roll of the dice, it treats generation and editing as an iterative, component-aware workflow exposed through the `google-genai` SDK and **Gemini Enterprise Agent Platform** (formerly Vertex AI).

---

## What's New in Nano Banana 3 (`gemini-nano-banana-3`)

Generally available via the **Gemini for business API** on **Gemini Enterprise Agent Platform** and the **Gemini API** (at the same base pricing tier as Nano Banana 2.1 across `1K`, `2K`, and `4K`), as well as **Google AI Studio** and **Google Antigravity**, `gemini-nano-banana-3` introduces six major capabilities for builders:

1. **Object Isolation & Spatial Precision:** Understands individual subjects and generates segmentation boundaries so a single object can be isolated and edited while the surrounding scene remains intact. This enables tap-to-select, annotate-to-edit, and drag-and-drop UIs.
2. **Layer Decomposition:** Splits a composite image into separate `background`, `objects`, and `text` layers and intelligently inpaints what was occluded behind each element.
3. **Exact Color, Font & Transparency Control:** Recolors targeted objects using exact `#HEX` codes, restyles typography by naming a font, and outputs native 4-channel `RGBA` PNGs on transparent backgrounds.
4. **Live Editable SVG Outputs (API & Google Flow):** Generates layered vector (`image/svg+xml`) outputs with named `<g>` groups, curved label paths, scene-aware shadows or reflections, and live editable `<text>` elements.
5. **Multi-Turn Consistency & Resolution:** Preserves subject, product, and brand identity across conversational turns, with native `1K` and `2K` generation and upscaling up to `4K` and `8K`.
6. **Content Provenance:** Every generated or edited asset embeds imperceptible **SynthID** watermarking and **C2PA Content Credentials**.

---

## Gemini Enterprise Agent Platform Setup (No Static API Keys)

All five scripts and generated assets live in the companion repository: [github.com/devenes/nano-banana-3-medium](https://github.com/devenes/nano-banana-3-medium).

In enterprise Google Cloud environments, authenticate with **Application Default Credentials (ADC)** instead of an AI Studio API key. Clone the repo, set up a virtual environment, and verify your project credentials:

```bash
git clone https://github.com/devenes/nano-banana-3-medium.git
cd nano-banana-3-medium

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project="YOUR_GCP_PROJECT"

export GOOGLE_CLOUD_PROJECT="YOUR_GCP_PROJECT"
export GOOGLE_CLOUD_LOCATION="global"
```

Run any example directly from the repository root:

```bash
python examples/01_base_and_multiturn_edit.py
```

Executing the script from `examples/` puts the `examples/` directory on `sys.path[0]`, so `from client import ...` resolves cleanly without extra packaging or `PYTHONPATH` configuration.

### Gemini for business API Gotchas & SDK Notes

During live testing against the Gemini for business API with `google-genai==3.8.0`, these behaviors stood out:

* **Client initialization (`enterprise=True`):** `enterprise=True` is the current spelling in `google-genai >= 2.20.0`, while `vertexai=True` remains backward-compatible.
* **Explicit PNG output:** Set `output_mime_type="image/png"` inside `types.ImageConfig` whenever saving `.png` files. Without it, the endpoint defaults to returning `image/jpeg` bytes on opaque scenes.
* **Burst rate limits (`429 RESOURCE_EXHAUSTED`):** Firing back-to-back image calls in a single script can hit pay-as-you-go burst limits. Wrapping calls in exponential backoff keeps multi-step pipelines reliable.
* **Endpoint routing:** `GOOGLE_CLOUD_LOCATION` defaults to `global` and can be switched to a regional endpoint (such as `us-central1`) when regional compliance or quota routing requires it.

Here is the shared `examples/client.py` helper used across all five walkthrough scripts:

```python
"""Shared Gemini Enterprise Agent Platform client and asset helpers."""

import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError

load_dotenv()

MODEL_ID = "gemini-nano-banana-3"
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def get_client() -> genai.Client:
    """Initialize a Gemini Enterprise Agent Platform client using ADC."""
    return genai.Client(
        enterprise=True,
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
    )


def with_retry(fn, *args, retries: int = 4, base_delay: float = 10.0, **kwargs):
    """Retry transient 429 RESOURCE_EXHAUSTED errors with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except ClientError as exc:
            if exc.code == 429 and attempt < retries:
                wait = base_delay * (2**attempt)
                print(f"429 rate limit hit; retrying in {wait:.0f}s...")
                time.sleep(wait)
                continue
            raise


def save_images(response, output_paths: list[Path]) -> list[Path]:
    """Save inline image parts from a GenerateContentResponse to disk."""
    saved: list[Path] = []
    idx = 0
    for part in response.parts or []:
        if part.inline_data and idx < len(output_paths):
            output_paths[idx].write_bytes(part.inline_data.data)
            saved.append(output_paths[idx])
            idx += 1
    return saved
```

---

## Hands-On Walkthrough

### 1. Base Generation & Multi-Turn Consistent Editing

Instead of packing every constraint into one fragile prompt, `client.chats.create(...)` lets you generate a clean studio scene in Turn 1 and refine specific details in Turn 2 while keeping camera geometry, wood grain, and morning lighting locked.

```python
"""Example 01: Base generation + multi-turn consistent edit with Nano Banana 3."""

from google.genai import types
from client import ASSETS_DIR, MODEL_ID, get_client, save_images, with_retry

client = get_client()
config = types.GenerateContentConfig(
    response_modalities=["IMAGE"],
    image_config=types.ImageConfig(
        aspect_ratio="4:3",
        image_size="1K",
        output_mime_type="image/png",
    ),
)
chat = client.chats.create(model=MODEL_ID, config=config)

step1_prompt = (
    "Studio product photo of a matte coral insulated coffee tumbler "
    "with a brushed steel lid sitting on a warm oak desk next to a "
    "closed charcoal notebook, soft morning window light from the left."
)
resp1 = with_retry(chat.send_message, step1_prompt)
base_path = ASSETS_DIR / "01_step1_base.png"
save_images(resp1, [base_path])
print(f"Saved {base_path.name}")

step2_prompt = (
    "Keep everything else identical—same angle, oak desk, notebook, and "
    "lighting—but add a small minimalist white geometric mountain decal "
    "engraved on the front of the coral tumbler and place a brass pen "
    "beside the notebook."
)
resp2 = with_retry(chat.send_message, step2_prompt)
refined_path = ASSETS_DIR / "01_step2_refined.png"
save_images(resp2, [refined_path])
print(f"Saved {refined_path.name}")
```

**What this does:** `chat.send_message` carries the full multimodal turn history automatically. In Turn 2, Nano Banana 3 wraps the geometric mountain decal onto the curved cylinder surface and introduces the brass pen with matching directional shadows, without shifting the notebook ribbon, plant, or oak grain.

<!-- Medium editor tip: drag these two images side-by-side into a 2-column grid -->

![Turn 1 base studio scene generated by Nano Banana 3](assets/01_step1_base.png)

![Turn 2 refined scene with mountain decal and brass pen added](assets/01_step2_refined.png)

---

### 2. Object Isolation & Exact `#HEX` Recoloring

Brand teams rarely accept "make it kind of blue." In `examples/02_object_isolation_and_hex.py`, we feed the refined studio image back into `client.models.generate_content` and instruct the model to isolate only the tumbler body and recolor it to `#1A73E8`.

```python
"""Example 02: Object isolation and exact #HEX recoloring with Nano Banana 3."""

from PIL import Image
from google.genai import types
from client import ASSETS_DIR, MODEL_ID, get_client, save_images, with_retry

client = get_client()
source_image = Image.open(ASSETS_DIR / "01_step2_refined.png")

prompt = (
    "Isolate ONLY the coral insulated coffee tumbler body (below the brushed "
    "steel lid) and recolor it to exact Google Blue #1A73E8. Keep the white "
    "mountain decal, brushed steel lid, oak desk, charcoal notebook, brass "
    "pen, shadows, and lighting completely unchanged."
)

response = with_retry(
    client.models.generate_content,
    model=MODEL_ID,
    contents=[source_image, prompt],
    config=types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(
            aspect_ratio="4:3",
            image_size="1K",
            output_mime_type="image/png",
        ),
    ),
)

out_path = ASSETS_DIR / "02_hex_recolor.png"
save_images(response, [out_path])
print(f"Saved {out_path.name}")
```

**What this does:** Passing a `PIL.Image` alongside the isolation prompt applies a localized `#1A73E8` material swap to the tumbler body while preserving specular highlights, the crisp white mountain decal, and the brushed steel lid.

**Reader takeaway:** Sampling the recolored tumbler pixels in Pillow confirms how physically based lighting interacts with hex targeting. Target `#1A73E8` (`rgb(26, 115, 232)`) has a hue of `214.1°`. On the sunlit left face of the matte tumbler, the rendered pixel reads `#3B6CAB` (`213.8°` hue, almost identical to the target), while the shaded right face drops in brightness to `#243D6C` (`219.2°` hue). In short, the model locks onto the requested brand hue while letting scene lighting and matte surface shading drive realistic luminance variation.

![Tumbler body isolated and recolored to exact #1A73E8](assets/02_hex_recolor.png)

---

### 3. Layer Decomposition & Hidden-Area Inpainting

To build canvas editors or animate individual elements in motion tools, you need clean separation between background, foreground objects, and typography. Here we generate a composite conference graphic where the 3D glass prism overlaps `BUILD 2026`, then extract each layer independently using `types.Background.OPAQUE` for the reconstructed backdrop and `types.Background.TRANSPARENT` for the subject and text layers.

```python
"""Example 03: Layer decomposition (background inpainting, subject, text)."""

from PIL import Image
from google.genai import types
from client import ASSETS_DIR, MODEL_ID, get_client, save_images, with_retry

client = get_client()
base_cfg = types.GenerateContentConfig(
    response_modalities=["IMAGE"],
    image_config=types.ImageConfig(
        aspect_ratio="4:3", image_size="1K", output_mime_type="image/png"
    ),
)

comp_resp = with_retry(
    client.models.generate_content,
    model=MODEL_ID,
    contents=(
        "Create a clean tech conference promo graphic: a glowing 3D glass prism "
        "in the center over a geometric pastel gradient backdrop, with large bold "
        "white headline text 'BUILD 2026' overlapping slightly behind the prism."
    ),
    config=base_cfg,
)
comp_path = ASSETS_DIR / "03_composite.png"
save_images(comp_resp, [comp_path])
composite = Image.open(comp_path)
print("Saved 03_composite.png")

layers = [
    ("03_layer_background.png", types.Background.OPAQUE,
     "Extract ONLY the geometric pastel gradient background. Remove the prism "
     "and all text, seamlessly inpainting the hidden areas."),
    ("03_layer_subject.png", types.Background.TRANSPARENT,
     "Extract ONLY the glowing 3D glass prism on a transparent RGBA background."),
    ("03_layer_text.png", types.Background.TRANSPARENT,
     "Extract ONLY the 'BUILD 2026' text layer on a transparent RGBA background, "
     "reconstructing any letter edges occluded by the prism."),
]

for filename, bg_mode, prompt in layers:
    cfg = types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(
            aspect_ratio="4:3", image_size="1K",
            background=bg_mode, output_mime_type="image/png",
        ),
    )
    resp = with_retry(
        client.models.generate_content, model=MODEL_ID,
        contents=[composite, prompt], config=cfg,
    )
    save_images(resp, [ASSETS_DIR / filename])
    print(f"Saved {filename}")
```

**What this does:** Notice how the occluded sections of the geometric wireframe background and the obscured strokes of the `D` and `2` in `BUILD 2026` are reconstructed cleanly. Both `03_layer_subject.png` and `03_layer_text.png` export as `1152x864` `RGBA` PNGs (`alpha=(0, 255)`).

Because Medium renders articles on a `#FFFFFF` background, pure white text like `'BUILD 2026'` would disappear if uploaded raw. Below, the subject and text layers are composited over a transparency checkerboard for display, while the raw alpha-transparent PNGs (`assets/03_layer_subject.png` and `assets/03_layer_text.png`) remain untouched in the repository.

![Original composite graphic with overlapping prism and typography](assets/03_composite.png)

<!-- Medium editor tip: place the next three images side-by-side in a 3-column grid -->

![Decomposed background layer with hidden geometry inpainted](assets/03_layer_background.png)

![Decomposed foreground prism layer on a transparency checkerboard preview](assets/03_layer_subject_checkerboard.png)

![Decomposed white headline layer on a transparency checkerboard preview](assets/03_layer_text_checkerboard.png)

---

### 4. Native Transparent Stickers (`RGBA`) & Named-Font Restyling

Removing white backgrounds with post-processing heuristics leaves halos around drop shadows and fine edges. Setting `background=types.Background.TRANSPARENT` instructs Nano Banana 3 to render a true 4-channel `RGBA` PNG natively. In Turn 2, we restyle only the typography to `JetBrains Mono`.

```python
"""Example 04: Transparent RGBA asset generation & named-font restyling."""

from PIL import Image
from google.genai import types
from client import ASSETS_DIR, MODEL_ID, get_client, save_images, with_retry

client = get_client()
config = types.GenerateContentConfig(
    response_modalities=["IMAGE"],
    image_config=types.ImageConfig(
        aspect_ratio="1:1",
        image_size="1K",
        background=types.Background.TRANSPARENT,
        output_mime_type="image/png",
    ),
)
chat = client.chats.create(model=MODEL_ID, config=config)

resp1 = with_retry(
    chat.send_message,
    "Create a crisp, modern hexagonal developer sticker badge featuring a "
    "friendly golden banana mascot wearing AR glasses and holding a laptop, "
    "with bold text reading 'NANO BUILDER' at the bottom, on a completely "
    "transparent background with clean die-cut sticker edges.",
)
save_images(resp1, [ASSETS_DIR / "04_badge_initial.png"])

resp2 = with_retry(
    chat.send_message,
    "Keep the mascot, badge shape, and transparent background identical, "
    "but restyle the 'NANO BUILDER' typography into uppercase 'JetBrains Mono' "
    "extra-bold font in crisp white #FFFFFF with a subtle #1A73E8 outline.",
)
final_path = ASSETS_DIR / "04_transparent_asset.png"
save_images(resp2, [final_path])

img = Image.open(final_path)
alpha_extrema = img.getchannel("A").getextrema() if "A" in img.getbands() else None
print(f"Saved {final_path.name}: mode={img.mode}, size={img.size}, alpha={alpha_extrema}")
```

**Verified output:** `Saved 04_transparent_asset.png: mode=RGBA, size=(1024, 1024), alpha=(0, 255)`. The previews below show both turns composited onto a checkerboard so the die-cut outer border and true alpha edges are visible; the raw transparent PNGs (`assets/04_badge_initial.png` and `assets/04_transparent_asset.png`) are in the repo.

<!-- Medium editor tip: drag these two checkerboard previews side-by-side into a 2-column grid -->

![Initial hexagonal developer mascot sticker on transparency checkerboard](assets/04_badge_initial_checkerboard.png)

![Restyled sticker with JetBrains Mono typography on transparency checkerboard](assets/04_transparent_asset_checkerboard.png)

---

### 5. Live Editable Layered Vectors (`SVG_LAYERING`)

When you need infinitely scalable packaging labels, UI badges, or copy that can be localized without calling the model again, pass `task=types.ImageTask.SVG_LAYERING` inside `types.ImageConfig`. On the Gemini for business API, `gemini-nano-banana-3` returns both the raw `image/svg+xml` payload and a rasterized `image/png` preview in `response.parts`.

```python
"""Example 05: Layered vector (SVG) generation with live editable <text>."""

from google.genai import types
from client import ASSETS_DIR, MODEL_ID, get_client, with_retry

client = get_client()

prompt = (
    "Design a clean vector packaging badge for 'SOLARIS COLD BREW' wrapped "
    "around a subtle curved bottle label motif with a warm sunrise icon, "
    "organized into named <g> layers (background, badge, icon, label_text) "
    "and using real live editable SVG <text> elements."
)

response = with_retry(
    client.models.generate_content,
    model=MODEL_ID,
    contents=prompt,
    config=types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(
            task=types.ImageTask.SVG_LAYERING,
            aspect_ratio="1:1",
        ),
    ),
)

svg_path = ASSETS_DIR / "05_vector_output.svg"
png_path = ASSETS_DIR / "05_vector_preview.png"
for part in response.parts or []:
    if part.inline_data and part.inline_data.mime_type == "image/svg+xml":
        svg_path.write_bytes(part.inline_data.data)
    elif part.inline_data and part.inline_data.mime_type == "image/png":
        png_path.write_bytes(part.inline_data.data)

xml = svg_path.read_text(encoding="utf-8")
print(f"Saved {svg_path.name} ({len(xml)} bytes), <g>: {'<g' in xml}, <text>: {'<text' in xml}")
```

**Inspecting the generated XML (`assets/05_vector_output.svg`):**
The output is a clean 157-line, 7,154-byte SVG containing named `<g>` layer groups (`background`, `badge`, `icon`, `label_text`), curved `<path>` definitions, drop-shadow filters, and live `<text>` and `<textPath>` elements. Your frontend or localization pipeline can change `"COLD BREW"` to `"NITRO BREW"` with a simple DOM or string update:

```xml
<g id="label_text">
  <text font-family="'Cinzel', serif" font-weight="700" font-size="68" letter-spacing="10" fill="#261812" text-rendering="geometricPrecision">
    <textPath href="#solaris-arc" startOffset="50%" text-anchor="middle">SOLARIS</textPath>
  </text>
  <text font-family="'Montserrat', sans-serif" font-weight="700" font-size="33" letter-spacing="8" fill="#FFF8EC" text-rendering="geometricPrecision">
    <textPath href="#coldbrew-arc" startOffset="50%" text-anchor="middle">COLD BREW</textPath>
  </text>
  <text font-family="'Montserrat', sans-serif" font-weight="600" font-size="14" letter-spacing="4.5" fill="#634535" text-rendering="geometricPrecision">
    <textPath href="#subtext-arc" startOffset="50%" text-anchor="middle">SMALL BATCH • ROASTED DAILY</textPath>
  </text>
</g>
```

![Rendered preview of the layered SVG output from Nano Banana 3](assets/05_vector_preview.png)

---

## Production Readiness on Google Cloud

Before shipping Nano Banana 3 workflows to production, keep these three Gemini Enterprise Agent Platform architectural practices in mind:

1. **Two-Stage Resolution & Upscaling (`1K`/`2K` to `4K`/`8K`):** Draft and iterate at native `1K` or `2K` resolutions during interactive multi-turn editing to minimize latency and cost. Once your composition and layers are approved, run an upscaling pass up to `4K` or `8K` (the `google-genai==3.8.0` SDK exposes `types.ImageTask.UPSCALE` alongside `"4K"` and `"8K"` size options in `types.ImageConfig`) for print or hero delivery.
2. **Enterprise IAM, Governance & Quotas:** Authenticate via Application Default Credentials locally and Workload Identity Federation or service accounts in Cloud Run and GKE; never embed static API keys in app containers. Use `GOOGLE_CLOUD_LOCATION="global"` for dynamic routing or pin a specific region (such as `us-central1`) for data-residency policies, and wrap bursty generation pipelines with `429 RESOURCE_EXHAUSTED` exponential backoff.
3. **Content Provenance (`SynthID` & `C2PA`):** Every image generated or edited by `gemini-nano-banana-3` includes an imperceptible **SynthID** digital watermark plus **C2PA Content Credentials** metadata, giving downstream CMS, ad-tech, and compliance systems verifiable origin and edit-history signals.

---

## Next Steps

Grab all five runnable scripts, raw transparent PNGs, checkerboard previews, and the live SVG output from the companion repository: [github.com/devenes/nano-banana-3-medium](https://github.com/devenes/nano-banana-3-medium).

* Test interactive prompting, segmentation, and SVG layering directly in **Google AI Studio** or **Google Antigravity**.
* Wire `examples/client.py` into a Cloud Run backend or frontend canvas editor using `types.Background.TRANSPARENT` and `types.ImageTask.SVG_LAYERING`.
* Start with `image_size="1K"` or `"2K"` during interactive prototyping, then promote approved visuals to `4K` or `8K` in your production export pipeline.

---

<!--
Pre-Publish Checklist for Medium (remove this comment block before publishing):
1. Consider replacing raw code blocks with GitHub Gist embeds for syntax highlighting and copy buttons.
2. In the Medium editor, arrange the marked image pairs/grids side-by-side:
   - Example 1: 01_step1_base.png | 01_step2_refined.png
   - Example 3: 03_composite.png on top, then 03_layer_background.png | 03_layer_subject_checkerboard.png | 03_layer_text_checkerboard.png
   - Example 4: 04_badge_initial_checkerboard.png | 04_transparent_asset_checkerboard.png
3. Add 5 Medium topics before publishing:
   Google Cloud, Gemini Enterprise Agent Platform, Artificial Intelligence, Python, Generative AI
4. SEO Title: Nano Banana 3 on Gemini Enterprise Agent Platform: Layer Splitting, RGBA & Editable SVGs
   SEO Description: Hands-on Python guide to gemini-nano-banana-3 on Gemini Enterprise Agent Platform covering multi-turn edits, #HEX isolation, layer decomposition, transparent PNGs, and live SVGs.
-->
