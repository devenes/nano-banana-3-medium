# Nano Banana 3 (`gemini-nano-banana-3`) on Gemini Enterprise Agent Platform

Hands-on code examples and Medium article draft demonstrating **Nano Banana 3** (`gemini-nano-banana-3`) via the `google-genai` Python SDK on Google Cloud's Gemini Enterprise Agent Platform (formerly Vertex AI) using Application Default Credentials (ADC).

## Prerequisites

- Python 3.11+
- Google Cloud CLI (`gcloud`)
- A Google Cloud project with the Gemini Enterprise Agent Platform API (`aiplatform.googleapis.com`) enabled

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="global"
```

## Running the Examples

Run any script from the repository root (Python places `examples/` on `sys.path[0]`, so `from client import ...` resolves automatically):

```bash
python examples/01_base_and_multiturn_edit.py
python examples/02_object_isolation_and_hex.py
python examples/03_layer_decomposition.py
python examples/04_transparent_sticker_and_font.py
python examples/05_live_editable_svg.py
```

- `examples/client.py`: Gemini Enterprise Agent Platform client init (`enterprise=True`), `429 RESOURCE_EXHAUSTED` exponential backoff helper (`with_retry`), and image saving helper.
- `examples/01_base_and_multiturn_edit.py`: Base image generation + iterative multi-turn edit (`01_step1_base.png`, `01_step2_refined.png`).
- `examples/02_object_isolation_and_hex.py`: Object isolation and exact `#HEX` recoloring (`02_hex_recolor.png`).
- `examples/03_layer_decomposition.py`: Splitting a composite image into background, subject, and text layers (`03_composite.png`, `03_layer_*.png`).
- `examples/04_transparent_sticker_and_font.py`: Transparent `RGBA` PNG asset + named font styling (`04_badge_initial.png`, `04_transparent_asset.png`).
- `examples/05_live_editable_svg.py`: Layered SVG output with live editable `<text>` and `<g>` elements (`05_vector_output.svg`, `05_vector_preview.png`).

`assets/` also contains `00_cover_hero.png` (16:9 hero cover graphic) and `*_checkerboard.png` composites so transparent white text and alpha-channel edges display cleanly on light backgrounds such as Medium.
