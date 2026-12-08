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
