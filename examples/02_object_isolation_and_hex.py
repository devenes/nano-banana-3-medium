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
