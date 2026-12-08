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
