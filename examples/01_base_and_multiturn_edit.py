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
