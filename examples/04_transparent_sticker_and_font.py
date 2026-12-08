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
