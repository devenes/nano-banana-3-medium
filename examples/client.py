"""Shared Vertex AI client and asset helpers for Nano Banana 3 examples."""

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
    """Initialize a Vertex AI GenAI client using Application Default Credentials."""
    return genai.Client(
        vertexai=True,
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
    )


def with_retry(fn, *args, retries: int = 4, base_delay: float = 10.0, **kwargs):
    """Retry transient Vertex AI 429 RESOURCE_EXHAUSTED errors with backoff."""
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
