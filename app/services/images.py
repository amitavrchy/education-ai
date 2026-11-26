import base64
import binascii

from app.llm import LLMError
from app.schemas import ImageInput

SIGNATURES = {
    "image/jpeg": [b"\xff\xd8\xff"],
    "image/png": [b"\x89PNG"],
    "image/gif": [b"GIF8"],
    "image/webp": [b"RIFF"],
}


def image_blocks(images: list[ImageInput], max_mb: int) -> list[dict]:
    """Validates base64 images (size, declared type matches file signature) → Claude image blocks."""
    blocks = []
    for img in images:
        try:
            raw = base64.b64decode(img.data, validate=True)
        except (binascii.Error, ValueError) as error:
            raise LLMError("INVALID_IMAGE", 422) from error
        if not raw or len(raw) > max_mb * 1024 * 1024:
            raise LLMError("INVALID_IMAGE" if not raw else "FILE_TOO_LARGE", 422)
        if not any(raw.startswith(sig) for sig in SIGNATURES[img.media_type]):
            raise LLMError("INVALID_IMAGE", 422)
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": img.media_type, "data": img.data}})
    return blocks
