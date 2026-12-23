from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

from PIL import Image, ImageDraw, ImageOps
from PIL.Image import open as open_image

from backend.schemas import Detection


MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")
COLORS = {"D00": "#72d7ff", "D10": "#f8db66", "D20": "#caacff", "D40": "#ffae7d"}


class ImageTooLarge(ValueError):
    pass


def decode_image(payload: bytes) -> Image.Image:
    # Ultralytics replaces Image.open to try installing an HEIF plugin when decoding fails.
    with open_image(BytesIO(payload), formats=SUPPORTED_FORMATS) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ImageTooLarge("Images can contain up to 24 megapixels")
        if getattr(source, "is_animated", False):
            raise ValueError("Animated images are unsupported")
        return ImageOps.exif_transpose(source).convert("RGB")


def write_image(root: Path, analysis_id: UUID, image: Image.Image) -> None:
    with NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            image.save(temporary, "JPEG", quality=95)
            temporary.close()
            pending.replace(root / f"{analysis_id}.jpg")
        finally:
            pending.unlink(missing_ok=True)


def annotate_image(path: Path, detections: list[Detection]) -> bytes:
    with open_image(path) as source:
        annotated = source.convert("RGB")

    draw = ImageDraw.Draw(annotated)
    for detection in detections:
        color = COLORS[detection.code]
        x1, y1, x2, y2 = detection.box
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"{detection.label} {detection.confidence:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), label)
        label_width = right - left + 8
        label_height = bottom - top + 6
        label_x = max(0, min(x1, annotated.width - label_width))
        label_y = max(0, y1 - label_height)
        draw.rectangle((label_x, label_y, label_x + label_width, label_y + label_height), fill=color)
        draw.text((label_x + 4 - left, label_y + 3 - top), label, fill="#17171a")

    output = BytesIO()
    annotated.save(output, "JPEG", quality=95)
    return output.getvalue()
