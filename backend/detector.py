import hashlib
import json
from pathlib import Path
from threading import Lock
from typing import Protocol

from PIL import Image

from backend.schemas import LABELS, Detection


class Detector(Protocol):
    model_version: str

    def predict(self, image: Image.Image) -> list[Detection]:
        ...


class YoloDetector:
    def __init__(self, bundle: Path, device: str) -> None:
        data = json.loads((bundle / "model.json").read_text(encoding="utf-8"))
        if data["class_codes"] != list(LABELS) or data["weights"] != "best.pt":
            raise ValueError("Unexpected model class map or weights filename")
        weights = bundle / "best.pt"
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != data["weights_sha256"]:
                raise ValueError("Model weights failed the bundle checksum")
        from ultralytics import YOLO

        self._model = YOLO(str(weights), task="detect")
        self._settings = {
            "device": device,
            "imgsz": data["image_size"],
            "conf": data["confidence"],
            "iou": data["nms_iou"],
            "max_det": data["max_detections"],
            "rect": False,
            "verbose": False,
        }
        self._lock = Lock()
        self.model_version = data["model_version"]

    def predict(self, image: Image.Image) -> list[Detection]:
        # Ultralytics reuses a predictor instance across calls.
        with self._lock:
            result = self._model.predict(source=image, **self._settings)[0]
            rows = result.boxes.data.cpu().tolist()
        width, height = image.size
        codes = tuple(LABELS)
        detections = []
        for x1, y1, x2, y2, confidence, class_id in rows:
            code = codes[int(class_id)]
            box = (
                max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
            )
            if box[2] > box[0] and box[3] > box[1]:
                detections.append(Detection(code=code, label=LABELS[code], confidence=confidence, box=box))
        return detections
