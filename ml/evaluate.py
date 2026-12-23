"""Select a detection threshold on validation and score a frozen detector on test."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from time import perf_counter

from ml.train import data_fingerprints, file_sha256, write_json


CLASSES = ("D00", "D10", "D20", "D40")
MATCH_IOU = 0.50
NMS_IOU = 0.70
AP_CONFIDENCE_FLOOR = 0.001
MAX_DETECTIONS = 300


def verify_candidate(args, hashes):
    run_info = args.run_info or args.weights.resolve().parent.parent / "run-info.json"
    provenance = json.loads(run_info.read_text(encoding="utf-8"))
    if any(provenance.get(key) != value for key, value in hashes.items()):
        raise ValueError("The candidate was trained on a different dataset split.")
    if file_sha256(args.weights) != provenance.get("best_checkpoint_sha256"):
        raise ValueError("Candidate checkpoint checksum does not match training provenance.")
    return provenance


def split_images(data, split):
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset

    config = check_det_dataset(str(data), autodownload=False)
    if tuple(config["names"].values()) != CLASSES:
        raise ValueError(f"Expected dataset class order {CLASSES}, got {config['names']}")
    root = Path(config[split])
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower()[1:] in IMG_FORMATS)
    if not paths:
        raise ValueError(f"{split} split has no images: {root}")
    return paths


def prediction_parameters(image_size, confidence, device):
    return {
        "imgsz": image_size,
        "conf": confidence,
        "iou": NMS_IOU,
        "max_det": MAX_DETECTIONS,
        "device": device,
        "rect": False,
        "verbose": False,
    }


def validate(model, args, split, directory):
    metrics = model.val(
        data=str(args.data),
        split=split,
        batch=args.batch,
        plots=True,
        project=str(directory.resolve()),
        name=f"{split}_plots",
        exist_ok=True,
        **prediction_parameters(args.image_size, AP_CONFIDENCE_FLOOR, args.device),
    )
    return metrics.box


def average_precision(box):
    class_ap = {
        CLASSES[int(index)]: {"ap50": float(ap50), "ap50_95": float(ap)}
        for index, ap50, ap in zip(box.ap_class_index, box.ap50, box.ap)
    }
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "classes": {
            code: class_ap.get(code, {"ap50": 0.0, "ap50_95": 0.0})
            for code in CLASSES
        },
    }


def select(model, args):
    import numpy as np
    import ultralytics

    data_hashes = data_fingerprints(args.data)
    provenance = verify_candidate(args, data_hashes)
    split_images(args.data, "val")
    args.output.mkdir(parents=True, exist_ok=False)
    box = validate(model, args, "val", args.output)
    values = np.asarray(getattr(box, "px", []))
    curves = np.asarray(getattr(box, "f1_curve", []))
    eligible = values >= AP_CONFIDENCE_FLOOR
    if not eligible.any() or curves.ndim != 2 or not np.any(curves[:, eligible]):
        raise RuntimeError("Validation produced no usable positive matches for selecting a confidence threshold.")
    threshold = float(values[eligible][np.argmax(curves[:, eligible].mean(axis=0))])
    checkpoint = args.output / "best.pt"
    copy2(args.weights, checkpoint)
    digest = file_sha256(checkpoint)
    settings = {
        "model_version": f"road-damage-{digest[:12]}",
        "weights": checkpoint.name,
        "weights_sha256": digest,
        "class_codes": list(CLASSES),
        "confidence": threshold,
        "image_size": args.image_size,
        "nms_iou": NMS_IOU,
        "max_detections": MAX_DETECTIONS,
        "matching_iou": MATCH_IOU,
        "threshold_selection": "maximize mean per-class F1 curve over labeled validation at IoU 0.50",
        "validation": average_precision(box),
        "pretrained_model": provenance["model"],
        "training_fraction": provenance["training_fraction"],
        "ultralytics": ultralytics.__version__,
        **data_hashes,
    }
    write_json(args.output / "model.json", settings)
    print(json.dumps(settings, indent=2))
    return settings


def label_boxes(image, height, width):
    from ultralytics.data.utils import img2label_paths

    label = Path(img2label_paths([str(image)])[0])
    truth = [[] for _ in CLASSES]
    for line in label.read_text(encoding="utf-8").splitlines():
        class_id, x, y, w, h = line.split()
        x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        truth[int(class_id)].append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return truth


def match_boxes(predictions, targets):
    import numpy as np

    if not len(predictions) or not len(targets):
        return 0
    targets = np.asarray(targets)
    target_areas = (targets[:, 2:] - targets[:, :2]).prod(axis=1)
    unmatched = np.ones(len(targets), dtype=bool)
    for box in predictions:
        lower = np.maximum(box[:2], targets[:, :2])
        upper = np.minimum(box[2:], targets[:, 2:])
        intersections = np.maximum(upper - lower, 0).prod(axis=1)
        box_area = (box[2:] - box[:2]).prod()
        unions = box_area + target_areas - intersections
        overlaps = np.where(unmatched, intersections / np.maximum(unions, 1e-9), -1)
        index = int(overlaps.argmax())
        if overlaps[index] >= MATCH_IOU:
            unmatched[index] = False
    return int((~unmatched).sum())


def rates(tp, fp, fn):
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def save_example(result, truth, path):
    import cv2

    overlay = result.plot()
    for index, boxes in enumerate(truth):
        for box in boxes:
            x1, y1, x2, y2 = (round(coordinate) for coordinate in box)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (30, 220, 30), 1)
            cv2.putText(overlay, f"Label {CLASSES[index]}", (x1, max(13, y2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 220, 30), 1)
    if not cv2.imwrite(str(path), overlay):
        raise OSError(f"Could not write overlay: {path}")


def fixed_threshold_metrics(model, paths, settings, args):
    import numpy as np

    totals = np.zeros((len(CLASSES), 3), dtype=int)
    examples = {}
    for image in paths:
        result = model.predict(
            source=str(image),
            **prediction_parameters(settings["image_size"], settings["confidence"], args.device),
        )[0]
        truth = label_boxes(image, *result.orig_shape)
        predicted_boxes = result.boxes.xyxy.cpu().numpy()
        confidence_order = np.argsort(-result.boxes.conf.cpu().numpy(), kind="stable")
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        image_counts = np.zeros_like(totals)
        for index, targets in enumerate(truth):
            order = confidence_order[class_ids[confidence_order] == index]
            tp = match_boxes(predicted_boxes[order], targets)
            image_counts[index] = (tp, len(order) - tp, len(targets) - tp)
        totals += image_counts
        for label, column in (("false-positive", 1), ("missed-detection", 2), ("true-positive", 0)):
            if label not in examples and image_counts[:, column].sum():
                path = args.output / f"example-{label}.jpg"
                save_example(result, truth, path)
                examples[label] = {"image": image.name, "overlay": path.name}
    class_metrics = {}
    for code, (tp, fp, fn) in zip(CLASSES, totals.tolist()):
        class_metrics[code] = {
            "precision_recall_f1": rates(tp, fp, fn),
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    if not all(row["support"] for row in class_metrics.values()):
        raise ValueError("Expected test ground truth in all four classes.")
    micro = rates(*totals.sum(axis=0).tolist())
    macro = {
        key: sum(row["precision_recall_f1"][key] for row in class_metrics.values()) / len(CLASSES)
        for key in micro
    }
    return {"classes": class_metrics, "micro": micro, "macro": macro, "examples": examples}


def load_selection(selection, data):
    import ultralytics

    settings = json.loads(selection.read_text(encoding="utf-8"))
    weights = selection.parent / settings["weights"]
    if file_sha256(weights) != settings["weights_sha256"]:
        raise ValueError("Frozen checkpoint checksum does not match model.json.")
    if any(settings[key] != value for key, value in data_fingerprints(data).items()):
        raise ValueError("Prepared dataset differs from the validation selection.")
    if settings["ultralytics"] != ultralytics.__version__:
        raise ValueError(f"Use Ultralytics {settings['ultralytics']} to evaluate this bundle.")
    return settings, weights


def evaluate(args):
    import ultralytics
    from ultralytics import YOLO

    settings, weights = load_selection(args.selection, args.data)
    args.image_size = settings["image_size"]
    paths = split_images(args.data, "test")
    args.output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(weights))
    if tuple(model.names.values()) != CLASSES:
        raise ValueError(f"Unexpected checkpoint classes: {model.names}")
    report = {
        "split": "test",
        "image_count": len(paths),
        "model_version": settings["model_version"],
        "weights_sha256": settings["weights_sha256"],
        "manifest_sha256": settings["manifest_sha256"],
        "ultralytics": ultralytics.__version__,
        "confidence": settings["confidence"],
        "matching_iou": MATCH_IOU,
        "nms_iou": NMS_IOU,
        "ap_confidence_floor": AP_CONFIDENCE_FLOOR,
        "average_precision": average_precision(validate(model, args, "test", args.output)),
        "fixed_threshold": fixed_threshold_metrics(model, paths, settings, args),
    }
    write_json(args.output / "metrics.json", report)
    print(json.dumps(report, indent=2))
    return report


def cpu_model():
    import platform

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def benchmark(model, args, settings=None):
    import platform

    import numpy as np
    import torch
    import ultralytics

    if args.images < 1:
        raise ValueError("Provide at least one benchmark image.")
    images = split_images(args.data, "val")
    indices = np.linspace(0, len(images) - 1, num=min(args.images, len(images)), dtype=int)
    confidence = 0.25 if settings is None else settings["confidence"]
    parameters = prediction_parameters(args.image_size, confidence, "cpu")
    if settings is not None:
        parameters.update(iou=settings["nms_iou"], max_det=settings["max_detections"])
    model.predict(source=str(images[0]), **parameters)
    prediction_times = []
    inference_times = []
    for index in indices:
        started = perf_counter()
        result = model.predict(source=str(images[index]), **parameters)[0]
        prediction_times.append(1000 * (perf_counter() - started))
        inference_times.append(result.speed["inference"])
    info = {
        "weights_sha256": file_sha256(args.weights),
        "model_version": settings["model_version"] if settings is not None else None,
        "manifest_sha256": data_fingerprints(args.data)["manifest_sha256"],
        "hardware": cpu_model(),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "device": "cpu",
        "image_count": len(prediction_times),
        "split": "val",
        "image_size": args.image_size,
        "confidence": confidence,
        "inference": {
            "median_ms": float(np.median(inference_times)),
            "p95_ms": float(np.percentile(inference_times, 95)),
            "timing_scope": "Ultralytics model inference excluding preprocessing and postprocessing",
        },
        "median_ms": float(np.median(prediction_times)),
        "p95_ms": float(np.percentile(prediction_times, 95)),
        "timing_scope": "warmed single-image predict call including file I/O and postprocessing",
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, info)
    print(json.dumps(info, indent=2))
    return info


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=Path("data/prepared/data.yaml"))
    checks = argparse.ArgumentParser(add_help=False, parents=[common])
    checks.add_argument("--device", default="0")
    checks.add_argument("--batch", default=8, type=int)
    checks.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    selection = commands.add_parser("select", parents=[checks], help="Select threshold on validation only")
    selection.add_argument("--weights", type=Path, required=True)
    selection.add_argument("--run-info", type=Path, help="Training provenance for a copied checkpoint")
    selection.add_argument("--image-size", default=640, type=int)
    final = commands.add_parser("test", parents=[checks], help="Score the frozen bundle on test")
    final.add_argument("--selection", type=Path, required=True, help="Frozen model.json from select")
    latency = commands.add_parser("benchmark", parents=[common], help="Measure local CPU latency on validation images")
    model_source = latency.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--weights", type=Path, help="Candidate checkpoint at a common confidence of 0.25")
    model_source.add_argument("--selection", type=Path, help="Frozen model.json from select")
    latency.add_argument("--output", type=Path, help="Path for the benchmark JSON report")
    latency.add_argument("--image-size", default=640, type=int)
    latency.add_argument("--images", default=30, type=int)
    args = parser.parse_args()
    args.data = args.data.resolve(strict=True)
    return args


def main():
    args = parse_args()
    if args.command == "test":
        evaluate(args)
        return
    from ultralytics import YOLO

    settings = None
    if args.command == "benchmark" and args.selection:
        settings, args.weights = load_selection(args.selection, args.data)
        args.image_size = settings["image_size"]
    model = YOLO(str(args.weights.resolve(strict=True)))
    if tuple(model.names.values()) != CLASSES:
        raise ValueError(f"Unexpected checkpoint classes: {model.names}")
    if args.command == "select":
        select(model, args)
    else:
        benchmark(model, args, settings)


if __name__ == "__main__":
    main()
