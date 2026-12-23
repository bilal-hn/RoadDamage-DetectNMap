"""Fine-tune a YOLO11 road-damage detector with auditable run settings."""

import argparse
import hashlib
import json
import platform
from pathlib import Path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_fingerprints(data):
    manifest = data.with_name("manifest.json")
    if not manifest.is_file():
        raise FileNotFoundError(f"Prepared split manifest missing: {manifest}")
    return {"data_sha256": file_sha256(data), "manifest_sha256": file_sha256(manifest)}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_resume_data(model, checkpoint, hashes):
    if model.ckpt.get("optimizer") is None or model.ckpt.get("epoch", -1) < 0:
        raise ValueError("Resume needs an unfinished checkpoint containing optimizer and epoch state.")
    provenance = json.loads((checkpoint.parent.parent / "run-inputs.json").read_text())
    embedded_data = Path(model.ckpt.get("train_args", {}).get("data") or "")
    recorded_paths = provenance.get("data_paths", [provenance["data"]])
    if embedded_data not in {Path(path) for path in recorded_paths}:
        raise ValueError("The checkpoint dataset path is absent from the training record.")
    if embedded_data.is_file() and data_fingerprints(embedded_data) != hashes:
        raise ValueError("The dataset at the checkpoint's original path differs from the supplied dataset.")
    if any(provenance.get(key) != value for key, value in hashes.items()):
        raise ValueError("The supplied dataset does not match the original training split.")
    return provenance


def train(args):
    import torch
    import ultralytics
    from ultralytics import YOLO

    data = args.data.resolve(strict=True)
    hashes = data_fingerprints(data)
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a Colab T4 runtime before training.")
    gpu = None if args.device == "cpu" else torch.cuda.get_device_name(int(args.device))
    print(f"Device: {gpu or 'CPU'} | torch: {torch.__version__} | ultralytics: {ultralytics.__version__}")
    output = args.output.resolve()
    checkpoint = args.resume.resolve(strict=True) if args.resume else None
    run_dir = checkpoint.parent.parent if checkpoint else output / args.name
    if not checkpoint and run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}. Choose a new name or resume its checkpoint.")
    if checkpoint:
        companions = ("weights/best.pt", "results.csv", "run-inputs.json")
        missing = [name for name in companions if not (run_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Cannot resume {checkpoint.name}. Restore {', '.join(missing)} from the same run backup "
                f"to {run_dir} before resuming."
            )
    initialization = getattr(args, "fine_tune_from", None)
    if initialization:
        initialization = initialization.resolve(strict=True)
    weights = checkpoint or initialization or args.model
    model = YOLO(str(weights))
    provenance = {
        "model": args.model,
        "training_fraction": args.fraction,
        "data": str(data),
        **hashes,
    }
    if checkpoint:
        provenance = verify_resume_data(model, checkpoint, hashes)
    elif initialization:
        from ml.dataset import CLASSES

        if tuple(model.names[index] for index in sorted(model.names)) != CLASSES:
            raise ValueError(f"Fine-tuning requires checkpoint classes in this order: {CLASSES}")
        provenance.update(initial_weights=str(initialization), initial_weights_sha256=file_sha256(initialization))

    def record_inputs(trainer):
        actual = Path(trainer.args.data).resolve(strict=True)
        if actual != data or data_fingerprints(actual) != hashes:
            raise ValueError("Trainer resolved a different dataset from the verified split.")
        # Pre-register the relocated split before saving checkpoints that will refer to it.
        # Preserve previous paths so a second interruption can still use an older checkpoint.
        recorded_paths = provenance.setdefault("data_paths", [provenance["data"]])
        if str(actual) not in recorded_paths:
            recorded_paths.append(str(actual))
        write_json(Path(trainer.save_dir) / "run-inputs.json", provenance)

    model.add_callback("on_pretrain_routine_start", record_inputs)
    if checkpoint:
        results = model.train(resume=True, data=str(data), device=args.device, save_dir=str(run_dir))
    else:
        results = model.train(
            data=str(data),
            project=str(output),
            name=args.name,
            device=args.device,
            epochs=args.epochs,
            imgsz=args.image_size,
            batch=args.batch,
            workers=args.workers,
            fraction=args.fraction,
            seed=args.seed,
            deterministic=True,
            amp=args.device != "cpu",
            plots=True,
            save=True,
            save_period=args.save_period,
            patience=20,
            hsv_h=0.01,
            hsv_s=0.25,
            hsv_v=0.25,
            degrees=0.0,
            translate=0.05,
            scale=0.25,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            erasing=0.0,
        )
    run_dir = Path(model.trainer.save_dir)
    run_info = {
        **provenance,
        "data": str(data),
        "device": args.device,
        "gpu": gpu,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "best_checkpoint_sha256": file_sha256(model.trainer.best),
        "resumed_from": str(checkpoint) if checkpoint else None,
        "metrics": {str(key): float(value) for key, value in results.results_dict.items()},
    }
    write_json(run_dir / "run-info.json", run_info)
    print(f"Run artifacts: {run_dir}")
    return run_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/data.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="yolo11n-baseline")
    parser.add_argument("--model", choices=("yolo11n.pt", "yolo11s.pt"), default="yolo11n.pt")
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu'")
    parser.add_argument("--epochs", default=60, type=int)
    parser.add_argument("--image-size", default=640, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--fraction", default=1.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--save-period", default=5, type=int)
    checkpoint_options = parser.add_mutually_exclusive_group()
    checkpoint_options.add_argument("--resume", type=Path, help="Path to an unfinished run's last.pt or periodic checkpoint")
    checkpoint_options.add_argument("--fine-tune-from", type=Path, help="Local trained weights to initialize a new run")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be greater than 0 and at most 1")
    return args


if __name__ == "__main__":
    train(parse_args())
