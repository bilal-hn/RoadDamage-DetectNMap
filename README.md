# RoadDetection-D&M

RoadDetection-D&M detects visible road damage in uploaded images and displays saved results in a local React dashboard and map.

| Class | Damage |
| --- | --- |
| D00 | Longitudinal crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |

## Demo

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="docs/demo.gif">
  <img src="docs/demo-preview.jpg" alt="RoadDetection-D&amp;M analysis with two detected cracks, confidence scores, and report downloads.">
</picture>

[Open or download the 45-second demo GIF](docs/demo.gif?raw=true).

The walkthrough uses real predictions from the released model on two selected RDD2022 validation photos. It shows image upload, GPS entry and map picking, bounding-box toggling, JSON and annotated-image downloads, report history, damage-category filtering, and dashboard totals. The pins use illustrative coordinates. Basemap imagery is from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

Demo photos `China_MotorBike_000918.jpg` and `Japan_003800.jpg` are by Deeksha Arya and collaborators. The recording displays them with detection overlays. The road-image excerpts and their overlays are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [RDD2022 v1 source](https://doi.org/10.6084/m9.figshare.21431547.v1).

## Dataset and evaluation

The source is [RDD2022 v1](https://doi.org/10.6084/m9.figshare.21431547.v1) by Deeksha Arya and collaborators. The [data article](https://doi.org/10.1002/gdj3.260) describes the six-country collection. The [dataset maintainers](https://github.com/sekilab/RoadDamageDetector) list CC BY-SA 4.0 for the original images. Raw images and annotations are downloaded from the official release and stored outside Git. The separate challenge test images have no published labels and are excluded by the download script.

The preparation pipeline audits image and VOC XML pairs, converts the four challenge classes to YOLO labels, and partitions the labeled data into grouped train, validation, and test sets. Image IDs approximate capture sequences where metadata is unavailable. The completed baseline uses YOLO11n with a confidence threshold selected on validation. See the [model card](docs/model-card.md) and [evaluation notebook](notebooks/03_evaluation.ipynb) for the operating point, measured performance, and limitations.

## Colab notebooks

- [Dataset audit](notebooks/01_dataset_audit.ipynb) shows split counts, class and country coverage, and original annotation boxes.
- [Training](notebooks/02_training.ipynb) fine-tunes COCO-pretrained YOLO11n and displays learning curves and validation examples.
- [Evaluation](notebooks/03_evaluation.ipynb) freezes the operating threshold on validation data and scores the labeled test split.

The notebooks use a Colab T4 runtime. Set `ROADDETECTION_REPO` to the project directory if the kernel starts elsewhere. Dataset preparation needs space for the 13.3 GB archive, extracted files, prepared dataset, and a temporary country archive. From the project root, install the dependencies and fetch the dataset.

```sh
python -m pip install -r requirements-audit.txt -r requirements-train.txt
bash scripts/fetch_rdd2022.sh
```

The following commands run the same workflow from the project root. For notebook-driven runs, choose `baseline` in the training notebook after the smoke run. In the evaluation notebook, enable `RUN_FINAL_TEST` after reviewing the frozen validation selection.

```sh
python -m ml.dataset
python -m ml.train --name yolo11n-smoke --epochs 1 --fraction 0.02 --batch 8
python -m ml.train --name yolo11n-baseline --epochs 60 --batch 8
python -m ml.evaluate select --weights runs/yolo11n-baseline/weights/best.pt --output artifacts/yolo11n
python -m ml.evaluate test --selection artifacts/yolo11n/model.json --output runs/yolo11n-test
```

`ml.train --resume` requires an unfinished checkpoint with optimizer state, the matching run metadata, and the original prepared split.

## Local app

Use Python 3.12 and PostgreSQL. A GitHub checkout includes the released `model.json` and `best.pt` under `artifacts/yolo11n`. Verify them from the project root.

```sh
sha256sum -c artifacts/release/model.sha256
```

The same model is available as a standalone archive from the [GitHub release](https://github.com/bilal-hn/RoadDetection-DandM/releases/tag/road-damage-13b428418d5b). For an archive-based install, place the archive and its SHA-256 sidecar under `artifacts/release` before running the following commands.

```sh
(cd artifacts/release && sha256sum -c road-damage-13b428418d5b.tar.gz.sha256)
tar -xzf artifacts/release/road-damage-13b428418d5b.tar.gz artifacts/yolo11n
```

Start the database and API from the project root. The first install command selects the CPU build of PyTorch on Linux.

```sh
docker compose up -d --wait database
python -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r backend/requirements.txt -r requirements-train.txt
ROAD_MODEL_DIR=artifacts/yolo11n .venv/bin/python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

If you already run PostgreSQL, create an empty database and set `ROAD_DATABASE_URL` to its connection string before starting the API. Set the same variable if you override the Compose port or password. `curl -fsS http://127.0.0.1:8000/health` reports readiness and the loaded model version.

In a second terminal, use Node 22.12 or newer.

```sh
cd frontend
npm ci
npm run dev
```

Open the URL printed by Vite. API documentation is served at `http://127.0.0.1:8000/docs`. The app saves analyzed images locally and uses PostgreSQL for reports and detections. GPS coordinates are optional. The map uses OpenStreetMap tiles and needs internet access to show the basemap.

See the [architecture and API reference](docs/architecture.md) for data flow, storage, routes, and report counts.

## Release files and licenses

The local handoff includes the demo at `artifacts/demo/road-detection-demo.mp4`, its walkthrough and verification reports in `artifacts/demo`, and the held-out metrics and CPU benchmark JSON in `artifacts/release`. The local MP4 uses illustrative GPS and was recorded with basemap tiles disabled.

The project code and trained model are provided under the [GNU Affero General Public License v3.0](LICENSE). Example road frames in the notebooks and demo use images by Deeksha Arya and collaborators, with overlays added for annotation or model review. The dataset maintainers list [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the images. [RDD2022 v1](https://doi.org/10.6084/m9.figshare.21431547.v1) · [Dataset maintainers](https://github.com/sekilab/RoadDamageDetector) · [Ultralytics licensing](https://www.ultralytics.com/license).
