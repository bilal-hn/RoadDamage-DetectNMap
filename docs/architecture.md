# RoadDetection-D&M architecture and API

Follow the [local app setup](../README.md#local-app) to start PostgreSQL, FastAPI, and the React frontend. FastAPI serves interactive API documentation at `http://127.0.0.1:8000/docs` and the OpenAPI schema at `/openapi.json`.

## Data flow and storage

```mermaid
flowchart LR
    A[RDD2022 labeled images] --> B[Audit and grouped split]
    B --> C[YOLO11 training and validation selection]
    C --> D[best.pt and model.json]
    D --> E[FastAPI inference]
    F[React upload and report views] <-->|HTTP| E
    E <-->|Report metadata and detections| G[(PostgreSQL)]
    E <-->|Normalized JPEG| H[Local image directory]
```

The [dataset pipeline](../ml/dataset.py) writes the grouped splits and manifest. The [evaluation pipeline](../ml/evaluate.py) chooses the operating threshold on validation and packages it with the weights, class map, image size, non-maximum suppression settings, and model version. The held-out test uses the frozen bundle. [The detector](../backend/detector.py) verifies the weights checksum and class mapping and loads the model once per API process. It uses CPU by default and accepts `ROAD_DEVICE` to select the inference device.

[FastAPI](../backend/api.py) decodes the upload, applies EXIF orientation, converts to RGB, and runs inference on the normalized image. The returned `box` array is `[x1, y1, x2, y2]` in pixels of that image, with the origin at the top left. The frontend uses the returned dimensions to draw overlays.

[PostgreSQL](../backend/store.py) stores each report's UUID, UTC submission timestamp, filename, dimensions, optional location, model version, and detections as JSONB. The local image directory stores a normalized JPEG per report, named by UUID. The annotated download draws the saved boxes onto that JPEG on request. Keep both the database and image directory to recover complete reports after a restart. The API writes the JPEG before committing its report and can leave an unreferenced JPEG if the database write fails.

| Setting | Role |
| --- | --- |
| `ROAD_DATABASE_URL` | PostgreSQL connection string. The default matches the local Compose database. |
| `ROAD_IMAGE_DIR` | Directory for saved JPEGs. Defaults to `storage/images`. |
| `ROAD_MODEL_DIR` | Directory containing `model.json` and `best.pt`. The README starts the app with `artifacts/yolo11n`. |

## HTTP endpoints

| Method and path | Response |
| --- | --- |
| `GET /health` | Model version when the database and detector are ready. Reports HTTP 503 when either is unavailable. |
| `POST /api/analyses` | Accepts a multipart form with required `image` and optional `location_name`, `latitude`, and `longitude`. Returns the saved report with HTTP 201. |
| `GET /api/analyses` | History ordered newest first as `{total, items}`. `limit` defaults to 20 and accepts 1–100. `offset` defaults to 0. |
| `GET /api/analyses/{analysis_id}` | Saved report, including its detections and model version. |
| `GET /api/analyses/{analysis_id}/image` | Saved normalized JPEG. |
| `GET /api/analyses/{analysis_id}/annotated` | Downloadable JPEG with detection boxes and labels. |
| `GET /api/analyses/{analysis_id}/download` | Downloadable report JSON. |
| `GET /api/map` | `{items}` containing reports with both coordinates and at least one detected defect. |
| `GET /api/dashboard` | Counts of analyzed images, detected boxes, and mapped damage reports, plus category counts, confidence statistics, and up to five recent submissions. |

`POST /api/analyses` checks the decoded file format and accepts still JPEG, PNG, and WebP images up to 12 MiB and 24 megapixels. HTTP 413 indicates a size limit and 415 indicates an invalid or unsupported image. The optional location name accepts up to 160 characters. Coordinates must be supplied together, with WGS84 latitude from −90 to 90 and longitude from −180 to 180. Invalid form fields return HTTP 422. Report routes return HTTP 404 for a valid UUID with no saved report.

## Location and report counts

Users enter coordinates or pick them on the Leaflet map. Each geotagged report with detections contributes one map marker and one `geotagged_reports` count. A geotagged report with zero detections stays in history and contributes to analyzed images. Reports with detections and no coordinates still contribute detections to the dashboard totals, category counts, and confidence summaries. The map's category filter keeps reports containing at least one detection of the selected class.

Leaflet displays OpenStreetMap tiles with contributor attribution. The basemap requires internet access. Saved reports and inference use the local API, image storage, database, and installed model bundle.
