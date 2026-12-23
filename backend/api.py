import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Protocol
from uuid import UUID, uuid4

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from backend.detector import Detector, YoloDetector
from backend.images import MAX_UPLOAD_BYTES, ImageTooLarge, annotate_image, decode_image, write_image
from backend.schemas import Analysis, Dashboard, History, MapReports
from backend.store import PostgresStore


LOGGER = logging.getLogger(__name__)
DEFAULT_DSN = "postgresql://road_detection:road_detection_dev@127.0.0.1:5432/road_detection"


class Store(Protocol):
    def initialize(self) -> None: ...
    def ping(self) -> None: ...
    def add(self, analysis: Analysis) -> None: ...
    def get(self, analysis_id: UUID) -> Analysis | None: ...
    def history(self, limit: int, offset: int) -> History: ...
    def map_reports(self) -> MapReports: ...
    def dashboard(self) -> Dashboard: ...


def create_app(
    *,
    store: Store | None = None,
    detector: Detector | None = None,
    image_root: Path | None = None,
) -> FastAPI:
    database = store or PostgresStore(os.environ.get("ROAD_DATABASE_URL", DEFAULT_DSN))
    image_directory = image_root or Path(os.environ.get("ROAD_IMAGE_DIR", "storage/images"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database.initialize()
        image_directory.mkdir(parents=True, exist_ok=True)
        app.state.detector = detector
        if detector is None:
            bundle = Path(os.environ.get("ROAD_MODEL_DIR", "artifacts"))
            if (bundle / "model.json").is_file():
                app.state.detector = YoloDetector(bundle, os.environ.get("ROAD_DEVICE", "cpu"))
            else:
                LOGGER.info("No model bundle at %s. Analysis remains unavailable.", bundle)
        yield

    app = FastAPI(title="RoadDetection-D&M API", lifespan=lifespan)

    @app.middleware("http")
    async def reject_oversized_request(request: Request, call_next):
        # Include a small allowance for multipart headers and location fields.
        max_body_bytes = MAX_UPLOAD_BYTES + 64 * 1024
        if request.method == "POST" and request.url.path.rstrip("/") == "/api/analyses":
            length = request.headers.get("content-length")
            if length and length.isdecimal() and int(length) > max_body_bytes:
                return JSONResponse(status_code=413, content={"detail": "Upload limit is 12 MiB"})
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Content-Disposition"],
    )

    @app.exception_handler(psycopg.OperationalError)
    async def database_unavailable(_request: Request, exc: psycopg.OperationalError):
        LOGGER.error("Database operation failed", exc_info=exc)
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    @app.get("/health")
    def health():
        database.ping()
        if app.state.detector is None:
            return JSONResponse(status_code=503, content={"status": "model_unavailable"})
        return {"status": "ready", "model_version": app.state.detector.model_version}

    def report(analysis_id: UUID) -> Analysis:
        analysis = database.get(analysis_id)
        if analysis is None:
            raise HTTPException(404, "Analysis not found")
        return analysis

    def image_path(analysis_id: UUID) -> Path:
        path = image_directory / f"{analysis_id}.jpg"
        if not path.is_file():
            LOGGER.error("Image file missing for analysis %s", analysis_id)
            raise HTTPException(500, "Stored image is unavailable")
        return path

    @app.post("/api/analyses", status_code=201)
    def submit(
        image: Annotated[UploadFile, File()],
        location_name: Annotated[str | None, Form(max_length=160)] = None,
        latitude: Annotated[float | None, Form(ge=-90, le=90)] = None,
        longitude: Annotated[float | None, Form(ge=-180, le=180)] = None,
    ) -> Analysis:
        if (latitude is None) != (longitude is None):
            raise HTTPException(422, "Provide both latitude and longitude")
        if image.size is not None and image.size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Upload limit is 12 MiB")
        payload = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Upload limit is 12 MiB")
        try:
            normalized = decode_image(payload)
        except (ImageTooLarge, Image.DecompressionBombError) as exc:
            raise HTTPException(413, "Images can contain up to 24 megapixels") from exc
        except (OSError, ValueError, SyntaxError) as exc:
            raise HTTPException(415, "Upload a valid JPEG, PNG, or WebP image") from exc

        active_detector = app.state.detector
        if active_detector is None:
            raise HTTPException(503, "The trained model has not been installed")
        try:
            detections = active_detector.predict(normalized)
        except Exception as exc:
            LOGGER.exception("Inference failed")
            raise HTTPException(500, "Image analysis failed") from exc

        name = (image.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        filename = "".join(character for character in name if character.isprintable())[:255]
        analysis = Analysis(
            id=uuid4(),
            created_at=datetime.now(timezone.utc),
            filename=filename or "road-image",
            width=normalized.width,
            height=normalized.height,
            location_name=(location_name or "").strip() or None,
            latitude=latitude,
            longitude=longitude,
            model_version=active_detector.model_version,
            detections=detections,
        )
        try:
            write_image(image_directory, analysis.id, normalized)
        except OSError as exc:
            LOGGER.exception("Could not write image for analysis %s", analysis.id)
            raise HTTPException(500, "Could not save the image") from exc
        # The image is visible before committing the report. Keep it if the
        # commit outcome is uncertain so a committed report can still load it.
        database.add(analysis)
        return analysis

    @app.get("/api/analyses")
    def analyses(
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> History:
        return database.history(limit, offset)

    @app.get("/api/analyses/{analysis_id}")
    def analysis(analysis_id: UUID) -> Analysis:
        return report(analysis_id)

    @app.get("/api/analyses/{analysis_id}/image")
    def image(analysis_id: UUID):
        report(analysis_id)
        return FileResponse(image_path(analysis_id), media_type="image/jpeg")

    @app.get("/api/analyses/{analysis_id}/annotated")
    def annotated(analysis_id: UUID):
        analysis = report(analysis_id)
        return Response(
            annotate_image(image_path(analysis_id), analysis.detections),
            media_type="image/jpeg",
            headers={"Content-Disposition": f'attachment; filename="{analysis_id}-annotated.jpg"'},
        )

    @app.get("/api/analyses/{analysis_id}/download")
    def download(analysis_id: UUID):
        return Response(
            report(analysis_id).model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{analysis_id}.json"'},
        )

    @app.get("/api/map")
    def map_reports() -> MapReports:
        return database.map_reports()

    @app.get("/api/dashboard")
    def dashboard() -> Dashboard:
        return database.dashboard()

    return app


app = create_app()
