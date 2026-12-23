from io import BytesIO
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.images import MAX_UPLOAD_BYTES
from backend.schemas import Detection, History, MapReports


class MemoryStore:
    def __init__(self):
        self.records = {}

    def initialize(self):
        pass

    def ping(self):
        pass

    def add(self, analysis):
        self.records[analysis.id] = analysis

    def get(self, analysis_id):
        return self.records.get(analysis_id)

    def history(self, limit, offset):
        return History(
            items=list(reversed(self.records.values()))[offset:offset + limit],
            total=len(self.records),
        )

    def map_reports(self):
        return MapReports(items=[
            record for record in self.records.values()
            if record.latitude is not None and record.detections
        ])


class FixtureDetector:
    model_version = "test-fixture-only"

    def predict(self, image):
        if image.getpixel((0, 0)) == (255, 255, 255):
            return []
        return [Detection(code="D40", label="Pothole", confidence=0.8, box=(4, 5, 12, 13))]


def fixture_image(color="black", rotate=False):
    image = Image.new("RGB", (32, 24), color)
    payload = BytesIO()
    if rotate:
        exif = image.getexif()
        exif[274] = 6
        image.save(payload, format="JPEG", exif=exif)
    else:
        image.save(payload, format="PNG")
    return payload.getvalue()


def upload(client, payload=None, location=None):
    return client.post(
        "/api/analyses",
        files={"image": ("road.png", fixture_image() if payload is None else payload, "image/png")},
        data=location,
    )


@pytest.fixture
def app_client(tmp_path):
    store = MemoryStore()
    with TestClient(create_app(store=store, detector=FixtureDetector(), image_root=tmp_path)) as client:
        yield client, store


def test_report_history_image_and_download(app_client):
    client, _ = app_client
    response = upload(
        client, payload=fixture_image(rotate=True),
        location={"location_name": "University Road", "latitude": "0", "longitude": "67.01"},
    )
    assert response.status_code == 201
    report = response.json()
    assert (report["width"], report["height"]) == (24, 32)
    assert report["latitude"] == 0
    assert report["detections"] == [
        {"code": "D40", "label": "Pothole", "confidence": 0.8, "box": [4, 5, 12, 13]},
    ]
    url = f"/api/analyses/{report['id']}"
    assert client.get(url).json() == report
    assert client.get("/api/analyses").json() == {"total": 1, "items": [report]}
    assert client.get("/api/map").json() == {"items": [report]}
    download = client.get(f"{url}/download")
    assert download.headers["content-disposition"].startswith("attachment;")
    assert download.json() == report
    image = client.get(f"{url}/image")
    annotated = client.get(f"{url}/annotated")
    assert image.headers["content-type"] == "image/jpeg"
    assert annotated.headers["content-type"] == "image/jpeg"
    assert annotated.content != image.content
    with Image.open(BytesIO(image.content)) as normalized:
        assert normalized.getexif().get(274) is None
    assert client.get(f"/api/analyses/{uuid4()}").status_code == 404


def test_no_damage_and_missing_location(app_client):
    client, _ = app_client
    no_damage = upload(
        client, payload=fixture_image("white"),
        location={"latitude": "24.9", "longitude": "67.01"},
    ).json()
    no_location = upload(client).json()
    assert no_damage["detections"] == []
    assert no_location["latitude"] is None
    assert client.get("/api/map").json() == {"items": []}
    assert client.get("/api/analyses", params={"limit": 1}).json() == {
        "total": 2, "items": [no_location],
    }


def test_bad_requests_leave_no_report(app_client, monkeypatch):
    def third_party_decoder(*args, **kwargs):
        raise ModuleNotFoundError("Optional image decoder unavailable")

    monkeypatch.setattr(Image, "open", third_party_decoder)
    client, store = app_client
    assert upload(client, payload=b"not an image").status_code == 415
    assert upload(client, payload=b"x" * (MAX_UPLOAD_BYTES + 1)).status_code == 413
    assert upload(client, location={"latitude": "24.8"}).status_code == 422
    assert upload(client, location={"latitude": "24.8", "longitude": "181"}).status_code == 422
    assert not store.records


def test_real_model_is_required_for_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("ROAD_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(create_app(store=MemoryStore(), image_root=tmp_path)) as client:
        assert client.get("/health").status_code == 503
        assert upload(client).status_code == 503
        assert client.get("/api/analyses").json() == {"total": 0, "items": []}


def test_postgres_storage_and_analytics_across_app_restarts(tmp_path, monkeypatch):
    import os

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    from backend.store import PostgresStore

    dsn = os.environ.get("ROAD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set ROAD_TEST_DATABASE_URL to test against PostgreSQL")
    schema = f"road_test_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        store = PostgresStore(make_conninfo(dsn, options=f"-csearch_path={schema}"))
        monkeypatch.setenv("ROAD_MODEL_DIR", str(tmp_path / "missing"))
        try:
            with TestClient(create_app(
                store=store, detector=FixtureDetector(), image_root=tmp_path,
            )) as client:
                empty = client.get("/api/dashboard").json()
                assert empty["confidence"] == {"count": 0, "mean": None, "min": None, "max": None}
                located = upload(client, location={"latitude": "0", "longitude": "0"}).json()
                unlocated = upload(client).json()
                zero = upload(
                    client, payload=fixture_image("white"),
                    location={"latitude": "1", "longitude": "1"},
                ).json()

            with TestClient(create_app(
                store=store, detector=FixtureDetector(), image_root=tmp_path,
            )) as client:
                assert client.get("/api/map").json() == {"items": [located]}
                assert client.get("/api/analyses").json() == {
                    "total": 3, "items": [zero, unlocated, located],
                }
                stats = client.get("/api/dashboard").json()
                assert stats["total_images"] == 3
                assert stats["total_defects"] == 2
                assert stats["geotagged_reports"] == 1
                assert {row["code"]: row["count"] for row in stats["category_distribution"]} == {
                    "D00": 0, "D10": 0, "D20": 0, "D40": 2,
                }
                assert stats["confidence"] == {"count": 2, "mean": 0.8, "min": 0.8, "max": 0.8}
                assert client.get(f"/api/analyses/{located['id']}/image").status_code == 200
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
