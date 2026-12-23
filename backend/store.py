from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.schemas import LABELS, Analysis, CategoryCount, Dashboard, History, MapReports


class PostgresStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def _connect(self):
        return psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row)

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id uuid PRIMARY KEY,
                    created_at timestamptz NOT NULL,
                    filename text NOT NULL,
                    width integer NOT NULL CHECK (width > 0),
                    height integer NOT NULL CHECK (height > 0),
                    location_name text,
                    latitude double precision,
                    longitude double precision,
                    model_version text NOT NULL,
                    detections jsonb NOT NULL CHECK (jsonb_typeof(detections) = 'array'),
                    CHECK ((latitude IS NULL) = (longitude IS NULL)),
                    CHECK (latitude BETWEEN -90 AND 90),
                    CHECK (longitude BETWEEN -180 AND 180)
                )
                """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS analyses_history_idx
                ON analyses (created_at DESC, id DESC)
                """)

    def ping(self) -> None:
        with self._connect() as connection:
            connection.execute("SELECT 1")

    def add(self, analysis: Analysis) -> None:
        fields = analysis.model_dump()
        fields["detections"] = Jsonb(analysis.model_dump(mode="json")["detections"])
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO analyses
                  (id, created_at, filename, width, height, location_name,
                   latitude, longitude, model_version, detections)
                VALUES
                  (%(id)s, %(created_at)s, %(filename)s, %(width)s, %(height)s,
                   %(location_name)s, %(latitude)s, %(longitude)s,
                   %(model_version)s, %(detections)s)
                """, fields)

    def get(self, analysis_id: UUID) -> Analysis | None:
        with self._connect() as connection:
            result = connection.execute(
                "SELECT * FROM analyses WHERE id = %s", (analysis_id,)
            ).fetchone()
        return Analysis.model_validate(result) if result is not None else None

    def history(self, limit: int, offset: int) -> History:
        with self._connect() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            total = connection.execute("SELECT count(*) AS total FROM analyses").fetchone()
            rows = connection.execute("""
                SELECT * FROM analyses ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s
                """, (limit, offset)).fetchall()
        return History(total=total["total"], items=rows)

    def map_reports(self) -> MapReports:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT * FROM analyses WHERE latitude IS NOT NULL
                AND jsonb_array_length(detections) > 0 ORDER BY created_at DESC, id DESC
                """).fetchall()
        return MapReports(items=rows)

    def dashboard(self) -> Dashboard:
        with self._connect() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            totals = connection.execute("""
                SELECT count(*) AS total_images,
                       count(*) FILTER (
                           WHERE latitude IS NOT NULL AND jsonb_array_length(detections) > 0
                       ) AS geotagged_reports
                FROM analyses
                """).fetchone()
            confidence = connection.execute("""
                SELECT avg(d.confidence) AS mean, min(d.confidence) AS min,
                       max(d.confidence) AS max, count(*) AS count
                FROM analyses
                CROSS JOIN LATERAL jsonb_to_recordset(detections) AS d(confidence double precision)
                """).fetchone()
            categories = connection.execute("""
                SELECT d.code, count(*) AS count
                FROM analyses CROSS JOIN LATERAL jsonb_to_recordset(detections) AS d(code text)
                GROUP BY d.code
                """).fetchall()
            recent = connection.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC, id DESC LIMIT 5"
            ).fetchall()
        counts = {row["code"]: row["count"] for row in categories}
        return Dashboard(
            **totals,
            total_defects=confidence["count"],
            confidence=confidence,
            category_distribution=[
                CategoryCount(code=code, label=label, count=counts.get(code, 0))
                for code, label in LABELS.items()
            ],
            recent_submissions=recent,
        )
