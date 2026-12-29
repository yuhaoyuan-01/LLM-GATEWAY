from contextlib import closing
from datetime import datetime, timezone
import sqlite3
import threading
from pathlib import Path

from app.core.models import UsageRecord
from app.metering.models import MeteringSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_records (
    request_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    logical_model TEXT NOT NULL,
    provider TEXT NOT NULL,
    upstream_model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL,
    saved_cost_usd REAL,
    latency_ms REAL NOT NULL,
    routing_latency_ms REAL,
    ttft_ms REAL,
    cache_hit INTEGER NOT NULL CHECK (cache_hit IN (0, 1)),
    estimated INTEGER NOT NULL CHECK (estimated IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_records_tenant_model_created
    ON usage_records (tenant_id, logical_model, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_records_created
    ON usage_records (created_at);
"""

INSERT_SQL = """
INSERT INTO usage_records (
    request_id,
    tenant_id,
    logical_model,
    provider,
    upstream_model,
    input_tokens,
    output_tokens,
    cost_usd,
    saved_cost_usd,
    latency_ms,
    routing_latency_ms,
    ttft_ms,
    cache_hit,
    estimated,
    created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _format_timestamp(value: datetime) -> str:
    return _as_utc(value).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


class MeteringStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._initialized = False
        self._init_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            if self.db_path != ":memory:":
                Path(self.db_path).expanduser().resolve().parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )
            with closing(self._connect()) as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(SCHEMA)
                columns = {
                    row[1]
                    for row in connection.execute(
                        "PRAGMA table_info(usage_records)"
                    )
                }
                if "saved_cost_usd" not in columns:
                    connection.execute(
                        "ALTER TABLE usage_records ADD COLUMN saved_cost_usd REAL"
                    )
                if "routing_latency_ms" not in columns:
                    connection.execute(
                        "ALTER TABLE usage_records ADD COLUMN routing_latency_ms REAL"
                    )
                connection.commit()
            self._initialized = True

    def insert(self, record: UsageRecord) -> None:
        self._ensure_initialized()
        with closing(self._connect()) as connection:
            connection.execute(
                INSERT_SQL,
                (
                    record.request_id,
                    record.tenant_id,
                    record.logical_model,
                    record.provider,
                    record.upstream_model,
                    record.input_tokens,
                    record.output_tokens,
                    record.cost_usd,
                    record.saved_cost_usd,
                    record.latency_ms,
                    record.routing_latency_ms,
                    record.ttft_ms,
                    int(record.cache_hit),
                    int(record.estimated),
                    _format_timestamp(record.created_at),
                ),
            )
            connection.commit()

    def latency_samples(self) -> list[tuple[str, str, float]]:
        self._ensure_initialized()
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT provider, upstream_model, latency_ms
                FROM usage_records
                WHERE cache_hit = 0
                ORDER BY created_at, rowid
                """
            ).fetchall()
        return [
            (str(row["provider"]), str(row["upstream_model"]), float(row["latency_ms"]))
            for row in rows
        ]

    def summary(
        self,
        *,
        tenant_id: str | None = None,
        logical_model: str | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
    ) -> MeteringSummary:
        self._ensure_initialized()
        clauses: list[str] = []
        parameters: list[object] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            parameters.append(tenant_id)
        if logical_model is not None:
            clauses.append("logical_model = ?")
            parameters.append(logical_model)
        if from_time is not None:
            clauses.append("created_at >= ?")
            parameters.append(_format_timestamp(from_time))
        if to_time is not None:
            clauses.append("created_at <= ?")
            parameters.append(_format_timestamp(to_time))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT
                COUNT(*) AS total_requests,
                COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                SUM(cost_usd) AS total_cost_usd,
                COUNT(cost_usd) AS priced_requests,
                COALESCE(
                    SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END),
                    0
                ) AS cache_hit_count
            FROM usage_records
            {where}
        """
        with closing(self._connect()) as connection:
            row = connection.execute(query, parameters).fetchone()

        total_requests = int(row["total_requests"])
        if total_requests == 0:
            total_cost_usd: float | None = 0.0
        elif int(row["priced_requests"]) < total_requests:
            total_cost_usd = None
        else:
            total_cost_usd = float(row["total_cost_usd"] or 0.0)

        return MeteringSummary(
            total_requests=total_requests,
            total_input_tokens=int(row["total_input_tokens"]),
            total_output_tokens=int(row["total_output_tokens"]),
            total_cost_usd=total_cost_usd,
            cache_hit_count=int(row["cache_hit_count"]),
        )
