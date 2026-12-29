from datetime import datetime, timezone
import threading

from app.core.models import UsageRecord
from app.metering.models import MeteringSummary
from app.storage.mysql import MySQLConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_records (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    request_id VARCHAR(128) NOT NULL,
    tenant_id VARCHAR(128) NOT NULL,
    logical_model VARCHAR(128) NOT NULL,
    provider VARCHAR(128) NOT NULL,
    upstream_model VARCHAR(128) NOT NULL,
    input_tokens INT UNSIGNED NOT NULL,
    output_tokens INT UNSIGNED NOT NULL,
    cost_usd DECIMAL(20, 12) NULL,
    saved_cost_usd DECIMAL(20, 12) NULL,
    latency_ms DOUBLE NOT NULL,
    routing_latency_ms DOUBLE NULL,
    ttft_ms DOUBLE NULL,
    cache_hit TINYINT(1) NOT NULL,
    estimated TINYINT(1) NOT NULL,
    created_at DATETIME(6) NOT NULL,
    INDEX idx_usage_records_tenant_model_created
        (tenant_id, logical_model, created_at),
    INDEX idx_usage_records_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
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
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _to_mysql_datetime(value: datetime) -> datetime:
    # MySQL DATETIME has no timezone; store the UTC wall clock explicitly.
    return _as_utc(value).replace(tzinfo=None)


class MeteringStore:
    def __init__(self, pool: MySQLConnectionPool) -> None:
        self._pool = pool
        self._initialized = False
        self._init_lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            with self._pool.connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(SCHEMA)
                    cursor.execute(
                        """
                        SELECT COLUMN_NAME
                        FROM information_schema.COLUMNS
                        WHERE TABLE_SCHEMA = DATABASE()
                          AND TABLE_NAME = 'usage_records'
                        """
                    )
                    columns = {
                        str(row["COLUMN_NAME"]) for row in cursor.fetchall()
                    }
                    if "saved_cost_usd" not in columns:
                        cursor.execute(
                            "ALTER TABLE usage_records ADD COLUMN "
                            "saved_cost_usd DECIMAL(20, 12) NULL AFTER cost_usd"
                        )
                    if "routing_latency_ms" not in columns:
                        cursor.execute(
                            "ALTER TABLE usage_records ADD COLUMN "
                            "routing_latency_ms DOUBLE NULL AFTER latency_ms"
                        )
                connection.commit()
            self._initialized = True

    def insert(self, record: UsageRecord) -> None:
        self._ensure_initialized()
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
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
                        _to_mysql_datetime(record.created_at),
                    ),
                )
            connection.commit()

    def latency_samples(self) -> list[tuple[str, str, float]]:
        self._ensure_initialized()
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT provider, upstream_model, latency_ms
                    FROM usage_records
                    WHERE cache_hit = 0
                    ORDER BY created_at, id
                    """
                )
                rows = cursor.fetchall()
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
            clauses.append("tenant_id = %s")
            parameters.append(tenant_id)
        if logical_model is not None:
            clauses.append("logical_model = %s")
            parameters.append(logical_model)
        if from_time is not None:
            clauses.append("created_at >= %s")
            parameters.append(_to_mysql_datetime(from_time))
        if to_time is not None:
            clauses.append("created_at <= %s")
            parameters.append(_to_mysql_datetime(to_time))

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
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, parameters)
                row = cursor.fetchone()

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
