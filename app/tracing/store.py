from datetime import datetime, timezone
import json
import threading

from app.storage.mysql import MySQLConnectionPool
from app.tracing.models import RequestTrace

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_traces (
    request_id VARCHAR(128) NOT NULL PRIMARY KEY,
    tenant_id VARCHAR(128) NOT NULL,
    logical_model VARCHAR(128) NOT NULL,
    created_at DATETIME(6) NOT NULL,
    payload JSON NOT NULL,
    INDEX idx_request_traces_tenant_model_created
        (tenant_id, logical_model, created_at),
    INDEX idx_request_traces_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
"""


def _to_mysql_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


class TraceStore:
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
                connection.commit()
            self._initialized = True

    def save(self, trace: RequestTrace) -> None:
        self._ensure_initialized()
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO request_traces (
                        request_id,
                        tenant_id,
                        logical_model,
                        created_at,
                        payload
                    ) VALUES (%s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        tenant_id = VALUES(tenant_id),
                        logical_model = VALUES(logical_model),
                        created_at = VALUES(created_at),
                        payload = VALUES(payload)
                    """,
                    (
                        trace.request_id,
                        trace.tenant_id,
                        trace.logical_model,
                        _to_mysql_datetime(trace.created_at),
                        trace.model_dump_json(),
                    ),
                )
            connection.commit()

    def get(self, request_id: str) -> RequestTrace | None:
        self._ensure_initialized()
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT payload
                    FROM request_traces
                    WHERE request_id = %s
                    """,
                    (request_id,),
                )
                row = cursor.fetchone()
        if row is None:
            return None
        payload = row["payload"]
        if isinstance(payload, (bytes, bytearray)):
            payload = payload.decode("utf-8")
        if not isinstance(payload, str):
            payload = json.dumps(payload)
        return RequestTrace.model_validate_json(payload)
