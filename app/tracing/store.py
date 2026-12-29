from contextlib import closing
import sqlite3
import threading
from pathlib import Path

from app.tracing.models import RequestTrace

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_traces (
    request_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    logical_model TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_request_traces_tenant_model_created
    ON request_traces (tenant_id, logical_model, created_at);
CREATE INDEX IF NOT EXISTS idx_request_traces_created
    ON request_traces (created_at);
"""


class TraceStore:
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
                connection.commit()
            self._initialized = True

    def save(self, trace: RequestTrace) -> None:
        self._ensure_initialized()
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO request_traces (
                    request_id,
                    tenant_id,
                    logical_model,
                    created_at,
                    payload
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(request_id) DO UPDATE SET
                    tenant_id = excluded.tenant_id,
                    logical_model = excluded.logical_model,
                    created_at = excluded.created_at,
                    payload = excluded.payload
                """,
                (
                    trace.request_id,
                    trace.tenant_id,
                    trace.logical_model,
                    trace.created_at.isoformat(),
                    trace.model_dump_json(),
                ),
            )
            connection.commit()

    def get(self, request_id: str) -> RequestTrace | None:
        self._ensure_initialized()
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT payload
                FROM request_traces
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        return RequestTrace.model_validate_json(row["payload"])
