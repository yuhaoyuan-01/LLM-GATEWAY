from collections.abc import Iterator
from contextlib import contextmanager
import threading
import time

import pymysql
from pymysql.cursors import DictCursor
from pydantic import BaseModel, Field, SecretStr


class MySQLSettings(BaseModel):
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=3306, ge=1, le=65535)
    user: str = Field(default="gateway", min_length=1)
    password: SecretStr = Field(...)
    database: str = Field(default="llm_gateway", min_length=1)
    pool_size: int = Field(default=10, ge=1)
    pool_timeout_seconds: float = Field(default=5.0, gt=0)
    pool_recycle_seconds: float = Field(default=1800.0, gt=0)
    connect_timeout_seconds: float = Field(default=5.0, gt=0)


class PoolTimeoutError(TimeoutError):
    pass


class MySQLConnectionPool:
    """Small thread-safe PyMySQL connection pool with reconnect and recycling."""

    def __init__(self, settings: MySQLSettings) -> None:
        self._settings = settings
        self._condition = threading.Condition()
        self._idle: list[tuple[pymysql.connections.Connection, float]] = []
        self._created = 0
        self._closed = False

    @property
    def settings(self) -> MySQLSettings:
        return self._settings

    @property
    def created_count(self) -> int:
        with self._condition:
            return self._created

    @property
    def idle_count(self) -> int:
        with self._condition:
            return len(self._idle)

    def _new_connection(self) -> pymysql.connections.Connection:
        return pymysql.connect(
            host=self._settings.host,
            port=self._settings.port,
            user=self._settings.user,
            password=self._settings.password.get_secret_value(),
            database=self._settings.database,
            charset="utf8mb4",
            cursorclass=DictCursor,
            autocommit=False,
            connect_timeout=self._settings.connect_timeout_seconds,
        )

    @staticmethod
    def _close_quietly(connection: pymysql.connections.Connection) -> None:
        try:
            connection.close()
        except Exception:
            pass

    def _acquire(self) -> pymysql.connections.Connection:
        deadline = time.monotonic() + self._settings.pool_timeout_seconds
        while True:
            create = False
            candidate: pymysql.connections.Connection | None = None
            with self._condition:
                if self._closed:
                    raise RuntimeError("MySQL connection pool is closed")
                now = time.monotonic()
                while self._idle:
                    connection, last_used = self._idle.pop()
                    if now - last_used >= self._settings.pool_recycle_seconds:
                        self._created -= 1
                        self._close_quietly(connection)
                        continue
                    candidate = connection
                    break
                if candidate is None:
                    if self._created < self._settings.pool_size:
                        self._created += 1
                        create = True
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise PoolTimeoutError(
                                "timed out waiting for a MySQL connection"
                            )
                        self._condition.wait(remaining)
                        continue
            if create:
                try:
                    return self._new_connection()
                except Exception:
                    with self._condition:
                        self._created -= 1
                        self._condition.notify()
                    raise
            try:
                candidate.ping(reconnect=True)
                return candidate
            except Exception:
                self._close_quietly(candidate)
                with self._condition:
                    self._created -= 1
                    self._condition.notify()

    def _release(self, connection: pymysql.connections.Connection) -> None:
        try:
            connection.rollback()
        except Exception:
            self._close_quietly(connection)
            with self._condition:
                self._created -= 1
                self._condition.notify()
            return

        close_connection = False
        with self._condition:
            if self._closed:
                self._created -= 1
                close_connection = True
            else:
                self._idle.append((connection, time.monotonic()))
                self._condition.notify()
        if close_connection:
            self._close_quietly(connection)

    @contextmanager
    def connection(self) -> Iterator[pymysql.connections.Connection]:
        connection = self._acquire()
        try:
            yield connection
        except Exception:
            try:
                connection.rollback()
            except Exception:
                pass
            raise
        finally:
            self._release(connection)

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            idle = self._idle
            self._idle = []
            self._created -= len(idle)
            self._condition.notify_all()
        for connection, _ in idle:
            self._close_quietly(connection)
