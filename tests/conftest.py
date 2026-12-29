import os

import pymysql
import pytest

_DEFAULTS = {
    "GATEWAY_MYSQL_HOST": "127.0.0.1",
    "GATEWAY_MYSQL_PORT": "3306",
    "GATEWAY_MYSQL_USER": "gateway",
    "GATEWAY_MYSQL_PASSWORD": "gateway-test-password",
    "GATEWAY_MYSQL_DATABASE": "llm_gateway_test",
}
for _key, _value in _DEFAULTS.items():
    os.environ.setdefault(_key, _value)

from app.core.config import load_gateway_settings  # noqa: E402
from app.storage import MySQLConnectionPool  # noqa: E402


@pytest.fixture(scope="session")
def mysql_settings():
    settings = load_gateway_settings().mysql
    if not settings.database.endswith("_test"):
        raise RuntimeError(
            "pytest truncates/drops tables; set GATEWAY_MYSQL_DATABASE to a "
            "dedicated *_test database"
        )
    return settings


@pytest.fixture(scope="session")
def mysql_pool(mysql_settings):
    pool = MySQLConnectionPool(mysql_settings)
    yield pool
    pool.close()


@pytest.fixture(autouse=True)
def reset_mysql_tables(mysql_settings):
    connection = pymysql.connect(
        host=mysql_settings.host,
        port=mysql_settings.port,
        user=mysql_settings.user,
        password=mysql_settings.password.get_secret_value(),
        database=mysql_settings.database,
        autocommit=True,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("DROP TABLE IF EXISTS request_traces")
            cursor.execute("DROP TABLE IF EXISTS usage_records")
    finally:
        connection.close()
    yield


@pytest.fixture
def mysql_query(mysql_pool):
    def query(sql: str, parameters=()):
        with mysql_pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, parameters)
                return cursor.fetchall()

    return query
