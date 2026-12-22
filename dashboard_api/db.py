"""Read-only DuckDB Parquet query execution and strict column-schema validator."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from dashboard_api.schemas import TableSchemaSpec


class ParquetSchemaMismatchError(RuntimeError):
    """Raised when a Parquet file lacks required columns expected by the API."""

    def __init__(
        self,
        *,
        table_name: str,
        file_path: Path,
        missing_columns: list[str],
        expected_required: tuple[str, ...],
        actual_columns: list[str],
    ) -> None:
        self.table_name = table_name
        self.file_path = str(file_path)
        self.missing_columns = missing_columns
        self.expected_required = list(expected_required)
        self.actual_columns = actual_columns
        super().__init__(
            f"Parquet schema mismatch for table {table_name!r} ({file_path}): "
            f"missing required columns {missing_columns}. "
            f"Expected required={list(expected_required)}, actual={actual_columns}."
        )


def resolve_parquet_target(path: Path) -> str | None:
    """Return a DuckDB-readable Parquet path or Hive glob string, or ``None`` if absent."""
    if not path.exists():
        return None
    if path.is_file():
        return str(path)
    if path.is_dir():
        parquet_files = sorted(path.rglob("*.parquet"))
        if not parquet_files:
            return None
        return str(path / "**" / "*.parquet")
    return None


_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|COPY|ATTACH|DETACH|EXPORT|IMPORT|"
    r"TRUNCATE|REPLACE|MERGE|PRAGMA|VACUUM|CALL|INSTALL|LOAD)\b",
    re.IGNORECASE,
)
_ALLOWED_SQL_PREFIX_RE = re.compile(r"^\s*(SELECT|WITH|DESCRIBE)\b", re.IGNORECASE)


def assert_readonly_sql(sql: str) -> None:
    """Enforce strictly read-only single-statement DuckDB SQL queries."""
    stripped = sql.strip()
    if not _ALLOWED_SQL_PREFIX_RE.match(stripped):
        raise PermissionError(
            "Non-read-only SQL rejected (must start with SELECT/WITH/DESCRIBE): "
            f"{stripped[:80]!r}"
        )
    if ";" in stripped.rstrip(";"):
        raise PermissionError("Multi-statement SQL rejected by read-only dashboard guard.")
    if _FORBIDDEN_SQL_RE.search(stripped):
        raise PermissionError(
            f"Forbidden SQL keyword rejected by read-only dashboard guard: {stripped[:80]!r}"
        )


def _open_readonly_duckdb() -> duckdb.DuckDBPyConnection:
    # DuckDB does not support ``read_only=True`` on ``:memory:``; read-only enforcement
    # is guaranteed by ``assert_readonly_sql`` plus never opening a persistent DB file.
    return duckdb.connect(database=":memory:", read_only=False)


def _sanitize_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Decimal):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def inspect_parquet_columns(path: Path) -> list[str]:
    """Read Parquet column names directly via DuckDB metadata inspection."""
    target = resolve_parquet_target(path)
    if target is None:
        raise FileNotFoundError(f"Parquet source does not exist: {path}")
    use_hive = path.is_dir()
    con = _open_readonly_duckdb()
    try:
        if use_hive:
            rows = con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?, hive_partitioning=true)",
                [target],
            ).fetchall()
        else:
            rows = con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)",
                [target],
            ).fetchall()
    finally:
        con.close()
    return [str(r[0]) for r in rows]


def validate_parquet_schema(
    path: Path,
    spec: TableSchemaSpec,
) -> tuple[list[str], list[str]]:
    """Validate required columns exist; return ``(actual_columns, missing_optional_columns)``."""
    actual = inspect_parquet_columns(path)
    actual_set = set(actual)
    missing_req = [col for col in spec.required_columns if col not in actual_set]
    if missing_req:
        raise ParquetSchemaMismatchError(
            table_name=spec.name,
            file_path=path,
            missing_columns=missing_req,
            expected_required=spec.required_columns,
            actual_columns=actual,
        )
    missing_opt = [col for col in spec.optional_columns if col not in actual_set]
    return actual, missing_opt


def query_parquet_dicts(
    sql: str,
    params: list[Any],
) -> list[dict[str, Any]]:
    """Execute a read-only parameterized DuckDB query and return JSON-safe dict rows."""
    assert_readonly_sql(sql)
    con = _open_readonly_duckdb()
    try:
        cursor = con.execute(sql, params)
        desc = cursor.description
        if desc is None:
            return []
        col_names = [str(col[0]) for col in desc]
        raw_rows = cursor.fetchall()
    finally:
        con.close()
    return [
        {col_names[idx]: _sanitize_scalar(val) for idx, val in enumerate(row)}
        for row in raw_rows
    ]
