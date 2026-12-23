"""Lỗi API dạng thống nhất: {"detail": {"code": ..., "message": ...}}."""

from __future__ import annotations

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        """Lỗi API gồm mã HTTP, mã lỗi và thông báo."""
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after


def api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
    """Trả lỗi API theo một dạng JSON thống nhất."""
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return JSONResponse({"detail": {"code": exc.code, "message": exc.message}}, status_code=exc.status,
                        headers=headers)


def _vi_message(err: dict) -> str:
    """Dịch lỗi tham số sang tiếng Việt."""
    kind, ctx = err.get("type", ""), err.get("ctx") or {}
    if kind == "missing":
        return "thiếu tham số bắt buộc"
    if kind in ("int_parsing", "int_from_float", "int_type"):
        return "phải là số nguyên"
    if kind in ("float_parsing", "float_type"):
        return "phải là số"
    if kind in ("bool_parsing", "bool_type"):
        return "phải là true hoặc false"
    if kind.startswith("date") or kind.startswith("datetime"):
        return "phải là ngày dạng YYYY-MM-DD"
    if kind in ("greater_than_equal", "greater_than"):
        return f"phải {'>=' if kind.endswith('equal') else '>'} {ctx.get('ge', ctx.get('gt'))}"
    if kind in ("less_than_equal", "less_than"):
        return f"phải {'<=' if kind.endswith('equal') else '<'} {ctx.get('le', ctx.get('lt'))}"
    if kind == "string_too_long":
        return f"tối đa {ctx.get('max_length')} ký tự"
    if kind == "string_too_short":
        return f"tối thiểu {ctx.get('min_length')} ký tự"
    if kind == "string_pattern_mismatch":
        return "sai định dạng"
    if kind in ("literal_error", "enum"):
        return "phải là một trong: " + str(ctx.get("expected", "")).replace(" or ", ", ")
    return str(err.get("msg"))


def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Trả lỗi 422 khi tham số sai."""
    parts = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err.get("loc", []) if p not in ("query", "path"))
        message = _vi_message(err)
        parts.append(f"{where}: {message}" if where else message)
    return JSONResponse({"detail": {"code": "invalid_params", "message": "; ".join(parts)}}, status_code=422)
