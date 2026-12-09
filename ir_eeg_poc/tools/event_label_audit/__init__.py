"""Kiểm phiếu chấm độc lập; không huấn luyện hoặc mở video."""

from .audit import normalize_sheet, validate_sheet

__all__ = ["validate_sheet", "normalize_sheet"]
