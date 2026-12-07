"""Bỏ dấu tiếng Việt, giống hệt hàm fold của db/load_data.py (cột companies.search_text)."""

from __future__ import annotations

import unicodedata


def fold(text: str) -> str:
    """Viết thường, bỏ dấu (đ -> d), gộp khoảng trắng: "Hòa Phát" -> "hoa phat"."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(text.lower().split())
