"""Public package for the BadCarrier reproducibility artifact."""

from .common import count_words
from .text import build_badcarrier_document, generate_badcarrier_text

__all__ = [
    "build_badcarrier_document",
    "count_words",
    "generate_badcarrier_text",
]

__version__ = "1.0.0"
