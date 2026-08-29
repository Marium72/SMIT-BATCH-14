"""AI-Powered Receipt Analyzer Package.

This package provides an end-to-end receipt extraction, analytical,
and Groq LLM-powered financial advice pipeline.
"""

from .image_processor import preprocess_receipt
from .ocr_engine import extract_text, is_groq_vision_available
from .receipt_parser import parse_receipt_text
from .categorizer import categorize_item, categorize_items
from .analyzer import analyze_spending
from .llm_advisor import generate_financial_advice

__all__ = [
    "preprocess_receipt",
    "extract_text",
    "is_groq_vision_available",
    "parse_receipt_text",
    "categorize_item",
    "categorize_items",
    "analyze_spending",
    "generate_financial_advice",
]
