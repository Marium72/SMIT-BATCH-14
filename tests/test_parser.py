"""Unit tests for receipt parsing, line extraction, and OCR noise correction.

Validates:
- Regex price token cleaning and letter/digit confusion repairs
- Line-item parsing with and without quantity notations
- Extraction of dates and store names
- Summary values (subtotal, tax, grand total)
- Fallback total calculation when totals are omitted
"""

import pytest
from src.receipt_parser import (
    clean_ocr_price_str,
    extract_date,
    extract_line_item,
    extract_store_name,
    parse_receipt_text,
)


def test_clean_ocr_price_str():
    """Test OCR confusion repairs for characters inside price tokens."""
    # 'O'/'o' confused with '0'
    assert clean_ocr_price_str("1O.5O") == "10.50"
    # 'l' confused with '1'
    assert clean_ocr_price_str("$l2.99") == "12.99"
    # Trailing 'O'
    assert clean_ocr_price_str("4.9O") == "4.90"
    # Standard clean price
    assert clean_ocr_price_str("8.99") == "8.99"


def test_extract_line_item_standard():
    """Test extraction of a standard item name and trailing price."""
    line = "Organic Whole Milk 4.49"
    item = extract_line_item(line)
    assert item is not None
    assert item["name"] == "Organic Whole Milk"
    assert item["quantity"] == 1
    assert item["price"] == 4.49


def test_extract_line_item_with_quantity():
    """Test extraction of items with quantity prefixes (e.g. '2x')."""
    line = "2x Greek Yogurt $5.50"
    item = extract_line_item(line)
    assert item is not None
    assert item["quantity"] == 2
    assert "Greek Yogurt" in item["name"]
    assert item["price"] == 5.50


def test_extract_line_item_ignore_headers_and_totals():
    """Verify that summary lines and payment info are ignored from line-item lists."""
    assert extract_line_item("SUBTOTAL 45.00") is None
    assert extract_line_item("TAX 3.60") is None
    assert extract_line_item("TOTAL 48.60") is None
    assert extract_line_item("VISA CARD *4321") is None
    assert extract_line_item("THANK YOU VISIT AGAIN") is None


def test_extract_date():
    """Verify date parsing across different receipt formatting conventions."""
    # Slashed date format (MM/DD/YYYY)
    text1 = "Walmart Store #102 Date: 04/18/2026 Time: 14:32"
    assert extract_date(text1) == "04/18/2026"

    # ISO date format (YYYY-MM-DD)
    text2 = "PURCHASE DATE: 2026-11-05"
    assert extract_date(text2) == "2026-11-05"


def test_parse_receipt_text_full_flow():
    """Verify end-to-end multi-line text parsing into structured JSON."""
    ocr_sample = """
    TARGET SUPERSTORE
    123 Main Street
    Date: 05/12/2026
    
    Almond Milk 1 Gal $3.89
    2x Whole Grain Bread $6.00
    Fresh Avocado $1.50
    Dark Chocolate Bar $2.99
    
    SUBTOTAL 14.38
    TAX 1.15
    TOTAL 15.53
    """
    result = parse_receipt_text(ocr_sample)

    assert result["store_name"] is not None
    assert result["date"] == "05/12/2026"
    assert len(result["items"]) == 4
    assert result["subtotal"] == 14.38
    assert result["tax"] == 1.15
    assert result["total"] == 15.53


def test_parse_receipt_fallback_total():
    """Verify that the parser automatically calculates the total from items if omitted."""
    ocr_sample = """
    Grocery Corner
    Apples $3.00
    Bananas $2.00
    """
    result = parse_receipt_text(ocr_sample)
    assert len(result["items"]) == 2
    assert result["total"] == 5.00
