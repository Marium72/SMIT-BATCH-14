"""Unit tests for spending analytics and calculations.

Validates:
- Graceful handling of empty receipt item lists
- Correct KPI calculations for single-item receipts
- Multi-item spending totals, averages, category aggregates, and percentage distribution
- DataFrame transformation for plotting
"""

import pytest
from src.analyzer import analyze_spending, to_category_dataframe


def test_analyze_spending_empty():
    """Verify that analyzing an empty item list returns zeros without crashing."""
    res = analyze_spending([])
    assert res["total_spending"] == 0.0
    assert res["total_items_count"] == 0
    assert res["category_summary"] == []
    assert res["highest_spending_category"] is None


def test_analyze_spending_single_item():
    """Verify metrics calculation for a receipt with exactly one line item."""
    items = [
        {"name": "Ribeye Steak", "quantity": 1, "price": 25.00, "category": "Meat"}
    ]
    res = analyze_spending(items, receipt_total=25.00)

    assert res["total_spending"] == 25.00
    assert res["total_items_count"] == 1
    assert res["average_item_price"] == 25.00
    assert len(res["category_summary"]) == 1
    assert res["category_summary"][0]["category"] == "Meat"
    assert res["category_summary"][0]["percentage"] == 100.0
    assert res["highest_spending_category"]["category"] == "Meat"


def test_analyze_spending_multiple_items():
    """Verify calculations of totals, percentages, and category rankings across multiple items."""
    items = [
        {"name": "Apples", "quantity": 2, "price": 4.00, "category": "Fruits & Vegetables"},
        {"name": "Milk", "quantity": 1, "price": 4.00, "category": "Dairy"},
        {"name": "Chips", "quantity": 1, "price": 2.00, "category": "Snacks"},
    ]
    # Sum of items: 4.00 + 4.00 + 2.00 = 10.00
    res = analyze_spending(items)

    assert res["total_spending"] == 10.00
    assert res["total_items_count"] == 4  # 2 apples + 1 milk + 1 chip
    assert res["average_item_price"] == 2.50  # 10.00 / 4

    summary = res["category_summary"]
    # Check percentage distribution: Fruits (40%), Dairy (40%), Snacks (20%)
    cat_map = {c["category"]: c for c in summary}
    assert cat_map["Fruits & Vegetables"]["percentage"] == 40.0
    assert cat_map["Dairy"]["percentage"] == 40.0
    assert cat_map["Snacks"]["percentage"] == 20.0

    # Ensure all category percentages sum up to 100%
    total_pct = sum(c["percentage"] for c in summary)
    assert pytest.approx(total_pct, 0.1) == 100.0


def test_to_category_dataframe():
    """Verify conversion of summary dictionary to a formatted pandas DataFrame."""
    summary = [
        {"category": "Dairy", "total": 12.50, "item_count": 3, "percentage": 50.0},
        {"category": "Snacks", "total": 12.50, "item_count": 2, "percentage": 50.0},
    ]
    df = to_category_dataframe(summary)
    assert not df.empty
    assert "Category" in df.columns
    assert "Total Spent ($)" in df.columns
    assert len(df) == 2
