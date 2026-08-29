"""Unit tests for expense categorization.

Validates:
- Correct mapping of diverse product descriptions to standard categories
- Fallback assignment for unknown/unmatched items ('Other')
- Batch categorization on lists of item dictionaries
"""

import pytest
from src.categorizer import categorize_item, categorize_items


def test_categorize_individual_items():
    """Verify that keyword matching accurately classifies diverse grocery items."""
    # Produce
    assert categorize_item("Organic Bananas 2lb") == "Fruits & Vegetables"
    assert categorize_item("Fresh Strawberries") == "Fruits & Vegetables"

    # Dairy
    assert categorize_item("Whole Milk 1 Gallon") == "Dairy"
    assert categorize_item("Cheddar Cheese Block") == "Dairy"

    # Meat
    assert categorize_item("Chicken Breast Fillets") == "Meat"
    assert categorize_item("Ground Beef 80/20") == "Meat"

    # Bakery
    assert categorize_item("Whole Wheat Bread") == "Bakery"
    assert categorize_item("Croissant 4pk") == "Bakery"

    # Snacks
    assert categorize_item("Potato Chips BBQ") == "Snacks"
    assert categorize_item("Dark Chocolate Cookies") == "Snacks"

    # Beverages
    assert categorize_item("Cold Brew Coffee 32oz") == "Beverages"
    assert categorize_item("Orange Juice No Pulp") == "Beverages"

    # Household
    assert categorize_item("Dishwashing Liquid Soap") == "Household"
    assert categorize_item("Paper Towels 6ct") == "Household"

    # Personal Care
    assert categorize_item("Mint Toothpaste") == "Personal Care"
    assert categorize_item("Shampoo & Conditioner") == "Personal Care"


def test_categorize_unknown_fallback():
    """Verify that unrecognizable or empty item descriptions safely default to 'Other'."""
    assert categorize_item("Unknown Mystery Item #99") == "Other"
    assert categorize_item("") == "Other"


def test_categorize_items_batch():
    """Verify batch categorization on a list of item dictionaries."""
    sample_items = [
        {"name": "Greek Yogurt", "quantity": 1, "price": 4.50},
        {"name": "Almonds Roasted", "quantity": 1, "price": 6.99},
        {"name": "Random Gadget", "quantity": 1, "price": 12.00},
    ]

    categorized = categorize_items(sample_items)
    assert len(categorized) == 3
    assert categorized[0]["category"] == "Dairy"
    assert categorized[1]["category"] == "Snacks"
    assert categorized[2]["category"] == "Other"
