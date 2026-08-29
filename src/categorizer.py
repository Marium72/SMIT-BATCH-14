"""Expense categorization module for grocery and retail receipt items.

This module maps extracted line item names to standardized expense categories
using a transparent, high-performance rule-based keyword matching algorithm.
It requires zero network overhead and provides deterministic categorization.
"""

import re
from typing import Any, Dict, List

# Dictionary mapping standard expense categories to exhaustive keyword sets
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Fruits & Vegetables": [
        # Fresh fruits
        "apple", "banana", "orange", "lemon", "lime", "berry", "strawberry", "blueberry",
        "raspberry", "mango", "peach", "plum", "pear", "grape", "watermelon", "melon",
        # Fresh vegetables & herbs
        "avocado", "tomato", "potato", "onion", "garlic", "lettuce", "spinach", "kale",
        "broccoli", "carrot", "cucumber", "pepper", "mushroom", "celery", "zucchini",
        "cilantro", "parsley", "ginger", "cabbage", "salad", "produce"
    ],
    "Dairy": [
        # Milk and cheeses
        "milk", "cheese", "cheddar", "mozzarella", "parmesan", "ricotta", "paneer", "curd",
        # Dairy staples
        "yogurt", "yoghurt", "butter", "cream", "sour cream", "cottage cheese", "egg", "eggs",
        "ghee", "half & half", "margarine"
    ],
    "Meat": [
        # Poultry, beef, pork, and seafood
        "chicken", "beef", "pork", "steak", "bacon", "turkey", "salmon", "tuna", "shrimp",
        "sausage", "ham", "lamb", "fish", "meat", "patty", "drumstick", "breast",
        "ground beef", "ribs", "hot dog", "nuggets", "wings", "fillet", "tilapia",
        "crab", "lobster"
    ],
    "Bakery": [
        # Breads, pastries, and baked items
        "bread", "bagel", "croissant", "muffin", "roll", "rolls", "cake", "bun", "buns",
        "pastry", "tortilla", "pita", "toast", "donut", "doughnut", "baguette",
        "sourdough", "crust", "pancake", "waffle", "pie"
    ],
    "Snacks": [
        # Processed snacks, chips, and confectionery
        "chips", "cookie", "cookies", "chocolate", "popcorn", "candy", "cracker", "crackers",
        "nuts", "almond", "peanut", "cashew", "pretzel", "gummy", "snack", "bar", "granola",
        "doritos", "lays", "cheetos", "oreo", "wafer", "marshmallow"
    ],
    "Beverages": [
        # Hot drinks, soft drinks, juices, and alcohol
        "coffee", "tea", "juice", "soda", "water", "cola", "coke", "pepsi", "beer", "wine",
        "energy drink", "sprite", "fanta", "latte", "espresso", "smoothie", "seltzer",
        "tonic", "cider", "lemonade", "drink", "beverage"
    ],
    "Household": [
        # Cleaning supplies, paper products, and kitchen disposables
        "detergent", "soap", "towel", "paper towel", "tissue", "toilet paper", "napkin",
        "cleaner", "bleach", "sponge", "foil", "trash bag", "dish soap", "ziploc",
        "aluminum foil", "wrap", "battery", "light bulb", "wipes", "air freshener"
    ],
    "Personal Care": [
        # Hygiene, cosmetics, and over-the-counter health items
        "shampoo", "conditioner", "toothpaste", "toothbrush", "lotion", "medicine", "vitamin",
        "vitamins", "deodorant", "bandaid", "body wash", "face wash", "cream", "sunscreen",
        "razor", "floss", "tampon", "pad", "paracetamol", "aspirin", "advil", "tylenol"
    ],
}

DEFAULT_CATEGORY = "Other"


def categorize_item(item_name: str) -> str:
    """Categorize a single product name into an expense bucket using regex word boundaries.

    Args:
        item_name: Description or brand name of the purchased item.

    Returns:
        str: Assigned category name (or 'Other' if no keyword matches).
    """
    if not item_name or not isinstance(item_name, str):
        return DEFAULT_CATEGORY

    # Convert item name to lowercase for case-insensitive matching
    clean_name = item_name.lower().strip()

    # Iterate through category dictionaries and test for whole-word matches
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            # \b matches word boundaries to avoid false substring collisions
            pattern = rf"\b{re.escape(kw.lower())}\b"
            if re.search(pattern, clean_name):
                return category

    # Default fallback when no specific category pattern is recognized
    return DEFAULT_CATEGORY


def categorize_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assign expense categories to every item in a list of parsed receipt items.

    Args:
        items: List of item dictionaries (must contain a 'name' key).

    Returns:
        List[Dict[str, Any]]: New list of item dictionaries with updated 'category' keys.
    """
    categorized_list = []
    for item in items:
        # Create a shallow copy of the item dictionary to preserve original data
        item_copy = item.copy()
        item_copy["category"] = categorize_item(item.get("name", ""))
        categorized_list.append(item_copy)
    return categorized_list


def get_all_categories() -> List[str]:
    """Return a list of all active expense category names including the default category."""
    return list(CATEGORY_KEYWORDS.keys()) + [DEFAULT_CATEGORY]
