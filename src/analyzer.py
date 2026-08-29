"""Spending analysis module for calculating financial metrics and category breakdowns.

This module computes key performance indicators (KPIs) from structured receipt data:
- Total basket cost and item counts
- Category-level aggregates and percentage distributions
- Outlier / anomaly detection (unusually expensive items)
- Discretionary overspending alerts (excessive snacks / beverages)
"""

from typing import Any, Dict, List, Optional
import pandas as pd


def analyze_spending(
    items: List[Dict[str, Any]],
    receipt_total: Optional[float] = None
) -> Dict[str, Any]:
    """Perform statistical and categorical analysis on categorized receipt items.

    Calculates:
    - Overall expenditure
    - Total item count and unique product count
    - Spending per category with percentage breakdown
    - Top and bottom spending categories
    - High-cost single-item anomalies
    - Discretionary overspending alerts

    Args:
        items: List of categorized items with keys: 'name', 'quantity', 'price', 'category'.
        receipt_total: Optional explicit receipt total from parser.

    Returns:
        Dict[str, Any]: Comprehensive spending breakdown and analytics dictionary.
    """
    # Handle empty receipt input gracefully without throwing ZeroDivisionError
    if not items:
        return {
            "total_spending": receipt_total or 0.0,
            "calculated_items_total": 0.0,
            "total_items_count": 0,
            "unique_items_count": 0,
            "average_item_price": 0.0,
            "highest_priced_item": None,
            "category_summary": [],
            "highest_spending_category": None,
            "lowest_spending_category": None,
            "anomalies": [],
            "overspending_alerts": []
        }

    # 1. Base Financial Metrics
    calculated_items_total = round(sum(item["price"] for item in items), 2)
    # Prefer explicit receipt total if available and positive, otherwise use item sum
    total_spending = receipt_total if (receipt_total is not None and receipt_total > 0) else calculated_items_total

    # Guard against divide-by-zero if total is 0
    effective_total = total_spending if total_spending > 0 else calculated_items_total
    if effective_total == 0.0:
        effective_total = 1.0

    total_quantity = sum(item.get("quantity", 1) for item in items)
    unique_items_count = len(items)
    average_item_price = round(calculated_items_total / max(total_quantity, 1), 2)

    # 2. Identify highest single priced item
    highest_priced_item = max(items, key=lambda x: x["price"])

    # 3. Aggregate Spending & Item Counts by Category
    category_totals: Dict[str, float] = {}
    category_counts: Dict[str, int] = {}

    for item in items:
        cat = item.get("category", "Other")
        category_totals[cat] = category_totals.get(cat, 0.0) + item["price"]
        category_counts[cat] = category_counts.get(cat, 0) + item.get("quantity", 1)

    # 4. Build Structured Category Summary List with Percentages
    category_summary = []
    for cat, cat_total in category_totals.items():
        percentage = round((cat_total / effective_total) * 100, 1)
        category_summary.append({
            "category": cat,
            "total": round(cat_total, 2),
            "item_count": category_counts[cat],
            "percentage": percentage
        })

    # Sort categories descending by expenditure
    category_summary.sort(key=lambda x: x["total"], reverse=True)

    highest_spending_category = category_summary[0] if category_summary else None
    lowest_spending_category = category_summary[-1] if category_summary else None

    # 5. Detect Anomalies & Discretionary Spending Signals
    anomalies = []
    overspending_alerts = []

    # Check for single-item price outliers
    for item in items:
        # If one item takes up more than 35% of the total basket
        if effective_total > 0 and (item["price"] / effective_total) >= 0.35 and len(items) > 1:
            anomalies.append(
                f"High-cost item detected: '{item['name']}' (${item['price']:.2f}) represents "
                f"{round((item['price'] / effective_total) * 100, 1)}% of the total basket."
            )
        # If an item price is > 2.5x the average item price
        elif average_item_price > 0 and item["price"] >= (2.5 * average_item_price) and len(items) > 2:
            anomalies.append(
                f"Price outlier: '{item['name']}' (${item['price']:.2f}) is significantly higher "
                f"than the average item price (${average_item_price:.2f})."
            )

    # Check for excessive discretionary purchases (e.g. Snacks or Beverages > 25% of bill)
    for cat_data in category_summary:
        if cat_data["category"] in ["Snacks", "Beverages"] and cat_data["percentage"] > 25.0:
            overspending_alerts.append(
                f"High discretionary spending in '{cat_data['category']}': "
                f"{cat_data['percentage']}% (${cat_data['total']:.2f}) of total receipt."
            )

    return {
        "total_spending": round(total_spending, 2),
        "calculated_items_total": calculated_items_total,
        "total_items_count": total_quantity,
        "unique_items_count": unique_items_count,
        "average_item_price": average_item_price,
        "highest_priced_item": highest_priced_item,
        "category_summary": category_summary,
        "highest_spending_category": highest_spending_category,
        "lowest_spending_category": lowest_spending_category,
        "anomalies": anomalies,
        "overspending_alerts": overspending_alerts
    }


def to_category_dataframe(category_summary: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert category summary list to a Pandas DataFrame formatted for Plotly charts and tables.

    Args:
        category_summary: List of category summary dictionaries.

    Returns:
        pd.DataFrame: Formatted DataFrame with clean column headers.
    """
    if not category_summary:
        return pd.DataFrame(columns=["Category", "Total Spent ($)", "Items", "Percentage (%)"])

    df = pd.DataFrame(category_summary)
    df = df.rename(columns={
        "category": "Category",
        "total": "Total Spent ($)",
        "item_count": "Items",
        "percentage": "Percentage (%)"
    })
    return df
