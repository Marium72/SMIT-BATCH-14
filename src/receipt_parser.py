"""Receipt text parser to convert unstructured OCR text into clean structured data.

This module analyzes line-by-line receipt text and extracts structured information:
- Individual line items (Description, Quantity, Line Price)
- Metadata (Store / Merchant Name, Date of Transaction)
- Financial Summary (Subtotal, Tax, Final Total)
- Self-reconciliation and fallback calculations for missing values
"""

import re
from typing import Any, Dict, List, Optional
from .utils import safe_float, safe_int


# Keyword dictionaries used to classify special receipt lines
SUBTOTAL_KEYWORDS = ["subtotal", "sub-total", "sub total", "net amount"]
TAX_KEYWORDS = ["tax", "vat", "gst", "hst", "sales tax", "tax amount"]
TOTAL_KEYWORDS = ["total", "balance due", "amount due", "grand total", "total due", "total amount"]
IGNORE_LINE_KEYWORDS = [
    "thank you", "visit again", "tel:", "phone", "cashier", "receipt", "welcome",
    "visa", "mastercard", "amex", "card #", "approval", "auth", "change due",
    "cash", "terminal", "merchant", "customer copy", "invoice"
]


def clean_ocr_price_str(price_str: str) -> str:
    """Correct common OCR letter/digit confusion artifacts within numerical strings.

    Common OCR substitutions:
    - Letter 'O' or 'o' scanned instead of digit '0' (e.g. "1O.5O" -> "10.50")
    - Letter 'l', 'I', or '|' scanned instead of digit '1' (e.g. "$l2.99" -> "12.99")
    - Strange currency prefixes

    Args:
        price_str: Raw price token from OCR text.

    Returns:
        str: Cleaned numeric string ready for float conversion.
    """
    cleaned = price_str.strip()

    # Rule 1: Replace 'O'/'o' that are inside or beside digits with '0'
    cleaned = re.sub(r"(?<=\d)[Oo](?=\d)|(?<=\d)[Oo]$|^[Oo](?=\d)", "0", cleaned)

    # Rule 2: Replace 'l', 'I', '|' adjacent to digits with '1'
    cleaned = re.sub(r"(?<=\d)[lI\|](?=\d)|(?<=\d)[lI\|]$|^[lI\|](?=\d)", "1", cleaned)

    # Rule 3: Strip leading non-digit characters (e.g. currency symbols "$", "Rs.", "€")
    cleaned = re.sub(r"^[^\d\-]+", "", cleaned)

    return cleaned


def extract_date(text: str) -> Optional[str]:
    """Extract receipt transaction date using regex date format matching.

    Supports:
    - MM/DD/YYYY or DD/MM/YYYY (e.g. 04/18/2026, 18-04-2026)
    - YYYY-MM-DD (e.g. 2026-04-18)
    - Named month formats (e.g. Apr 18, 2026 or April 18, 2026)

    Args:
        text: Entire OCR text block.

    Returns:
        Optional[str]: Extracted date string, or None if not found.
    """
    date_patterns = [
        # Match standard slashed/dashed dates: MM/DD/YY, MM/DD/YYYY, DD.MM.YYYY
        r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b",
        # Match ISO format: YYYY-MM-DD
        r"\b(\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})\b",
        # Match named month: e.g. "Aug 20, 2026"
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
    ]
    for pattern in date_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    return None


def extract_store_name(lines: List[str]) -> Optional[str]:
    """Identify the store/merchant brand name from the top 5 header lines of the receipt.

    Args:
        lines: List of raw text lines.

    Returns:
        Optional[str]: Cleaned store name, or None if unrecognized.
    """
    # Scan the first 5 lines of the receipt (where merchant headers usually appear)
    for line in lines[:5]:
        cleaned = line.strip()

        # Skip line if too short, or if it is a pure number, or contains phone/tax IDs
        if len(cleaned) < 3 or re.search(r"^\d+$", cleaned) or re.search(r"tel|phone|\d{3}-\d{3}", cleaned, re.I):
            continue

        # Look for at least 3 consecutive letters representing a brand name
        if re.search(r"[a-zA-Z]{3,}", cleaned):
            # Clean punctuation noise from the store name
            return re.sub(r"[^\w\s\.\&\-']", "", cleaned).strip()

    return None


def extract_line_item(line: str) -> Optional[Dict[str, Any]]:
    """Parse a single text line into an item record with name, quantity, and price.

    Supports diverse receipt formats:
    - Standard item & price: 'Organic Whole Milk 4.50'
    - Quantity prefix: '2x Greek Yogurt 5.50'
    - Unit rate notation: 'Avocados 3 @ 1.50 4.50'
    - Dot/dash fillers: 'Whole Wheat Bread ...... $3.25'

    Args:
        line: Single text line from OCR.

    Returns:
        Optional[Dict[str, Any]]: Dict with 'name', 'quantity', 'price' or None if not an item.
    """
    raw_line = line.strip()
    if not raw_line or len(raw_line) < 3:
        return None

    lower_line = raw_line.lower()

    # Skip lines that correspond to receipt totals, tax, footer notes, or payment info
    for kw in SUBTOTAL_KEYWORDS + TAX_KEYWORDS + TOTAL_KEYWORDS + IGNORE_LINE_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", lower_line):
            return None

    # Regex: Look for a price at the end of the line
    # Matches optional currency symbol followed by digits, decimal point, and cents
    price_pattern = r"(?:[\$€£¥₹Rs\.\s]*)\s*(\d{1,5}[\.,]\d{2}|\d{1,5})\s*$"
    match = re.search(price_pattern, raw_line)

    if not match:
        return None

    price_str = match.group(1)
    price = safe_float(clean_ocr_price_str(price_str))

    # Reject if price is non-positive or unparseable
    if price is None or price <= 0:
        return None

    # Extract the item description portion before the price
    item_part = raw_line[: match.start()].strip()

    # Remove dot/dash filler characters commonly used on receipts (e.g. "Milk ..... $4.00")
    item_part = re.sub(r"[\.\-_+=:]{2,}", " ", item_part).strip()

    if not item_part or len(item_part) < 2:
        return None

    # Check for item purchase quantity (e.g., '2x', '3 @', 'QTY 2')
    quantity = 1
    qty_patterns = [
        r"^(\d{1,3})\s*[xX@]\s*(.+)$",                     # e.g., '2x Milk' or '2 @ Milk'
        r"^(\d{1,3})\s+(?:pkg|ea|qty|ct)?\s+(.+)$",        # e.g., '2 EA Milk'
        r"^(.*?)\s+(\d{1,3})\s*@\s*[\$€£]?\d+[\.,]?\d*$",  # e.g., 'Avocados 3 @ 1.50'
        r"^(.*?)\s*[xX]\s*(\d{1,3})$"                      # e.g., 'Milk x 2'
    ]

    clean_name = item_part

    for q_pattern in qty_patterns:
        q_match = re.match(q_pattern, item_part, re.IGNORECASE)
        if q_match:
            groups = q_match.groups()
            if len(groups) == 2:
                if groups[0].isdigit():
                    quantity = safe_int(groups[0], 1)
                    clean_name = groups[1].strip()
                elif groups[1].isdigit():
                    quantity = safe_int(groups[1], 1)
                    clean_name = groups[0].strip()
                break

    # Strip remaining OCR symbol noise from the item description
    clean_name = re.sub(r"[^\w\s\&\-\%\.\/]", "", clean_name).strip()
    clean_name = re.sub(r"\s+", " ", clean_name)

    # If the item name contains no letters (just numbers or symbols), ignore it
    if not re.search(r"[a-zA-Z]", clean_name) or len(clean_name) < 2:
        return None

    return {
        "name": clean_name,
        "quantity": quantity,
        "price": price
    }


def extract_summary_value(lines: List[str], keywords: List[str]) -> Optional[float]:
    """Find a numeric summary total/tax/subtotal matching given keywords.

    Args:
        lines: List of text lines.
        keywords: Target keywords to look for (e.g. ['total', 'balance due']).

    Returns:
        Optional[float]: Extracted numeric amount, or None.
    """
    for line in lines:
        lower_line = line.lower()
        for kw in keywords:
            # Check if keyword appears as a standalone word/phrase
            if re.search(rf"\b{re.escape(kw)}\b", lower_line):
                # Extract first floating point number in this line
                match = re.search(r"[\$€£¥₹Rs\.\s]*(\d{1,6}[\.,]\d{2}|\d{1,6})", line)
                if match:
                    val = safe_float(clean_ocr_price_str(match.group(1)))
                    if val is not None and val >= 0:
                        return val
    return None


def parse_receipt_text(raw_text: str) -> Dict[str, Any]:
    """Parse raw OCR text into structured receipt data with error correction and reconciliation.

    Pipeline Steps:
    1. Split text into non-empty lines
    2. Extract store name and transaction date from header
    3. Iterate through lines and extract item names, quantities, and prices
    4. Extract summary totals (Subtotal, Tax, Grand Total)
    5. Perform self-reconciliation if summary values are missing or partial

    Args:
        raw_text: String containing raw OCR output.

    Returns:
        Dict[str, Any]: Structured dictionary with items, subtotal, tax, and total.
    """
    # Guard against empty or whitespace-only input
    if not raw_text or not raw_text.strip():
        return {
            "store_name": None,
            "date": None,
            "items": [],
            "subtotal": 0.0,
            "tax": 0.0,
            "total": 0.0,
            "raw_text": ""
        }

    # Split text by line and strip leading/trailing spaces
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    # 1. Header Information
    store_name = extract_store_name(lines)
    date = extract_date(raw_text)

    # 2. Line Items Extraction
    items: List[Dict[str, Any]] = []
    for line in lines:
        item = extract_line_item(line)
        if item:
            items.append(item)

    # 3. Summary Metadata Extraction
    subtotal = extract_summary_value(lines, SUBTOTAL_KEYWORDS)
    tax = extract_summary_value(lines, TAX_KEYWORDS)
    total = extract_summary_value(lines, TOTAL_KEYWORDS)

    # 4. Self-Reconciliation & Fallbacks
    calculated_items_sum = round(sum(i["price"] for i in items), 2)

    # If grand total is missing from OCR, compute from subtotal + tax or sum of items
    if total is None and items:
        if subtotal is not None and tax is not None:
            total = round(subtotal + tax, 2)
        elif subtotal is not None:
            total = subtotal
        else:
            total = calculated_items_sum

    # If subtotal is missing, compute from total - tax or sum of items
    if subtotal is None and total is not None:
        if tax is not None and total >= tax:
            subtotal = round(total - tax, 2)
        elif items:
            subtotal = calculated_items_sum

    if tax is None:
        tax = 0.0

    return {
        "store_name": store_name,
        "date": date,
        "items": items,
        "subtotal": round(subtotal, 2) if subtotal is not None else 0.0,
        "tax": round(tax, 2) if tax is not None else 0.0,
        "total": round(total, 2) if total is not None else 0.0,
        "raw_text": raw_text
    }
