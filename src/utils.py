"""Utility functions for image conversion, string formatting, and validation.

This module provides common helper routines used across the receipt analyzer
pipeline, including safe type conversion, currency formatting, and format
bridges between PIL Images and OpenCV NumPy arrays.
"""

import re
from typing import Any, Optional, Union
import numpy as np
from PIL import Image


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL Image object to an OpenCV compatible BGR NumPy array.

    Args:
        pil_image: PIL Image instance (RGB, RGBA, or Grayscale).

    Returns:
        np.ndarray: OpenCV compatible image array in BGR or Grayscale format.
    """
    # Convert PIL Image object into a standard NumPy numerical array
    np_img = np.array(pil_image)

    # If the image is already single-channel (Grayscale), return as-is
    if len(np_img.shape) == 2:
        return np_img

    # If the image has 4 channels (RGBA with transparency), convert to standard 3-channel BGR
    if np_img.shape[2] == 4:
        import cv2
        return cv2.cvtColor(np_img, cv2.COLOR_RGBA2BGR)

    # If the image has 3 channels (RGB), convert color ordering from RGB to OpenCV's BGR
    if np_img.shape[2] == 3:
        import cv2
        return cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)

    return np_img


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """Convert an OpenCV image (BGR or Grayscale) to a PIL Image object.

    Args:
        cv2_image: OpenCV image array.

    Returns:
        Image.Image: PIL Image instance suitable for display or OCR.
    """
    # If the OpenCV array is 2-dimensional (grayscale), convert directly to PIL
    if len(cv2_image.shape) == 2:
        return Image.fromarray(cv2_image)

    # Otherwise convert from OpenCV BGR color format to standard RGB format for PIL
    import cv2
    rgb_img = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_img)


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Safely convert an input string or number to a clean float.

    Handles common OCR anomalies such as currency symbols ($/€/£),
    spaces, and comma/decimal separator confusions.

    Args:
        value: Input value to convert (string, integer, or float).
        default: Fallback return value if conversion fails (default is None).

    Returns:
        Optional[float]: Cleaned floating point number rounded to 2 decimals, or default.
    """
    # If input is None, return the default fallback immediately
    if value is None:
        return default

    # If already a number, cast to float and return
    if isinstance(value, (int, float)):
        return float(value)

    # Strip surrounding whitespace and convert to string
    cleaned = str(value).strip()

    # Remove currency symbols and non-numeric characters (keep digits, periods, commas, minus)
    cleaned = re.sub(r"[^\d.,\-]", "", cleaned)

    # Return fallback if string is empty after cleaning
    if not cleaned:
        return default

    # Handle European comma decimal notation (e.g., "12,99" -> "12.99")
    if "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif "," in cleaned and "." in cleaned:
        # Handle thousand separators (e.g., "1,250.50" -> "1250.50")
        cleaned = cleaned.replace(",", "")

    # Attempt to cast the sanitized string to a standard float
    try:
        return round(float(cleaned), 2)
    except (ValueError, TypeError):
        return default


def safe_int(value: Any, default: int = 1) -> int:
    """Safely convert an input value to a positive integer.

    Used primarily for parsing item purchase quantities.

    Args:
        value: Input string or number.
        default: Default fallback value (defaults to 1).

    Returns:
        int: Cleaned integer value >= 1, or default.
    """
    # Return default if value is None
    if value is None:
        return default

    # If already an integer, ensure it's positive
    if isinstance(value, int):
        return value if value > 0 else default

    # If float, truncate to integer
    if isinstance(value, float):
        return int(value) if value > 0 else default

    # Filter out everything except digits and minus sign
    cleaned = re.sub(r"[^\d\-]", "", str(value))

    try:
        val = int(cleaned)
        # Quantities on a receipt should always be at least 1
        return val if val > 0 else default
    except (ValueError, TypeError):
        return default


def format_currency(amount: Optional[float], currency_symbol: str = "$") -> str:
    """Format a numerical amount into a human-readable currency string.

    Example: 1250.5 -> "$1,250.50"

    Args:
        amount: Number to format.
        currency_symbol: Currency symbol prefix (default "$").

    Returns:
        str: Formatted currency representation, or 'N/A' if None.
    """
    if amount is None:
        return "N/A"
    return f"{currency_symbol}{amount:,.2f}"
