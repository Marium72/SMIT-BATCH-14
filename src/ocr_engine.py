"""OCR engine module using Qwen Vision Multimodal LLM for high-accuracy text extraction.

Configured exclusively for qwen/qwen3.6-27b.
"""

import base64
import io
import os
from typing import Optional, Tuple, Union
import numpy as np
from PIL import Image
from dotenv import load_dotenv

# Reload environment variables
load_dotenv(override=True)

# Vision model set to Qwen
SUPPORTED_VISION_MODELS = [
    "qwen/qwen3.6-27b"
]
DEFAULT_VISION_MODEL = "qwen/qwen3.6-27b"


class OCRError(Exception):
    """Custom exception raised when OCR or Vision processing fails."""
    pass


def get_ocr_api_key(custom_key: Optional[str] = None) -> Optional[str]:
    """Retrieve the OCR API key from parameter or environment variables."""
    return (
        custom_key
        or os.getenv("model_1_ocr_api_key")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("model_2_txt_api_key")
    )


def get_vision_model(custom_model: Optional[str] = None) -> str:
    """Retrieve the configured Vision model name."""
    return (
        custom_model
        or os.getenv("model_1_Ocr")
        or os.getenv("GROQ_VISION_MODEL")
        or DEFAULT_VISION_MODEL
    )


def pil_to_base64(image: Union[Image.Image, np.ndarray], format: str = "JPEG") -> str:
    """Convert a PIL Image or OpenCV NumPy array into a base64 encoded string."""
    if isinstance(image, np.ndarray):
        from .utils import cv2_to_pil
        image = cv2_to_pil(image)

    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    buffered = io.BytesIO()
    image.save(buffered, format=format, quality=92)
    img_bytes = buffered.getvalue()

    return base64.b64encode(img_bytes).decode("utf-8")


def is_groq_vision_available(api_key: Optional[str] = None) -> Tuple[bool, str]:
    """Check if API credentials are configured for Vision OCR."""
    key = get_ocr_api_key(api_key)
    if key and key.strip() not in ["", "your_groq_api_key_here"]:
        return True, f"Vision OCR is ready (Model: {DEFAULT_VISION_MODEL})."
    return False, "OCR API Key not found. Please check your .env or sidebar."


def extract_text(
    image: Union[Image.Image, np.ndarray],
    api_key: Optional[str] = None,
    model: Optional[str] = None
) -> str:
    """Extract raw receipt text from an image using Qwen Vision API.

    Args:
        image: Preprocessed PIL Image or OpenCV NumPy array.
        api_key: Optional API key override.
        model: Optional Vision model name override.

    Returns:
        str: Raw text extracted line-by-line from the receipt.

    Raises:
        OCRError: If API credentials are missing or API request fails.
    """
    key = get_ocr_api_key(api_key)

    if not key or key.strip() in ["", "your_groq_api_key_here"]:
        raise OCRError(
            "OCR API Key is missing. "
            "Please ensure `model_1_ocr_api_key` or `GROQ_API_KEY` is present in `.env`."
        )

    # Use Qwen model
    vision_model = model or get_vision_model()

    try:
        from groq import Groq

        # Convert image to base64
        base64_data = pil_to_base64(image, format="JPEG")

        # Initialize Groq client
        client = Groq(api_key=key.strip())

        # Exact transcription prompt
        ocr_prompt = (
            "You are an expert OCR transcription engine. "
            "Read and transcribe the entire text from this receipt image line-by-line. "
            "Maintain the exact layout, item descriptions, quantities, prices, subtotal, "
            "taxes, and total amount exactly as printed on the receipt. "
            "Output ONLY the transcribed raw text without any markdown formatting, "
            "introductory commentary, or conversational filler."
        )

        response = client.chat.completions.create(
            model=vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ocr_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_data}"
                            }
                        }
                    ]
                }
            ],
            temperature=0.0,
            max_tokens=2048
        )

        raw_text = response.choices[0].message.content
        cleaned_text = (raw_text or "").strip()

        if not cleaned_text:
            raise OCRError("Vision model returned an empty text extraction.")

        return cleaned_text

    except Exception as e:
        error_str = str(e)
        if "authentication" in error_str.lower() or "invalid_api_key" in error_str.lower():
            raise OCRError("Invalid API key. Please check your credentials.") from e
        elif "rate_limit" in error_str.lower():
            raise OCRError("Vision API rate limit reached. Please wait a few seconds.") from e
        else:
            raise OCRError(f"Vision OCR failed: {error_str}") from e
