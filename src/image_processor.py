"""Receipt image preprocessing pipeline for optimized OCR text extraction.

This module applies computer vision techniques using OpenCV and Pillow to prepare
scanned or photographed receipts for OCR. It addresses real-world image artifacts
including shadows, low contrast, blur, skew, and varying resolutions.
"""

from typing import Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image

from .utils import cv2_to_pil, pil_to_cv2


def resize_image_if_needed(
    image: np.ndarray,
    target_min_dim: int = 1200,
    target_max_dim: int = 2400
) -> np.ndarray:
    """Resize image to an optimal DPI / pixel dimension for OCR.

    OCR engines (like Tesseract) perform best when text characters have a height of
    approx. 20-35 pixels. Images that are too small result in blurred text, while
    excessively large images cause slow processing without improving recognition.

    Args:
        image: Input image as OpenCV numpy array.
        target_min_dim: Minimum dimension (width or height) to upscale low-res receipts.
        target_max_dim: Maximum dimension to downscale ultra high-res receipts.

    Returns:
        np.ndarray: Resized image with preserved aspect ratio.
    """
    height, width = image.shape[:2]
    min_dim = min(height, width)
    max_dim = max(height, width)

    # Upscale if the image is too low-resolution for reliable OCR
    if min_dim < target_min_dim:
        scale_factor = target_min_dim / float(min_dim)
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        # INTER_CUBIC produces smooth text edges when enlarging
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

    # Downscale if the image is unnecessarily large (> 2400px)
    elif max_dim > target_max_dim:
        scale_factor = target_max_dim / float(max_dim)
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        # INTER_AREA is ideal for decimation/downscaling
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    # Image is already in the optimal size range
    return image


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB/BGR color image to a single-channel grayscale array.

    Grayscale removes unnecessary color noise while retaining luminance
    differences between ink and receipt paper.

    Args:
        image: Color or grayscale OpenCV image.

    Returns:
        np.ndarray: Single-channel grayscale image.
    """
    if len(image.shape) == 2:
        return image  # Already single-channel
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray_image: np.ndarray) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Unlike global histogram equalization, CLAHE operates on localized 8x8 tiles.
    This corrects receipts with non-uniform lighting (e.g. shadows cast by a phone
    camera while taking a photo).

    Args:
        gray_image: Grayscale image.

    Returns:
        np.ndarray: Contrast-enhanced grayscale image.
    """
    # clipLimit prevents over-amplification of noise in homogeneous regions
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_image)


def reduce_noise(gray_image: np.ndarray) -> np.ndarray:
    """Apply bilateral filtering to remove paper grain and sensor noise.

    A bilateral filter smooths out pixel noise in flat areas while strictly
    preserving the sharp boundaries/edges of text characters.

    Args:
        gray_image: Grayscale image.

    Returns:
        np.ndarray: Denoised grayscale image.
    """
    # d=9: Diameter of pixel neighborhood
    # sigmaColor=75: Filter sigma in the color/intensity space
    # sigmaSpace=75: Filter sigma in the coordinate space
    return cv2.bilateralFilter(gray_image, d=9, sigmaColor=75, sigmaSpace=75)


def apply_threshold(
    gray_image: np.ndarray,
    method: str = "otsu"
) -> np.ndarray:
    """Binarize grayscale image into pure black and white (foreground text vs background paper).

    Args:
        gray_image: Grayscale image.
        method: Thresholding strategy:
            - 'otsu': Calculates an optimal global threshold between paper & ink.
            - 'adaptive': Computes dynamic local thresholds (best for uneven illumination).
            - 'none': Returns grayscale without binarization.

    Returns:
        np.ndarray: Binary black-and-white (or original grayscale) image.
    """
    if method == "adaptive":
        # Adaptive Gaussian thresholding calculates local threshold for each 19x19 neighborhood
        return cv2.adaptiveThreshold(
            gray_image,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=19,
            C=9
        )
    elif method == "otsu":
        # Otsu's method automatically calculates the optimal separation threshold
        _, binary = cv2.threshold(
            gray_image,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary

    return gray_image


def sharpen_image(gray_image: np.ndarray) -> np.ndarray:
    """Apply a 3x3 sharpening kernel to enhance character definitions.

    Args:
        gray_image: Grayscale image.

    Returns:
        np.ndarray: Sharpened image.
    """
    # Standard 2D convolution Laplacian sharpening filter
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(gray_image, -1, kernel)


def deskew_image(gray_image: np.ndarray, max_angle: float = 30.0) -> np.ndarray:
    """Detect text orientation angle and rotate image to straighten skewed receipts.

    Uses bounding boxes of foreground contours to determine slant angle.

    Args:
        gray_image: Grayscale or binary image.
        max_angle: Maximum allowable angle in degrees to prevent extreme accidental rotations.

    Returns:
        np.ndarray: Straightened image.
    """
    try:
        # Invert colors so text pixels are white (>0) and background is black
        inv_img = cv2.bitwise_not(gray_image)
        coords = np.column_stack(np.where(inv_img > 0))

        # If there are too few foreground pixels, skip deskewing
        if len(coords) < 100:
            return gray_image

        # Calculate minimum-area bounding box around all non-zero pixels
        angle = cv2.minAreaRect(coords)[-1]

        # OpenCV minAreaRect returns angle in [-90, 0] or [0, 90]
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle

        # If angle is minimal (<0.5 deg) or exceeds realistic tilt limit (>30 deg), don't rotate
        if abs(angle) > max_angle or abs(angle) < 0.5:
            return gray_image

        # Build 2D rotation matrix around the image center point
        (h, w) = gray_image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Warp affine transformation to rotate the canvas
        rotated = cv2.warpAffine(
            gray_image,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        return rotated
    except Exception:
        # Fallback gracefully to original image if contour detection fails
        return gray_image


def preprocess_receipt(
    image: Union[Image.Image, np.ndarray],
    threshold_method: str = "otsu",
    do_enhance_contrast: bool = True,
    do_sharpen: bool = True,
    do_deskew: bool = False
) -> Image.Image:
    """Execute the end-to-end receipt preprocessing pipeline.

    Step-by-step Execution:
    1. Input Conversion: Convert PIL image to OpenCV NumPy format
    2. Resolution Normalization: Scale image to optimal DPI dimensions
    3. Grayscale: Remove color channels to focus on text contrast
    4. Contrast Enhancement: Apply CLAHE to neutralize lighting unevenness
    5. Denoising: Remove background paper texture with bilateral filtering
    6. (Optional) Deskewing: Rotate tilted receipts back to horizontal
    7. Thresholding: Binarize into high-contrast black and white text
    8. (Optional) Sharpening: Enhance faint character edges
    9. Output Conversion: Return clean PIL Image object ready for OCR

    Args:
        image: Input receipt image (PIL or OpenCV format).
        threshold_method: Binarization method ('otsu', 'adaptive', or 'none').
        do_enhance_contrast: Whether to apply CLAHE contrast enhancement.
        do_sharpen: Whether to sharpen text boundaries.
        do_deskew: Whether to detect and correct receipt tilt.

    Returns:
        Image.Image: Preprocessed PIL Image ready for Tesseract OCR.
    """
    # 1. Ensure input is formatted as an OpenCV NumPy array
    if isinstance(image, Image.Image):
        cv_img = pil_to_cv2(image)
    else:
        cv_img = image.copy()

    # 2. Resize to optimal resolution (approx 1200px - 2400px)
    resized = resize_image_if_needed(cv_img)

    # 3. Convert to single-channel Grayscale
    gray = convert_to_grayscale(resized)

    # 4. Enhance contrast using adaptive histogram equalization
    if do_enhance_contrast:
        gray = enhance_contrast(gray)

    # 5. Denoise with edge-preserving bilateral filter
    denoised = reduce_noise(gray)

    # 6. Optional deskew / straightening
    if do_deskew:
        denoised = deskew_image(denoised)

    # 7. Apply binarization thresholding
    processed = apply_threshold(denoised, method=threshold_method)

    # 8. Optional sharpening (applied if not binarized)
    if do_sharpen and threshold_method == "none":
        processed = sharpen_image(processed)

    # 9. Convert back to standard PIL Image for OCR and Streamlit display
    return cv2_to_pil(processed)
