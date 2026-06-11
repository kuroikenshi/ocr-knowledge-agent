"""PaddleOCR singleton wrapper for text extraction.

Compatible with PaddleOCR v3.x (predict API).
"""
import logging
from typing import List

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_ocr_instance = None


def get_ocr(lang: str = "ch", use_doc_orientation_classify: bool = True):
    """
    Lazy-load PaddleOCR singleton. First call initialises the model.
    Subsequent calls return the cached instance.
    """
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR
        _ocr_instance = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=use_doc_orientation_classify,
        )
        logger.info("PaddleOCR initialised (lang=%s)", lang)
    return _ocr_instance


def ocr_image(
    image: Image.Image,
    lang: str = "ch",
    use_doc_orientation_classify: bool = True,
) -> str:
    """
    Extract text from a PIL Image using PaddleOCR.

    Args:
        image: PIL Image in RGB mode.
        lang: OCR language code ('ch' for Chinese/English mixed).
        use_doc_orientation_classify: Enable document orientation classification.

    Returns:
        Extracted text as a single string with lines joined by newlines.
        Returns empty string if OCR fails or finds nothing.
    """
    try:
        ocr = get_ocr(lang=lang, use_doc_orientation_classify=use_doc_orientation_classify)
        results = ocr.ocr(np.array(image))

        if not results or not results[0]:
            return ""

        # results is [[line1], [line2], ...] where each line is
        # [[bbox], (text, confidence)]
        lines: List[str] = []
        for line_group in results[0]:
            if line_group and len(line_group) >= 2:
                text = line_group[1][0]
                if text and text.strip():
                    lines.append(text.strip())

        return "\n".join(lines)

    except Exception as e:
        logger.error("OCR failed: %s", e)
        return ""


def ocr_image_with_confidence(
    image: Image.Image,
    lang: str = "ch",
    use_doc_orientation_classify: bool = True,
) -> List[dict]:
    """
    Extract text with per-line confidence scores.

    Returns:
        List of dicts: [{"text": str, "confidence": float, "bbox": list}, ...]
        Empty list on failure.
    """
    try:
        ocr = get_ocr(lang=lang, use_doc_orientation_classify=use_doc_orientation_classify)
        results = ocr.ocr(np.array(image))

        if not results or not results[0]:
            return []

        output: List[dict] = []
        for line_group in results[0]:
            if line_group and len(line_group) >= 2:
                bbox = line_group[0]
                text, confidence = line_group[1]
                if text and text.strip():
                    output.append({
                        "text": text.strip(),
                        "confidence": confidence,
                        "bbox": bbox,
                    })
        return output

    except Exception as e:
        logger.error("OCR with confidence failed: %s", e)
        return []
