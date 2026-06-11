"""OCR engine — PaddleOCR singleton wrapper.

Compatible with PaddleOCR v3.x. Based on the working implementation from
question-answer-tool (which has been verified to work on this machine).

Key v3 API notes:
  - enable_mkldnn=False is REQUIRED on this Windows machine (oneDNN crash)
  - Use predict() instead of ocr() (v3 API)
  - Returns dict with rec_texts, rec_scores, rec_polys
"""
import logging
from typing import List

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_ocr_instance = None


def get_ocr(lang: str = "ch"):
    """
    Lazy-load PaddleOCR singleton. First call initialises the model.
    Subsequent calls return the cached instance.
    """
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR
        _ocr_instance = PaddleOCR(
            use_textline_orientation=False,
            lang=lang,
            enable_mkldnn=False,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
        )
        logger.info("PaddleOCR initialised (lang=%s, mobile, mkldnn=off)", lang)
    return _ocr_instance


def ocr_image(image: Image.Image, lang: str = "ch") -> str:
    """
    Extract text from a PIL Image using PaddleOCR v3.

    Args:
        image: PIL Image in RGB mode.
        lang: OCR language code ('ch' for Chinese/English mixed).

    Returns:
        Extracted text as a single string with lines joined by newlines.
        Returns empty string if OCR fails or finds nothing.
    """
    try:
        ocr = get_ocr(lang=lang)
        img_array = np.array(image.convert("RGB"))
        raw = ocr.predict(img_array)

        if not raw:
            return ""

        r = raw[0]
        texts = r.get("rec_texts", [])
        lines = [t.strip() for t in texts if t and t.strip()]
        return "\n".join(lines)

    except Exception as e:
        logger.error("OCR failed: %s", e)
        return ""


def ocr_image_with_confidence(image: Image.Image, lang: str = "ch") -> List[dict]:
    """
    Extract text with per-line confidence scores and bounding boxes.

    Returns:
        List of dicts: [{"text": str, "confidence": float, "bbox": tuple}, ...]
        Empty list on failure.
    """
    try:
        ocr = get_ocr(lang=lang)
        img_array = np.array(image.convert("RGB"))
        raw = ocr.predict(img_array)

        if not raw:
            return []

        r = raw[0]
        texts = r.get("rec_texts", [])
        scores = r.get("rec_scores", [])
        polys = r.get("rec_polys", [])

        results: List[dict] = []
        for i in range(len(texts)):
            text = texts[i].strip() if i < len(texts) else ""
            if not text:
                continue
            confidence = float(scores[i]) if i < len(scores) else 0.0
            poly = polys[i] if i < len(polys) else []
            if len(poly) == 0:
                continue

            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            results.append({
                "text": text,
                "bbox": (round(min(xs)), round(min(ys)),
                         round(max(xs)), round(max(ys))),
                "confidence": round(confidence, 3),
            })

        # Sort by vertical then horizontal position
        results.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
        return results

    except Exception as e:
        logger.error("OCR with confidence failed: %s", e)
        return []
