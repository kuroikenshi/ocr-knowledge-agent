"""Multi-layer signal filter to decide if OCR text is worth processing."""
import hashlib
import logging
from difflib import SequenceMatcher
from typing import Optional

logger = logging.getLogger(__name__)


class SignalFilter:
    """
    Three-layer filter pipeline for OCR text.

    Layer 1: SHA256 hash — exact duplicate detection
    Layer 2: SequenceMatcher ratio — near-duplicate detection
    Layer 3: (Phase 2) LLM semantic judgment — deferred

    Usage:
        filt = SignalFilter(similarity_threshold=0.9)
        should_process = filt.should_process(new_text)
    """

    def __init__(self, similarity_threshold: float = 0.9):
        self.similarity_threshold = similarity_threshold
        self._last_text: Optional[str] = None
        self._hash_set: set = set()

    def should_process(self, text: str) -> bool:
        """
        Run text through the filter pipeline.
        Returns True if the text should be sent to LLM for summarization.
        """
        if not text or not text.strip():
            return False

        text = text.strip()

        # Layer 1: Exact hash match
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if text_hash in self._hash_set:
            logger.debug("Filter: exact hash match, skipping")
            return False

        self._hash_set.add(text_hash)
        # Prevent unbounded growth
        if len(self._hash_set) > 10000:
            self._hash_set.clear()

        # Layer 2: Text similarity to last processed text
        if self._last_text is not None:
            similarity = SequenceMatcher(None, self._last_text, text).ratio()
            if similarity > self.similarity_threshold:
                logger.debug(
                    "Filter: similarity %.2f > threshold %.2f, skipping",
                    similarity,
                    self.similarity_threshold,
                )
                # Still update last_text so we track drift
                self._last_text = text
                return False

        self._last_text = text
        return True

    def reset(self) -> None:
        """Clear filter state (e.g., when switching windows)."""
        self._last_text = None
        self._hash_set.clear()
        logger.debug("Filter state reset")
