"""OCR Knowledge Agent — main entry point.

Three-thread architecture:
  - Main thread: tkinter + queue polling
  - Worker thread: window monitoring → capture → OCR → filter loop
  - LLM thread: takes filtered text, calls LLM, writes to knowledge base
"""
import logging
import queue
import signal
import sys
import threading
import time
from typing import Optional

from config import load_config, save_default_config
from window_monitor import (
    enumerate_visible_windows,
    get_foreground_window,
    get_window_state,
    determine_focus_change,
    is_window_alive,
)
from screen_capture import capture_window
from ocr_engine import ocr_image
from signal_filter import SignalFilter
from knowledge_pipeline import build_openai_client, process_new_text
from overlay import Overlay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(threadName)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class KnowledgeAgent:
    """Main agent that coordinates all modules."""

    def __init__(self):
        self.config = load_config()
        save_default_config()

        self.llm_queue: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()

        self.signal_filter = SignalFilter(
            similarity_threshold=self.config.get("filter", {}).get(
                "similarity_threshold", 0.9
            )
        )

        self.target_hwnd: Optional[int] = None
        self.active_topic: Optional[str] = None
        self.running = False

        self.stats = {"captured": 0, "skipped": 0, "stored": 0}

        # LLM client (lazy init when API key available)
        self.llm_client = None

    def _init_llm_client(self) -> bool:
        """Try to build the OpenAI client. Returns True if successful."""
        if self.llm_client is not None:
            return True
        api_key = self.config.get("llm", {}).get("openai", {}).get("api_key", "")
        if not api_key:
            logger.warning("No OpenAI API key configured — LLM features disabled")
            return False
        try:
            self.llm_client = build_openai_client(self.config)
            logger.info("LLM client initialised")
            return True
        except Exception as e:
            logger.error("Failed to init LLM client: %s", e)
            return False

    # ── Window selection ─────────────────────────────────────

    def select_window(self, hwnd: int) -> None:
        """Set the target window for capture."""
        self.target_hwnd = hwnd
        state = get_window_state(hwnd)
        title = state["title"] if state else "Unknown"
        logger.info("Target window: %s (hwnd=%d)", title, hwnd)
        self.signal_filter.reset()
        self.ui_queue.put({"type": "status", "text": f"监听: {title[:50]}"})

    def _pick_top_window(self) -> Optional[int]:
        """Auto-select the foreground window as target. Returns hwnd or None."""
        windows = enumerate_visible_windows()
        if not windows:
            self.ui_queue.put({"type": "status", "text": "未找到可见窗口"})
            return None

        # Prefer the foreground window if it has a title
        fg = get_foreground_window()
        for hwnd, title in windows:
            if hwnd == fg and title.strip():
                return hwnd

        # Fall back to first window with a title
        return windows[0][0]

    # ── Worker loop ───────────────────────────────────────────

    def _worker_loop(self) -> None:
        """Main worker loop: monitor → capture → OCR → filter → enqueue."""
        last_state = None
        interval = self.config.get("capture", {}).get("interval_seconds", 3)
        debounce = self.config.get("capture", {}).get("debounce_seconds", 2)
        last_focus_lost_time: float = 0

        while self.running:
            try:
                # Auto-pick window if none selected
                if self.target_hwnd is None:
                    hwnd = self._pick_top_window()
                    if hwnd:
                        self.select_window(hwnd)
                    else:
                        time.sleep(interval)
                        continue

                # Check if target window is still alive
                if not is_window_alive(self.target_hwnd):
                    self.ui_queue.put({
                        "type": "alert",
                        "text": "目标窗口已关闭，重新搜索...",
                    })
                    self.target_hwnd = None
                    self.active_topic = None
                    time.sleep(interval)
                    continue

                # Get current window state
                new_state = get_window_state(self.target_hwnd)
                change = determine_focus_change(last_state, new_state)
                last_state = new_state

                # Handle debounce after focus loss
                if change == "lost_focus":
                    last_focus_lost_time = time.time()

                # Skip if recently lost focus (debounce)
                if time.time() - last_focus_lost_time < debounce:
                    time.sleep(0.5)
                    continue

                # Only capture on meaningful changes
                if change in ("no_change", "moved"):
                    time.sleep(0.5)
                    continue

                time.sleep(0.3)  # Small delay to let content render

                # Capture
                max_width = self.config.get("capture", {}).get("max_image_width", 1920)
                image = capture_window(self.target_hwnd, max_width=max_width)
                if image is None:
                    time.sleep(interval)
                    continue

                self.stats["captured"] += 1
                self._push_stats()

                # OCR
                ocr_lang = self.config.get("ocr", {}).get("lang", "ch")
                use_angle = self.config.get("ocr", {}).get("use_doc_orientation_classify", True)
                text = ocr_image(image, lang=ocr_lang, use_doc_orientation_classify=use_angle)

                if not text:
                    self.ui_queue.put({
                        "type": "status",
                        "text": "截屏成功，但未识别到文字",
                    })
                    time.sleep(interval)
                    continue

                # Filter
                if not self.signal_filter.should_process(text):
                    self.stats["skipped"] += 1
                    self._push_stats()
                    time.sleep(interval)
                    continue

                # Enqueue for LLM processing
                self.llm_queue.put((text, self.active_topic))
                self.ui_queue.put({
                    "type": "status",
                    "text": f"新内容待处理 ({len(text)} 字符)",
                })

                time.sleep(interval)

            except Exception as e:
                logger.exception("Worker loop error: %s", e)
                time.sleep(interval)

    # ── LLM processing loop ───────────────────────────────────

    def _llm_loop(self) -> None:
        """Process items from the LLM queue in a dedicated thread."""
        while self.running:
            try:
                text, active_topic = self.llm_queue.get(timeout=1)

                if not self._init_llm_client():
                    self.ui_queue.put({
                        "type": "alert",
                        "text": "LLM 未配置，请设置 OpenAI API Key",
                    })
                    continue

                self.ui_queue.put({
                    "type": "status",
                    "text": f"正在总结... ({len(text)} 字符)",
                })

                new_topic = process_new_text(
                    self.llm_client, self.config, text, active_topic
                )

                if new_topic:
                    self.active_topic = new_topic
                    self.stats["stored"] += 1
                    self._push_stats()
                    self.ui_queue.put({
                        "type": "topic",
                        "topic": new_topic,
                    })
                    self.ui_queue.put({
                        "type": "status",
                        "text": f"已入库: {new_topic}",
                    })

            except queue.Empty:
                continue
            except Exception as e:
                logger.exception("LLM loop error: %s", e)
                self.ui_queue.put({
                    "type": "alert",
                    "text": f"LLM 错误: {str(e)[:80]}",
                })

    def _push_stats(self) -> None:
        """Send current stats to UI."""
        self.ui_queue.put({
            "type": "stats",
            "captured": self.stats["captured"],
            "skipped": self.stats["skipped"],
            "stored": self.stats["stored"],
        })

    # ── Lifecycle ─────────────────────────────────────────────

    def start(self) -> None:
        """Start all threads and the UI."""
        self.running = True

        # Start worker thread
        self.worker_thread = threading.Thread(
            target=self._worker_loop,
            name="Worker",
            daemon=True,
        )
        self.worker_thread.start()

        # Start LLM thread
        self.llm_thread = threading.Thread(
            target=self._llm_loop,
            name="LLM",
            daemon=True,
        )
        self.llm_thread.start()

        logger.info("Agent started")

        # Start UI (blocking — runs on main thread)
        self.overlay = Overlay(self.ui_queue)
        self.overlay.run()

    def stop(self) -> None:
        """Signal all threads to stop."""
        self.running = False
        logger.info("Agent stopping...")


def main() -> None:
    """Entry point."""
    agent = KnowledgeAgent()

    # Handle Ctrl+C gracefully
    def handle_sigint(signum, frame):
        logger.info("Received SIGINT, shutting down...")
        agent.stop()

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        agent.start()
    except KeyboardInterrupt:
        agent.stop()
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
