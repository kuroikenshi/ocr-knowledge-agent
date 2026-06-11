"""Tkinter transparent overlay for status display and window selection."""
import logging
import queue
import tkinter as tk
from typing import Any, Dict, Optional

# Win32 constants for click-through
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

logger = logging.getLogger(__name__)


class Overlay:
    """
    A transparent overlay window that shows agent status.
    Never steals focus. Click-through enabled by default.
    """

    def __init__(
        self,
        message_queue: queue.Queue,
        title: str = "OCR Knowledge Agent",
    ):
        self.message_queue = message_queue
        self.root = tk.Tk()
        self.root.title(title)

        # Window setup
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.85)
        self.root.configure(bg="#1a1a2e")

        # Position: top-right corner
        screen_width = self.root.winfo_screenwidth()
        win_width = 380
        win_height = 220
        x = screen_width - win_width - 20
        y = 40
        self.root.geometry(f"{win_width}x{win_height}+{x}+{y}")

        # Enable click-through via Win32
        self._enable_click_through()

        # UI elements
        self._build_ui()

        # Start polling the message queue
        self._poll_queue()

    def _enable_click_through(self) -> None:
        """Make the window transparent to mouse clicks."""
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            style = ctypes.windll.user32.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE
            ctypes.windll.user32.SetWindowLongW(
                hwnd,
                -20,
                style | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            )
        except Exception as e:
            logger.warning("Failed to set click-through: %s", e)

    def _build_ui(self) -> None:
        """Create the label-based UI."""
        self.status_label = tk.Label(
            self.root,
            text="等待窗口选择...",
            font=("Microsoft YaHei", 11),
            fg="#e0e0e0",
            bg="#1a1a2e",
            justify=tk.LEFT,
            wraplength=360,
        )
        self.status_label.pack(padx=10, pady=(15, 5), anchor=tk.W)

        self.topic_label = tk.Label(
            self.root,
            text="",
            font=("Microsoft YaHei", 9),
            fg="#a0a0a0",
            bg="#1a1a2e",
            justify=tk.LEFT,
            wraplength=360,
        )
        self.topic_label.pack(padx=10, pady=5, anchor=tk.W)

        self.stats_label = tk.Label(
            self.root,
            text="采集: 0 | 跳过: 0 | 入库: 0",
            font=("Consolas", 9),
            fg="#888888",
            bg="#1a1a2e",
            justify=tk.LEFT,
        )
        self.stats_label.pack(padx=10, pady=(10, 15), anchor=tk.W)

    def _poll_queue(self) -> None:
        """Poll the message queue for UI updates."""
        try:
            while True:
                msg = self.message_queue.get_nowait()
                self._handle_message(msg)
        except queue.Empty:
            pass
        self.root.after(150, self._poll_queue)

    def _handle_message(self, msg: Dict[str, Any]) -> None:
        """Dispatch a queue message to the appropriate UI update."""
        msg_type = msg.get("type", "")

        if msg_type == "status":
            text = msg.get("text", "")
            self.status_label.config(text=text)

        elif msg_type == "topic":
            topic = msg.get("topic", "")
            self.topic_label.config(text=f"当前话题: {topic}")

        elif msg_type == "stats":
            captured = msg.get("captured", 0)
            skipped = msg.get("skipped", 0)
            stored = msg.get("stored", 0)
            self.stats_label.config(
                text=f"采集: {captured} | 跳过: {skipped} | 入库: {stored}"
            )

        elif msg_type == "alert":
            text = msg.get("text", "")
            self.status_label.config(text=text, fg="#ff6b6b")

    def set_topic(self, topic: str) -> None:
        """Convenience method to update topic display."""
        self.topic_label.config(text=f"当前话题: {topic}")

    def set_status(self, text: str, is_alert: bool = False) -> None:
        """Convenience method to update status text."""
        color = "#ff6b6b" if is_alert else "#e0e0e0"
        self.status_label.config(text=text, fg=color)

    def run(self) -> None:
        """Start the tkinter main loop (blocking)."""
        self.root.mainloop()

    def destroy(self) -> None:
        """Cleanly destroy the overlay."""
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass
