"""Capture a specific window's content using mss."""
from typing import Optional, Tuple

import mss
import numpy as np
from PIL import Image


def capture_window(hwnd: int, max_width: int = 1920) -> Optional[Image.Image]:
    """
    Capture the content of a window by its native handle.

    Args:
        hwnd: Windows window handle (as int).
        max_width: If the captured image is wider than this, scale down
                   proportionally to speed up OCR.

    Returns:
        PIL Image in RGB mode, or None if the window can't be captured.
    """
    try:
        rect = _get_window_rect(hwnd)
        if rect is None:
            return None

        left, top, right, bottom = rect
        width = right - left
        height = bottom - top

        if width <= 0 or height <= 0:
            return None

        monitor = {"left": left, "top": top, "width": width, "height": height}

        with mss.mss() as sct:
            screenshot = sct.grab(monitor)
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

        # Scale down if too wide
        if img.width > max_width:
            ratio = max_width / img.width
            new_height = int(img.height * ratio)
            img = img.resize((max_width, new_height), Image.LANCZOS)

        return img

    except Exception:
        return None


def _get_window_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """
    Get the client area rectangle of a window.

    Returns (left, top, right, bottom) in screen coordinates,
    or None if the window is invalid/minimized.
    """
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    # Check if window exists and is visible
    if not user32.IsWindow(hwnd):
        return None
    if not user32.IsWindowVisible(hwnd):
        return None

    # Check if minimized
    if user32.IsIconic(hwnd):
        return None

    # Get window rect (includes title bar, borders)
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))

    # Get client area rect (content only, no title bar)
    client_rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(client_rect))

    # Convert client rect top-left (0,0) to screen coordinates
    pt = wintypes.POINT()
    pt.x = 0
    pt.y = 0
    user32.ClientToScreen(hwnd, ctypes.byref(pt))

    left = pt.x
    top = pt.y
    right = pt.x + (client_rect.right - client_rect.left)
    bottom = pt.y + (client_rect.bottom - client_rect.top)

    return (left, top, right, bottom)
