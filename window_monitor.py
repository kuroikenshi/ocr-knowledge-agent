"""Window monitoring — enumerate, select, and track active window state."""
import ctypes
from ctypes import wintypes
from typing import List, Optional, Tuple

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def get_foreground_window() -> int:
    """Return the handle of the currently focused (foreground) window."""
    return user32.GetForegroundWindow()


def get_window_title(hwnd: int) -> str:
    """Get the title text of a window."""
    length = user32.GetWindowTextLengthW(hwnd)
    if length == 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def get_window_class_name(hwnd: int) -> str:
    """Get the Windows class name of a window (useful for filtering)."""
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def is_window_alive(hwnd: int) -> bool:
    """Check if a window handle is still valid and visible."""
    if not user32.IsWindow(hwnd):
        return False
    if not user32.IsWindowVisible(hwnd):
        return False
    return True


def get_window_state(hwnd: int) -> Optional[dict]:
    """
    Snapshot the current state of a window for change detection.

    Returns a dict with keys: title, class_name, rect, foreground
    Returns None if the window is dead.
    """
    if not is_window_alive(hwnd):
        return None

    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))

    return {
        "hwnd": hwnd,
        "title": get_window_title(hwnd),
        "class_name": get_window_class_name(hwnd),
        "rect": (rect.left, rect.top, rect.right, rect.bottom),
        "is_foreground": (get_foreground_window() == hwnd),
    }


def determine_focus_change(
    old_state: Optional[dict],
    new_state: Optional[dict],
) -> str:
    """
    Compare two window state snapshots and categorise the change.

    Returns one of:
      - "no_change"       — nothing meaningful changed
      - "title_changed"   — window title changed (likely new page/content)
      - "moved"           — window was moved/resized but title unchanged
      - "lost_focus"      — window lost foreground focus
      - "gained_focus"    — window gained foreground focus
      - "window_died"     — old window invalid, new window is different
      - "window_new"      — no old state, window is fresh
    """
    if old_state is None and new_state is not None:
        return "window_new"
    if old_state is not None and new_state is None:
        return "window_died"
    if old_state is None and new_state is None:
        return "no_change"

    old_title = old_state["title"]
    new_title = new_state["title"]

    if old_title != new_title:
        return "title_changed"

    old_fg = old_state.get("is_foreground", False)
    new_fg = new_state.get("is_foreground", False)

    if old_fg and not new_fg:
        return "lost_focus"
    if not old_fg and new_fg:
        return "gained_focus"

    return "no_change"


def enumerate_visible_windows() -> List[Tuple[int, str]]:
    """
    List all visible top-level windows.

    Returns:
        List of (hwnd, title) tuples for windows with non-empty titles.
    """
    windows: List[Tuple[int, str]] = []

    def callback(hwnd: int, _lparam: int) -> bool:
        if user32.IsWindowVisible(hwnd):
            title = get_window_title(hwnd)
            if title.strip():
                windows.append((hwnd, title))
        return True  # continue enumeration

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows(WNDENUMPROC(callback), 0)

    # Sort by title for stable display
    return sorted(windows, key=lambda x: x[1].lower())
