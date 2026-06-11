# OCR Knowledge Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a personal learning agent that captures text from the active window, intelligently filters noise, and continuously summarizes new knowledge into topic-organized Markdown files.

**Architecture:** Pipeline design — Window Monitor → Screen Capture → OCR → Signal Filter → Knowledge Pipeline → Markdown Storage. Three threads (UI, worker, LLM) coordinated via `queue.Queue`. Each module has a single responsibility and can be tested independently.

**Tech Stack:** Python 3, mss (screenshot), PaddleOCR (text recognition), pywin32 (window API), OpenAI API (LLM, Phase 1), tkinter (UI overlay), difflib (text similarity, stdlib).

---

## File Structure

```
ocr-knowledge-agent/
├── main.py                  # 入口：三线程协调
├── config.py                # JSON 配置加载 + 默认值
├── config.json              # 用户编辑的配置文件
├── requirements.txt         # pip 依赖
├── window_monitor.py        # 窗口句柄选择 + 状态追踪
├── screen_capture.py        # mss 截取指定窗口
├── ocr_engine.py            # PaddleOCR 单例封装
├── signal_filter.py         # 哈希去重 + 文本相似度过滤
├── knowledge_pipeline.py    # LLM 总结 + 话题归并
├── storage.py               # Markdown 知识库读写
├── overlay.py               # tkinter 透明覆盖窗
├── knowledge/
│   └── topics/              # 话题 .md 文件存放
├── cache/
│   ├── ocr_hash_cache.json
│   └── session_state.json
└── docs/
    ├── specs/
    │   └── 2026-06-11-design.md
    └── superpowers/
        └── plans/
            └── 2026-06-11-ocr-knowledge-agent.md
```

**File responsibility boundaries:**
- `config.py` — pure data, no I/O beyond JSON read, no side effects
- `window_monitor.py` — Win32 API calls only, zero knowledge of OCR or LLM
- `screen_capture.py` — takes a window handle, returns a PIL Image, nothing else
- `ocr_engine.py` — takes PIL Image, returns str, stateless
- `signal_filter.py` — takes str, returns bool (should_process), stateless pure functions
- `storage.py` — takes topic name + content, writes to filesystem, knows Markdown format
- `knowledge_pipeline.py` — orchestrates LLM calls + storage, the "brain"
- `overlay.py` — tkinter rendering only, receives state via queue, sends nothing back
- `main.py` — wires everything together, owns threads and queues, no business logic

---

### Task 1: Project Skeleton & Configuration

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Create: `config.json`

- [ ] **Step 1: Write requirements.txt**

```text
mss>=9.0.0
Pillow>=10.0.0
paddlepaddle>=3.0.0
paddleocr>=2.8.0
openai>=1.0.0
pywin32>=306
numpy>=1.24.0
```

- [ ] **Step 2: Create requirements.txt**

```bash
# Write the file above to C:\Users\lvyang5\ocr-knowledge-agent\requirements.txt
```

- [ ] **Step 3: Write config.py**

```python
"""Configuration loader with sensible defaults."""
import json
import os
from typing import Any, Dict

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

DEFAULTS: Dict[str, Any] = {
    "capture": {
        "interval_seconds": 3,
        "max_image_width": 1920,
        "debounce_seconds": 2,
    },
    "ocr": {
        "lang": "ch",
        "use_angle_cls": True,
    },
    "filter": {
        "similarity_threshold": 0.9,
        "hash_cache_size": 1000,
    },
    "llm": {
        "provider": "openai",
        "openai": {
            "api_key": "",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o-mini",
            "max_tokens": 2000,
            "temperature": 0.3,
        },
        "ollama": {
            "base_url": "http://localhost:11434",
            "model": "qwen2.5:7b",
        },
    },
    "storage": {
        "knowledge_dir": "knowledge/topics",
        "max_file_size_kb": 50,
    },
}


def load_config() -> Dict[str, Any]:
    """Load config from JSON, filling missing keys with defaults."""
    if not os.path.exists(CONFIG_PATH):
        return DEFAULTS.copy()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        user_config = json.load(f)

    return _deep_merge(DEFAULTS.copy(), user_config)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Returns base (mutated)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def save_default_config() -> None:
    """Write default config to disk if it doesn't exist."""
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULTS, f, indent=2, ensure_ascii=False)
```

- [ ] **Step 4: Create config.json by running save_default_config**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "from config import save_default_config; save_default_config()"
```

Expected: `config.json` created with default values.

- [ ] **Step 5: Quick smoke test**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "from config import load_config; c = load_config(); print('OK:', c['capture']['interval_seconds'])"
```

Expected: `OK: 3`

- [ ] **Step 6: Initialize directory structure**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
mkdir -p knowledge/topics cache
```

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt config.py config.json .gitignore
git commit -m "feat: project skeleton with config system

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Screen Capture Module

**Files:**
- Create: `screen_capture.py`

- [ ] **Step 1: Write screen_capture.py**

```python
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
```

- [ ] **Step 2: Verify mss import works**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "import mss; from screen_capture import capture_window; print('Import OK')"
```

Expected: `Import OK` (may need `pip install mss Pillow numpy` first).

- [ ] **Step 3: Commit**

```bash
git add screen_capture.py
git commit -m "feat: screen capture module with mss + pywin32 window rect

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: OCR Engine

**Files:**
- Create: `ocr_engine.py`

- [ ] **Step 1: Write ocr_engine.py**

```python
"""PaddleOCR singleton wrapper for text extraction."""
import logging
from typing import List, Optional

from PIL import Image

logger = logging.getLogger(__name__)

_ocr_instance = None


def get_ocr(lang: str = "ch", use_angle_cls: bool = True):
    """
    Lazy-load PaddleOCR singleton. First call initialises the model.
    Subsequent calls return the cached instance.
    """
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR
        _ocr_instance = PaddleOCR(lang=lang, use_angle_cls=use_angle_cls)
        logger.info("PaddleOCR initialised (lang=%s)", lang)
    return _ocr_instance


def ocr_image(image: Image.Image, lang: str = "ch", use_angle_cls: bool = True) -> str:
    """
    Extract text from a PIL Image using PaddleOCR.

    Args:
        image: PIL Image in RGB mode.
        lang: OCR language code ('ch' for Chinese/English mixed).
        use_angle_cls: Enable angle classification for rotated text.

    Returns:
        Extracted text as a single string with lines joined by newlines.
        Returns empty string if OCR fails or finds nothing.
    """
    try:
        ocr = get_ocr(lang=lang, use_angle_cls=use_angle_cls)
        results = ocr.ocr(image, cls=True)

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
    image: Image.Image, lang: str = "ch", use_angle_cls: bool = True
) -> List[dict]:
    """
    Extract text with per-line confidence scores.

    Returns:
        List of dicts: [{"text": str, "confidence": float, "bbox": list}, ...]
        Empty list on failure.
    """
    try:
        ocr = get_ocr(lang=lang, use_angle_cls=use_angle_cls)
        results = ocr.ocr(image, cls=True)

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
```

- [ ] **Step 2: Verify import chain**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "from ocr_engine import ocr_image; print('Import OK')"
```

Expected: `Import OK` (OCR model won't load until first call).

- [ ] **Step 3: Commit**

```bash
git add ocr_engine.py
git commit -m "feat: PaddleOCR engine with singleton and confidence output

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Window Monitor

**Files:**
- Create: `window_monitor.py`

- [ ] **Step 1: Write window_monitor.py**

```python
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
```

- [ ] **Step 2: Smoke test — list visible windows**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "from window_monitor import enumerate_visible_windows; wins = enumerate_visible_windows(); print(f'Found {len(wins)} windows'); [print(f'  {t[:60]}') for _, t in wins[:5]]"
```

Expected: Lists top 5 visible windows with titles.

- [ ] **Step 3: Commit**

```bash
git add window_monitor.py
git commit -m "feat: window monitor with enumeration and state change detection

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Signal Filter

**Files:**
- Create: `signal_filter.py`

- [ ] **Step 1: Write signal_filter.py**

```python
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
```

- [ ] **Step 2: Write and run unit test**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "
from signal_filter import SignalFilter

f = SignalFilter(similarity_threshold=0.9)

# Test 1: empty text should be rejected
assert f.should_process('') == False
assert f.should_process('  ') == False

# Test 2: first text should be accepted
assert f.should_process('Hello world, this is new content about Python') == True

# Test 3: exact same text should be rejected
assert f.should_process('Hello world, this is new content about Python') == False

# Test 4: very similar text should be rejected
assert f.should_process('Hello world, this is new content about Python!') == False

# Test 5: different text should be accepted
assert f.should_process('Completely different topic about machine learning') == True

# Test 6: reset clears state
f.reset()
assert f.should_process('Hello world, this is new content about Python') == True

print('All tests passed')
"
```

Expected: `All tests passed`

- [ ] **Step 3: Commit**

```bash
git add signal_filter.py
git commit -m "feat: signal filter with SHA256 dedup and text similarity

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Storage Layer

**Files:**
- Create: `storage.py`

- [ ] **Step 1: Write storage.py**

```python
"""Knowledge base storage — read/write topic Markdown files."""
import json
import os
import re
import time
from typing import Dict, List, Optional


def _safe_filename(topic_name: str) -> str:
    """Convert a topic name to a safe filename."""
    # Replace path-unsafe characters
    safe = re.sub(r'[<>:"/\\|?*]', "-", topic_name)
    # Collapse whitespace
    safe = re.sub(r"\s+", "-", safe)
    # Trim dashes
    safe = safe.strip("-")
    return safe if safe else "unnamed-topic"


def get_topics_dir(config: dict) -> str:
    """Resolve the absolute path to the topics directory."""
    rel_path = config.get("storage", {}).get("knowledge_dir", "knowledge/topics")
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, rel_path)


def ensure_topics_dir(config: dict) -> str:
    """Ensure the topics directory exists and return its path."""
    path = get_topics_dir(config)
    os.makedirs(path, exist_ok=True)
    return path


def topic_file_path(config: dict, topic_name: str) -> str:
    """Get the full path to a topic's Markdown file."""
    topics_dir = ensure_topics_dir(config)
    filename = _safe_filename(topic_name) + ".md"
    return os.path.join(topics_dir, filename)


def list_topics(config: dict) -> List[str]:
    """
    List all existing topic names (derived from filenames).

    Returns:
        List of topic names, sorted alphabetically.
    """
    topics_dir = ensure_topics_dir(config)
    topics = []
    for fname in os.listdir(topics_dir):
        if fname.endswith(".md"):
            topic = fname[:-3].replace("-", " ")
            topics.append(topic)
    return sorted(topics)


def read_topic(config: dict, topic_name: str) -> Optional[str]:
    """
    Read the full Markdown content of a topic.

    Returns None if the topic file doesn't exist.
    """
    path = topic_file_path(config, topic_name)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def append_to_topic(
    config: dict,
    topic_name: str,
    new_content: str,
    is_new_topic: bool = False,
) -> str:
    """
    Append new content to a topic's Markdown file.

    Args:
        config: Application config dict.
        topic_name: Human-readable topic name.
        new_content: Markdown content to append.
        is_new_topic: If True, create the file with a header.

    Returns:
        The file path that was written.
    """
    path = topic_file_path(config, topic_name)
    now = time.strftime("%Y-%m-%d %H:%M")

    if is_new_topic or not os.path.exists(path):
        header = f"# {topic_name}\n\n"
        header += f"> 创建: {now} | 更新: {now} | 采集次数: 1\n\n"
        header += "## 核心概念\n\n"
        header += new_content.strip() + "\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(header)
    else:
        # Read existing, update metadata
        existing = read_topic(config, topic_name) or ""
        # Increment capture count
        updated = _increment_metadata(existing, now)
        # Append new content
        updated += "\n" + new_content.strip() + "\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(updated)

    return path


def _increment_metadata(content: str, now: str) -> str:
    """Update the metadata line in a topic file."""
    import re

    def replacer(match):
        prefix = match.group(1)
        created = match.group(2)
        count_match = re.search(r"采集次数: (\d+)", match.group(0))
        if count_match:
            count = int(count_match.group(1)) + 1
        else:
            count = 1
        return f"{prefix} 创建: {created} | 更新: {now} | 采集次数: {count}"

    # Match the metadata line: "> 创建: ... | 更新: ... | 采集次数: N"
    pattern = r"(> )(创建: \d{4}-\d{2}-\d{2} \d{2}:\d{2})(.+)"
    return re.sub(pattern, replacer, content, count=1)


def write_session_state(config: dict, state: dict) -> None:
    """Persist session state to cache/session_state.json."""
    base = os.path.dirname(os.path.abspath(__file__))
    cache_dir = os.path.join(base, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "session_state.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def read_session_state(config: dict) -> dict:
    """Read session state from cache, returning {} if not found."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "cache", "session_state.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
```

- [ ] **Step 2: Quick test — create a topic, read it back, append**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "
from storage import (
    append_to_topic, read_topic, list_topics, topic_file_path
)
import json, os

# Use a minimal config pointing to a test dir
test_config = {'storage': {'knowledge_dir': 'knowledge/topics'}}

# Clean up from any previous run
import shutil
test_dir = os.path.join(os.path.dirname(os.path.abspath('storage.py')), 'knowledge', 'topics')
if os.path.exists(test_dir):
    shutil.rmtree(os.path.dirname(test_dir))

# Test: new topic
path = append_to_topic(test_config, 'Python装饰器', '- **装饰器** — 是一个函数，接受一个函数作为参数，返回一个新函数。', is_new_topic=True)
print(f'Created: {path}')
content = read_topic(test_config, 'Python装饰器')
assert 'Python装饰器' in content
assert '装饰器' in content

# Test: append to existing
append_to_topic(test_config, 'Python装饰器', '- **@wraps** — functools.wraps 保留原函数的元数据。')
content2 = read_topic(test_config, 'Python装饰器')
assert '@wraps' in content2
assert content2.count('装饰器') >= 2  # both entries present

# Test: list topics
topics = list_topics(test_config)
assert 'Python装饰器' in topics

print('All storage tests passed')
"
```

Expected: `All storage tests passed`

- [ ] **Step 3: Commit**

```bash
git add storage.py
git commit -m "feat: storage layer with Markdown topic CRUD and session state

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: Knowledge Pipeline (LLM Integration)

**Files:**
- Create: `knowledge_pipeline.py`

- [ ] **Step 1: Write knowledge_pipeline.py**

```python
"""Knowledge pipeline — LLM-powered topic identification and summarization."""
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from storage import append_to_topic, list_topics, read_topic

logger = logging.getLogger(__name__)


def build_openai_client(config: dict):
    """Build an OpenAI client from config."""
    from openai import OpenAI

    llm_cfg = config.get("llm", {})
    openai_cfg = llm_cfg.get("openai", {})

    return OpenAI(
        api_key=openai_cfg.get("api_key", ""),
        base_url=openai_cfg.get("base_url", "https://api.openai.com/v1"),
    )


def identify_topic(
    client,
    config: dict,
    new_text: str,
    active_topic: Optional[str],
) -> Tuple[str, bool]:
    """
    Ask LLM to identify which topic this text belongs to.

    Args:
        client: OpenAI client instance.
        config: Application config.
        new_text: The new OCR text to classify.
        active_topic: The current active topic (if any).

    Returns:
        (topic_name, is_new_topic)
    """
    existing_topics = list_topics(config)
    topics_str = "\n".join(f"- {t}" for t in existing_topics) if existing_topics else "(无已有话题)"
    active_str = active_topic or "(无)"

    prompt = f"""你是一个知识库分类器。

已有话题列表：
{topics_str}

当前活跃话题：{active_str}

新文本内容：
---
{new_text[:3000]}
---

请判断这段文本属于哪个话题。
- 如果属于已有话题（优先匹配当前活跃话题），返回已有话题名
- 如果是全新话题，给出一个简洁的中文话题名（5-15字）

返回纯JSON格式（不要markdown代码块）：
{{"topic": "话题名", "is_new": false}}"""

    model = config.get("llm", {}).get("openai", {}).get("model", "gpt-4o-mini")
    max_tokens = 200

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个精准的话题分类器。只返回JSON，不要任何其他内容。"},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)
        topic = result.get("topic", "未分类")
        is_new = result.get("is_new", False)
        return topic, is_new
    except Exception as e:
        logger.error("Topic identification failed: %s", e)
        return (active_topic or "未分类", False)


def summarize_and_append(
    client,
    config: dict,
    new_text: str,
    topic_name: str,
    is_new_topic: bool,
) -> str:
    """
    Ask LLM to extract knowledge from new_text and append to the topic file.

    Returns:
        The file path that was written.
    """
    existing_content = read_topic(config, topic_name) or ""

    prompt = f"""你是知识库编辑。当前话题「{topic_name}」的已有知识：

---
{existing_content[-4000:] if existing_content else "(新话题，暂无已有内容)"}
---

新内容：
---
{new_text[:4000]}
---

请提取其中的**定义、关键概念、事实描述**，以续写方式整理为 Markdown。
要求：
- 不重复已有内容中已存在的概念
- 保持概念连贯性，能与已有知识自然衔接
- 如发现与已有内容矛盾的信息，标注 [待核实]
- 如果话题内已有 ## 核心概念、## 详细内容 等标题，请将新内容插入合适的标题下
- 只输出增量内容，不要重复输出已有知识
- 使用中文书写"""

    model = config.get("llm", {}).get("openai", {}).get("model", "gpt-4o-mini")
    max_tokens = config.get("llm", {}).get("openai", {}).get("max_tokens", 2000)
    temperature = config.get("llm", {}).get("openai", {}).get("temperature", 0.3)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个知识库编辑，擅长从文本中提取关键概念并以结构化 Markdown 形式组织。只输出增量知识内容，用中文书写。",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        new_content = response.choices[0].message.content.strip()
        return append_to_topic(config, topic_name, new_content, is_new_topic=is_new_topic)
    except Exception as e:
        logger.error("Summarization failed: %s", e)
        # Fallback: append raw text with a marker
        fallback = f"[自动采集-未总结]\n\n{new_text[:2000]}"
        return append_to_topic(config, topic_name, fallback, is_new_topic=is_new_topic)


def process_new_text(
    client,
    config: dict,
    new_text: str,
    active_topic: Optional[str],
) -> Optional[str]:
    """
    Full pipeline: identify topic → summarize → write to knowledge base.

    Args:
        client: OpenAI client.
        config: Application config.
        new_text: New OCR text to process.
        active_topic: Currently active topic name (may be None).

    Returns:
        The updated/created topic name, or None on failure.
    """
    if not new_text or not new_text.strip():
        return None

    # Step 1: Identify which topic this belongs to
    topic_name, is_new = identify_topic(client, config, new_text, active_topic)
    logger.info("Identified topic: '%s' (new=%s)", topic_name, is_new)

    # Step 2: Summarize and write
    path = summarize_and_append(client, config, new_text, topic_name, is_new)
    logger.info("Written to: %s", path)

    return topic_name
```

- [ ] **Step 2: Verify import**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
pip install openai -q
python -c "from knowledge_pipeline import process_new_text, identify_topic; print('Import OK')"
```

Expected: `Import OK`

- [ ] **Step 3: Dry-run test (without API key — should fail gracefully)**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "
from knowledge_pipeline import build_openai_client, process_new_text
import json

# Build client with no key — should still construct
client = build_openai_client({'llm': {'openai': {'api_key': 'fake', 'model': 'gpt-4o-mini'}}})
print('Client built OK')

# Try pipeline — should fail gracefully due to fake key
result = process_new_text(
    client,
    {'storage': {'knowledge_dir': 'knowledge/topics'}},
    '测试文本：Python的GIL是一个全局解释器锁。',
    None
)
print(f'Result: {result}')
"
```

Expected: Should fail gracefully (API error logged, fallback written), not crash.

- [ ] **Step 4: Commit**

```bash
git add knowledge_pipeline.py
git commit -m "feat: knowledge pipeline with LLM topic ID and summarization

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: Overlay UI

**Files:**
- Create: `overlay.py`

- [ ] **Step 1: Write overlay.py**

```python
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

        # Remove title bar (optional — comment out if you want window controls)
        # self.root.overrideredirect(True)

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
            text="🔍 等待窗口选择...",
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
            self.topic_label.config(text=f"📂 当前话题: {topic}")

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
        self.topic_label.config(text=f"📂 当前话题: {topic}")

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
```

- [ ] **Step 2: Verify import + can create window (it will flash briefly)**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "
import queue, threading, time
from overlay import Overlay

q = queue.Queue()
ov = Overlay(q)

def test():
    time.sleep(0.5)
    q.put({'type': 'status', 'text': '测试状态消息 ✓'})
    q.put({'type': 'topic', 'topic': 'Python-装饰器'})
    q.put({'type': 'stats', 'captured': 5, 'skipped': 3, 'stored': 2})
    time.sleep(1.5)
    ov.destroy()

t = threading.Thread(target=test, daemon=True)
t.start()
ov.run()
print('Overlay test complete')
"
```

Expected: A translucent window appears briefly in the top-right corner with test messages, then closes. `Overlay test complete` printed.

- [ ] **Step 3: Commit**

```bash
git add overlay.py
git commit -m "feat: tkinter transparent overlay with click-through

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 9: Main Entry Point — Wire Everything Together

**Files:**
- Create: `main.py`

- [ ] **Step 1: Write main.py**

```python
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
        self.ui_queue.put({"type": "status", "text": f"📷 监听: {title[:50]}"})

    def _pick_top_window(self) -> Optional[int]:
        """Auto-select the foreground window as target. Returns hwnd or None."""
        windows = enumerate_visible_windows()
        if not windows:
            self.ui_queue.put({"type": "status", "text": "⚠️ 未找到可见窗口"})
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
                        "text": "⚠️ 目标窗口已关闭，重新搜索...",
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
                use_angle = self.config.get("ocr", {}).get("use_angle_cls", True)
                text = ocr_image(image, lang=ocr_lang, use_angle_cls=use_angle)

                if not text:
                    self.ui_queue.put({
                        "type": "status",
                        "text": "👁️ 截屏成功，但未识别到文字",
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
                    "text": f"📝 新内容待处理 ({len(text)} 字符)",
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
                        "text": "⚠️ LLM 未配置，请设置 OpenAI API Key",
                    })
                    continue

                self.ui_queue.put({
                    "type": "status",
                    "text": f"🤖 正在总结... ({len(text)} 字符)",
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
                        "text": f"✅ 已入库: {new_topic}",
                    })

            except queue.Empty:
                continue
            except Exception as e:
                logger.exception("LLM loop error: %s", e)
                self.ui_queue.put({
                    "type": "alert",
                    "text": f"❌ LLM 错误: {str(e)[:80]}",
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
```

- [ ] **Step 2: Verify import chain (won't actually run — needs API key)**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "
from main import KnowledgeAgent
agent = KnowledgeAgent()
print('Agent created OK')
print(f'Target window: {agent.target_hwnd}')
print(f'Config loaded: capture interval = {agent.config[\"capture\"][\"interval_seconds\"]}s')
"
```

Expected: `Agent created OK` with default config values.

- [ ] **Step 3: Add .gitignore**

```text
__pycache__/
*.pyc
*.pyo
.env
knowledge/topics/*.md
cache/*.json
config.json
```

- [ ] **Step 4: Commit**

```bash
git add main.py .gitignore
git commit -m "feat: main entry point with three-thread coordination

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 10: Integration Smoke Test

**Files:**
- Create: `test_integration.py`（临时验证脚本，不提交）

- [ ] **Step 1: Write and run integration smoke test**

```bash
cd C:/Users/lvyang5/ocr-knowledge-agent
python -c "
# Integration smoke test — no API key needed
import time
from config import load_config, save_default_config
from window_monitor import enumerate_visible_windows, get_foreground_window
from screen_capture import capture_window
from ocr_engine import ocr_image
from signal_filter import SignalFilter
from storage import append_to_topic, list_topics, read_topic

config = load_config()
print('=== Integration Smoke Test ===')
print()

# 1. Config
print('[1/6] Config: OK (interval=%ss)' % config['capture']['interval_seconds'])

# 2. Window enumeration
wins = enumerate_visible_windows()
print(f'[2/6] Windows: {len(wins)} visible')

# 3. Capture foreground window
fg = get_foreground_window()
if fg and wins:
    img = capture_window(fg)
    if img:
        print(f'[3/6] Capture: OK [{img.width}x{img.height}]')

        # 4. OCR
        text = ocr_image(img)
        text_preview = text[:80].replace(chr(10), ' ') if text else '(empty)'
        print(f'[4/6] OCR: OK [{len(text)} chars] — \"{text_preview}\"')
    else:
        print('[3/6] Capture: SKIP (could not capture window)')
        print('[4/6] OCR: SKIP')
else:
    print('[3/6] Capture: SKIP (no window)')
    print('[4/6] OCR: SKIP')

# 5. Signal filter
filt = SignalFilter(similarity_threshold=0.9)
assert filt.should_process('unique text') == True
assert filt.should_process('unique text') == False  # duplicate
print('[5/6] Filter: OK (dedup working)')

# 6. Storage
path = append_to_topic(config, '测试话题', '- 测试条目', is_new_topic=True)
content = read_topic(config, '测试话题')
assert content is not None
assert '测试话题' in content
topics = list_topics(config)
assert '测试话题' in topics
print(f'[6/6] Storage: OK (topic created at {path})')

print()
print('=== All integration tests passed ===')
"
```

Expected: All 6 checks pass. OCR may show `(empty)` if foreground window has no text — that's expected.

- [ ] **Step 2: Commit final state**

```bash
git add -A
git commit -m "chore: integration smoke test pass, project scaffold complete

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Plan Summary

| Task | Component | Files | Est. Time |
|------|-----------|-------|-----------|
| 1 | Project Skeleton | `requirements.txt`, `config.py`, `config.json` | 10 min |
| 2 | Screen Capture | `screen_capture.py` | 10 min |
| 3 | OCR Engine | `ocr_engine.py` | 10 min |
| 4 | Window Monitor | `window_monitor.py` | 10 min |
| 5 | Signal Filter | `signal_filter.py` | 10 min |
| 6 | Storage Layer | `storage.py` | 10 min |
| 7 | Knowledge Pipeline | `knowledge_pipeline.py` | 15 min |
| 8 | Overlay UI | `overlay.py` | 10 min |
| 9 | Main Entry Point | `main.py`, `.gitignore` | 15 min |
| 10 | Integration Test | smoke test (manual) | 5 min |
| **Total** | | **11 files** | **~105 min** |

## Execution Order

Tasks 1-10 are designed to be run **sequentially** — each task depends on the previous one. Task 5 (Signal Filter) is self-contained and could run in parallel with Tasks 2-4. Task 10 is the final verification step that requires all modules.
