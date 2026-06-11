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
