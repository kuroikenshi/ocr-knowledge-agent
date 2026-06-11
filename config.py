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
        "use_doc_orientation_classify": True,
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
