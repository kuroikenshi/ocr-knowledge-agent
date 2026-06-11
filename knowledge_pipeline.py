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
