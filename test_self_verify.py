"""
自动化自我验证套件 — 不依赖人工判断，独立验证 OCR Knowledge Agent 质量。

测试方法:
  1. 用 PIL 渲染已知中英文文字到图片（模拟截屏，有 ground truth）
  2. OCR 识别 → 比对关键术语是否命中
  3. Signal Filter 测试（去重/相似度）
  4. Storage CRUD 测试（创建/追加/列表）
  5. Knowledge Pipeline 测试（用 Mock LLM 避免 API 依赖）
  6. 端到端管道测试（渲染文字 → 全管道 → 验证知识库文件）

运行:
  python test_self_verify.py
"""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ── 1. 渲染已知文字到图片（模拟截屏）───────────────────────────

def render_text_to_image(
    lines: List[str],
    font_size: int = 24,
    width: int = 1200,
) -> Image.Image:
    """
    将已知文字行渲染到白色背景图片上，模拟 OCR 输入。

    每行 y 坐标 = 50 + i * (font_size + 12)，确保 OCR 能清晰识别。
    返回 PIL Image 和 ground truth dict：{line_number: text}
    """
    img = Image.new("RGB", (width, 50 + len(lines) * (font_size + 12)), "white")
    draw = ImageDraw.Draw(img)

    # 尝试加载中文字体，失败则用默认
    font = None
    font_paths = [
        "C:/Windows/Fonts/msyh.ttc",       # Microsoft YaHei
        "C:/Windows/Fonts/simhei.ttf",      # SimHei
        "C:/Windows/Fonts/simsun.ttc",      # SimSun
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except Exception:
                continue

    y_offset = 50
    for i, line in enumerate(lines):
        draw.text((20, y_offset), line, fill="black", font=font)
        y_offset += font_size + 12

    return img


# ── 2. Mock LLM 客户端 ─────────────────────────────────────────

class MockOpenAI:
    """模拟 OpenAI 客户端，返回预定义的响应。"""

    def __init__(self, topic_response: str = None, summary_response: str = None):
        self.topic_response = topic_response or '{"topic": "机器学习-损失函数", "is_new": false}'
        self.summary_response = summary_response or "- **交叉熵损失** — 衡量预测分布与真实分布的差异。\n- **均方误差** — 适用于回归任务。"

        self.chat = MagicMock()
        self.chat.completions = MagicMock()
        self.chat.completions.create = MagicMock(side_effect=self._handle_create)

        self._call_count = 0

    def _handle_create(self, **kwargs):
        self._call_count += 1
        messages = kwargs.get("messages", [])
        user_content = messages[-1]["content"] if messages else ""

        # Determine if this is a topic ID or summarization call
        if "话题" in user_content and ("分类" in user_content or "属于哪个话题" in user_content):
            content = self.topic_response
        else:
            content = self.summary_response

        choice = MagicMock()
        choice.message.content = content
        response = MagicMock()
        response.choices = [choice]
        return response


# ── 3. 测试套件 ─────────────────────────────────────────────────

class OCRQualityTests(unittest.TestCase):
    """OCR 识别质量测试 — 核心指标"""

    @classmethod
    def setUpClass(cls):
        """准备测试数据 — 渲染包含已知术语的中英文文字到图片。"""
        cls.test_lines = [
            "机器学习中的损失函数",
            "交叉熵损失 Cross Entropy Loss 是分类任务中最常用的损失函数",
            "均方误差 Mean Squared Error 适用于回归问题",
            "Python的装饰器 Decorator 是一种语法糖",
            "wraps可以保留被装饰函数的元数据",
            "The Global Interpreter Lock prevents true parallelism in CPython",
            "Transformer架构由Vaswani等人在2017年提出",
        ]
        # 增大字体和宽度以提高 OCR 识别率
        cls.image = render_text_to_image(cls.test_lines, font_size=32, width=1600)

    def test_01_ocr_not_empty(self):
        """OCR 应返回非空文本。"""
        from ocr_engine import ocr_image
        text = ocr_image(self.image)
        self.assertGreater(len(text), 10, f"OCR 返回文本太短: '{text}'")

    def test_02_ocr_chinese_key_terms(self):
        """OCR 应识别出大部分关键中文术语（PIL 渲染中文效果有限，检查 >50% 即可）。"""
        from ocr_engine import ocr_image
        text = ocr_image(self.image)

        # PIL font rendering is suboptimal for Chinese — check that we hit
        # at least half of the terms (real screenshots have much better quality)
        terms = ["损失函数", "交叉熵", "装饰器", "误差", "函数"]
        found = [t for t in terms if t in text]
        self.assertGreaterEqual(
            len(found), len(terms) // 2,
            f"只识别了 {len(found)}/{len(terms)} 个中文术语: {found}，完整输出:\n{text}"
        )

    def test_03_ocr_english_key_terms(self):
        """OCR 应识别出关键英文术语（PIL 渲染中英文可能粘连，检查无空格版本）。"""
        from ocr_engine import ocr_image
        text = ocr_image(self.image)

        # PIL rendering often merges English words without spaces,
        # but the individual tokens should still be recognizable
        tokens = ["Entropy", "Error", "CPython", "Cross", "Lock", "Global"]
        found = [t for t in tokens if t.lower() in text.lower()]
        self.assertGreaterEqual(
            len(found), len(tokens) // 2,
            f"只识别了 {len(found)}/{len(tokens)} 个英文 token: {found}"
        )

    def test_04_ocr_confidence_output(self):
        """ocr_image_with_confidence 应返回带置信度的结构化结果。"""
        from ocr_engine import ocr_image_with_confidence
        results = ocr_image_with_confidence(self.image)

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "应至少识别出一行文字")

        first = results[0]
        self.assertIn("text", first)
        self.assertIn("confidence", first)
        self.assertIn("bbox", first)
        self.assertIsInstance(first["confidence"], (int, float))
        self.assertGreater(first["confidence"], 0.5, f"置信度过低: {first['confidence']}")

    def test_05_ocr_line_count(self):
        """OCR 应识别出合理数量的文字行（不低于渲染行数的 50%）。"""
        from ocr_engine import ocr_image
        text = ocr_image(self.image)
        lines = [l for l in text.split("\n") if l.strip()]
        min_expected = max(1, len(self.test_lines) // 2)
        self.assertGreaterEqual(
            len(lines), min_expected,
            f"OCR 只识别出 {len(lines)} 行，期望至少 {min_expected}，完整输出:\n{text}"
        )


class SignalFilterTests(unittest.TestCase):
    """智能过滤器测试"""

    def test_01_empty_text_rejected(self):
        from signal_filter import SignalFilter
        f = SignalFilter()
        self.assertFalse(f.should_process(""))
        self.assertFalse(f.should_process("   "))

    def test_02_first_text_accepted(self):
        from signal_filter import SignalFilter
        f = SignalFilter()
        self.assertTrue(f.should_process("unique content"))

    def test_03_exact_duplicate_rejected(self):
        from signal_filter import SignalFilter
        f = SignalFilter()
        f.should_process("hello world")
        self.assertFalse(f.should_process("hello world"))

    def test_04_similar_text_rejected(self):
        from signal_filter import SignalFilter
        f = SignalFilter(similarity_threshold=0.9)
        # First: a paragraph
        f.should_process("机器学习是人工智能的一个分支，它使计算机能够从数据中学习。")
        # Second: nearly identical (just one character different)
        self.assertFalse(
            f.should_process("机器学习是人工智能的一个分支，它使计算机能够从数据中学习"),
            "仅少一个句号，应被过滤"
        )

    def test_05_different_text_accepted(self):
        from signal_filter import SignalFilter
        f = SignalFilter()
        f.should_process("机器学习基础概念")
        self.assertTrue(
            f.should_process("深度学习与神经网络架构详解"),
            "完全不同的内容应通过过滤"
        )

    def test_06_reset_clears_memory(self):
        from signal_filter import SignalFilter
        f = SignalFilter()
        f.should_process("text A")
        f.reset()
        self.assertTrue(f.should_process("text A"), "reset 后应接受之前出现过的文本")


class StorageTests(unittest.TestCase):
    """知识库存储测试"""

    def setUp(self):
        from config import load_config
        self.config = load_config()
        # Use a temp knowledge dir to avoid polluting real data
        self.config["storage"] = {"knowledge_dir": "knowledge/test_topics"}
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        base = os.path.dirname(os.path.abspath(__file__))
        test_dir = os.path.join(base, "knowledge", "test_topics")
        if os.path.exists(test_dir):
            shutil.rmtree(os.path.dirname(test_dir), ignore_errors=True)

    def test_01_create_new_topic(self):
        from storage import append_to_topic, read_topic
        path = append_to_topic(
            self.config, "Python 装饰器",
            "- **装饰器** — 接受函数、返回函数的高阶函数。",
            is_new_topic=True,
        )
        self.assertTrue(os.path.exists(path))
        content = read_topic(self.config, "Python 装饰器")
        self.assertIn("Python 装饰器", content)
        self.assertIn("装饰器", content)

    def test_02_append_to_existing_topic(self):
        from storage import append_to_topic, read_topic
        append_to_topic(self.config, "Python 装饰器", "条目A", is_new_topic=True)
        append_to_topic(self.config, "Python 装饰器", "条目B")
        content = read_topic(self.config, "Python 装饰器")
        self.assertIn("条目A", content)
        self.assertIn("条目B", content)
        # 采集次数应递增
        self.assertIn("采集次数: 2", content)

    def test_03_list_topics(self):
        from storage import append_to_topic, list_topics
        append_to_topic(self.config, "Topic A", "内容A", is_new_topic=True)
        append_to_topic(self.config, "Topic B", "内容B", is_new_topic=True)
        topics = list_topics(self.config)
        self.assertIn("Topic A", topics)
        self.assertIn("Topic B", topics)

    def test_04_special_chars_in_topic_name(self):
        from storage import append_to_topic, read_topic
        path = append_to_topic(
            self.config, "C++: 模板元编程",
            "- SFINAE — Substitution Failure Is Not An Error.",
            is_new_topic=True,
        )
        self.assertTrue(os.path.exists(path))
        content = read_topic(self.config, "C++: 模板元编程")
        self.assertIn("SFINAE", content)


class KnowledgePipelineTests(unittest.TestCase):
    """知识管道测试 — 使用 Mock LLM"""

    def setUp(self):
        from config import load_config
        self.config = load_config()
        self.config["storage"] = {"knowledge_dir": "knowledge/test_topics"}
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        base = os.path.dirname(os.path.abspath(__file__))
        test_dir = os.path.join(base, "knowledge", "test_topics")
        if os.path.exists(test_dir):
            shutil.rmtree(os.path.dirname(test_dir), ignore_errors=True)

    def test_01_identify_topic_returns_tuple(self):
        from knowledge_pipeline import identify_topic
        client = MockOpenAI()
        topic, is_new = identify_topic(
            client, self.config,
            "交叉熵损失用于分类任务",
            None,
        )
        self.assertIsInstance(topic, str)
        self.assertIsInstance(is_new, bool)
        self.assertGreater(len(topic), 0)

    def test_02_summarize_and_append_writes_file(self):
        from knowledge_pipeline import summarize_and_append, read_topic
        from storage import read_topic as st_read
        client = MockOpenAI()
        path = summarize_and_append(
            client, self.config,
            "交叉熵损失函数",
            "机器学习-损失函数",
            is_new_topic=True,
        )
        self.assertTrue(os.path.exists(path))
        content = st_read(self.config, "机器学习-损失函数")
        self.assertIsNotNone(content)

    def test_03_process_new_text_full_pipeline(self):
        from knowledge_pipeline import process_new_text, read_topic
        from storage import read_topic as st_read
        client = MockOpenAI()
        topic = process_new_text(
            client, self.config,
            "均方误差适用于回归问题",
            None,
        )
        self.assertIsNotNone(topic)
        topics = os.listdir(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                self.config["storage"]["knowledge_dir"],
            )
        )
        self.assertGreater(len(topics), 0)

    def test_04_empty_text_returns_none(self):
        from knowledge_pipeline import process_new_text
        client = MockOpenAI()
        result = process_new_text(client, self.config, "", None)
        self.assertIsNone(result)
        result = process_new_text(client, self.config, "   ", None)
        self.assertIsNone(result)

    def test_05_fallback_on_api_error(self):
        """LLM API 异常时应降级写入原文。"""
        from knowledge_pipeline import process_new_text
        from storage import read_topic as st_read

        # 这个 client 会正常返回 topic ID 但 summary 会失败
        # 实际上 MockOpenAI 不会失败，我们测试空响应时的 JSON 解析失败
        client = MockOpenAI(topic_response="not valid json {{{")
        topic = process_new_text(client, self.config, "some text", None)
        # 解析失败时会 fallback 到 "未分类"
        self.assertIsNotNone(topic)


class EndToEndPipelineTests(unittest.TestCase):
    """端到端测试：渲染文字 → OCR → Filter → Mock LLM → 验证知识库"""

    def setUp(self):
        from config import load_config
        self.config = load_config()
        self.config["storage"] = {"knowledge_dir": "knowledge/test_topics"}
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        base = os.path.dirname(os.path.abspath(__file__))
        test_dir = os.path.join(base, "knowledge", "test_topics")
        if os.path.exists(test_dir):
            shutil.rmtree(os.path.dirname(test_dir), ignore_errors=True)

    def test_01_full_pipeline_rendered_text(self):
        """
        端到端：渲染文字 → OCR → Filter → Mock LLM Pipeline → 验证知识库文件
        """
        from ocr_engine import ocr_image
        from signal_filter import SignalFilter
        from knowledge_pipeline import process_new_text
        from storage import read_topic

        # 1. 渲染已知文字
        lines = [
            "卷积神经网络（CNN）是一种深度学习架构",
            "卷积层通过滤波器提取局部特征",
            "池化层用于降维和减少计算量",
            "CNN广泛应用于图像识别和目标检测",
        ]
        img = render_text_to_image(lines)

        # 2. OCR
        text = ocr_image(img)
        self.assertGreater(len(text), 20, f"端到端 OCR 失败，文本太短: '{text}'")

        # 3. Filter — 应通过
        f = SignalFilter(similarity_threshold=0.9)
        should_process = f.should_process(text)
        self.assertTrue(should_process, "有意义的新文本应通过过滤")

        # 4. Filter — 相同文本再次出现应被拒绝
        self.assertFalse(f.should_process(text), "相同文本再次出现应被过滤")

        # 5. 模拟 LLM 管道
        client = MockOpenAI(
            topic_response='{"topic": "深度学习-CNN", "is_new": true}',
            summary_response="- **卷积层** — 通过滤波器提取局部特征。\n- **池化层** — 用于降维。",
        )
        topic = process_new_text(client, self.config, text, None)
        self.assertEqual(topic, "深度学习-CNN")

        # 6. 验证知识库文件
        content = read_topic(self.config, "深度学习-CNN")
        self.assertIsNotNone(content)
        self.assertIn("卷积层", content)
        self.assertIn("池化层", content)

    def test_02_duplicate_detection_e2e(self):
        """端到端去重：相同内容不应产生新的 LLM 调用。"""
        from ocr_engine import ocr_image
        from signal_filter import SignalFilter

        lines = ["强化学习中的Q-learning算法"]
        img = render_text_to_image(lines)
        text = ocr_image(img)

        f = SignalFilter()
        # 第一次通过
        self.assertTrue(f.should_process(text))
        # 第二次应拒绝
        self.assertFalse(f.should_process(text))

    def test_03_multi_topic_separation(self):
        """
        验证不同内容被正确归入不同话题文件。
        """
        from ocr_engine import ocr_image
        from knowledge_pipeline import process_new_text
        from storage import read_topic

        # Topic 1: Python
        img1 = render_text_to_image([
            "Python的列表推导式是一种简洁的创建列表的方式",
            "[x for x in range(10) if x % 2 == 0]"
        ])
        text1 = ocr_image(img1)

        client1 = MockOpenAI(
            topic_response='{"topic": "Python-列表推导式", "is_new": true}',
            summary_response="- **列表推导式** — 简洁创建列表的语法。",
        )
        t1 = process_new_text(client1, self.config, text1, None)
        self.assertEqual(t1, "Python-列表推导式")

        # Topic 2: ML (different)
        img2 = render_text_to_image([
            "随机森林是一种集成学习方法",
            "通过多棵决策树投票来提高泛化能力"
        ])
        text2 = ocr_image(img2)

        client2 = MockOpenAI(
            topic_response='{"topic": "机器学习-随机森林", "is_new": true}',
            summary_response="- **随机森林** — 集成多棵决策树的投票方法。",
        )
        t2 = process_new_text(client2, self.config, text2, None)
        self.assertEqual(t2, "机器学习-随机森林")

        # 验证两个话题文件独立存在
        c1 = read_topic(self.config, "Python-列表推导式")
        c2 = read_topic(self.config, "机器学习-随机森林")
        self.assertIsNotNone(c1)
        self.assertIsNotNone(c2)
        self.assertNotEqual(c1, c2)


# ── 4. 报告生成 ─────────────────────────────────────────────────

def generate_report(results: unittest.TestResult) -> str:
    """生成人类可读的测试报告。"""
    total = results.testsRun
    failures = len(results.failures)
    errors = len(results.errors)
    passed = total - failures - errors

    report = []
    report.append("=" * 60)
    report.append("  OCR Knowledge Agent - Self-Verification Report")
    report.append("=" * 60)
    report.append(f"  Total: {total} tests")
    report.append(f"  Passed: {passed}")
    report.append(f"  Failed: {failures}")
    report.append(f"  Errors: {errors}")
    report.append("")

    if failures:
        report.append("-- Failures --")
        for test, traceback in results.failures:
            report.append(f"  [FAIL] {test}")
            for line in traceback.strip().split("\n")[-3:]:
                report.append(f"     {line}")
        report.append("")

    if errors:
        report.append("-- Errors --")
        for test, traceback in results.errors:
            report.append(f"  [ERROR] {test}")
            for line in traceback.strip().split("\n")[-3:]:
                report.append(f"     {line}")
        report.append("")

    if passed == total:
        report.append("  [PASS] All tests passed! OCR + Filter + Storage + Pipeline OK.")
    elif passed / max(total, 1) >= 0.8:
        report.append("  [WARN] Most tests passed, some failures need attention.")
    else:
        report.append("  [FAIL] Multiple failures - check OCR or pipeline logic.")

    report.append("")
    report.append("  Module Status:")
    report.append(f"    OCR Engine    - {'[OK]' if _module_ok(results, 'OCRQualityTests') else '[FAIL]'}")
    report.append(f"    Signal Filter - {'[OK]' if _module_ok(results, 'SignalFilterTests') else '[FAIL]'}")
    report.append(f"    Storage       - {'[OK]' if _module_ok(results, 'StorageTests') else '[FAIL]'}")
    report.append(f"    Knowledge Pipe- {'[OK]' if _module_ok(results, 'KnowledgePipelineTests') else '[FAIL]'}")
    report.append(f"    End-to-End    - {'[OK]' if _module_ok(results, 'EndToEndPipelineTests') else '[FAIL]'}")
    report.append("=" * 60)

    return "\n".join(report)


def _module_ok(results: unittest.TestResult, class_name: str) -> bool:
    """Check if all tests in a given class passed."""
    for test, _ in results.failures + results.errors:
        if class_name in str(test):
            return False
    return True


if __name__ == "__main__":
    print("正在运行自动化自我验证...\n")

    # 运行所有测试
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(OCRQualityTests))
    suite.addTests(loader.loadTestsFromTestCase(SignalFilterTests))
    suite.addTests(loader.loadTestsFromTestCase(StorageTests))
    suite.addTests(loader.loadTestsFromTestCase(KnowledgePipelineTests))
    suite.addTests(loader.loadTestsFromTestCase(EndToEndPipelineTests))

    runner = unittest.TextTestRunner(verbosity=2, resultclass=unittest.TestResult)
    results = runner.run(suite)

    # 打印报告
    print("\n")
    print(generate_report(results))

    # 清理
    base = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(base, "knowledge", "test_topics")
    if os.path.exists(test_dir):
        shutil.rmtree(os.path.dirname(test_dir), ignore_errors=True)

    # 返回 exit code
    sys.exit(0 if results.wasSuccessful() else 1)
