# OCR Knowledge Agent

> 持续观察屏幕内容，自动提取知识，构建结构化个人知识库

## 这是什么

一个运行在 Windows 上的**个人学习助手**。你指定一个窗口（浏览器、PDF阅读器、视频播放器等），Agent 持续观察窗口内的文字变化，智能过滤噪音，提取关键概念和定义，按话题归并成结构化的 Markdown 知识库。

## 和 question-answer-tool 的区别

| | question-answer-tool | OCR Knowledge Agent |
|---|---|---|
| 目标 | 快速答选择题 | 持续积累知识 |
| 粒度 | 每题独立 | 跨时间追踪同一话题 |
| 输出 | 单次答案（A/B/C/D） | 持续更新的结构化知识库 |
| 智能 | 正则匹配选项 | 多路信号过滤 + LLM 语义归并 |

## 架构概览

```
窗口监控 → 截屏 → OCR → 智能过滤 → 话题识别 → 总结续写 → Markdown 知识库
```

- **Window Monitor**: 监听滚动条/窗口变化，智能决定何时采集
- **Screen Capture**: mss 截取指定窗口
- **OCR Engine**: PaddleOCR 中文/英文混合识别
- **Signal Filter**: 三层过滤（哈希去重 → 文本相似度 → 语义判断），避免无效 LLM 调用
- **Knowledge Pipeline**: LLM 提取概念、识别话题、续写知识库

## 知识库结构

```
knowledge/
├── topics/
│   ├── 机器学习-损失函数.md
│   ├── Python-装饰器.md
│   └── ...
├── meta.json
└── index.json
```

每篇话题文件持续更新，后续可对接 RAG 和向量检索。

## 技术栈

- **截屏**: mss
- **OCR**: PaddleOCR
- **窗口 API**: pywin32
- **LLM**: OpenAI API（Phase 1）→ Ollama（Phase 3）
- **存储**: Markdown 文件

## 当前状态

📐 **Phase 1 — 设计阶段**，详见 [设计规格书](docs/specs/2026-06-11-design.md)

## 路线图

1. **Phase 1** — 半自动验证：手动指定窗口 + 智能过滤 + OpenAI 总结 → Markdown
2. **Phase 2** — 减少人工干预，优化过滤精度
3. **Phase 3** — 全自动 + 本地 Ollama + 向量数据库 RAG
