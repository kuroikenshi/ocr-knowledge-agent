# How to Use

## 启动

```bash
cd ocr-knowledge-agent
python web_ui.py
```

打开浏览器访问 **http://localhost:8088**

> 首次启动需要预加载 OCR 模型，约 **15 秒**。页面标题旁会显示闪烁的 `loading OCR...`，加载完成后变为绿色 `ready`，Capture 按钮也会从禁用变为可用。

## 使用

1. 切换到你要阅读的窗口（浏览器、PDF、文档都可以）
2. 按 **Ctrl+Alt+Shift+C**，或点网页上的 **Capture** 按钮
3. 网页会实时出现一条新记录，包含：
   - 截图缩略图（点击放大，按 Esc 或点 ✕ 关闭）
   - 截图时间（精确到秒）
   - OCR 识别出的文字内容
4. 重复以上步骤，所有记录累积在列表中

## 状态说明

| 状态 | 含义 |
|------|------|
| `Capturing...` | 正在截屏 |
| `OCR running...` | 正在识别文字 |
| `Done` | 识别完成，文字已显示 |
| `Failed` | 截图失败（窗口无效等） |

## 其他命令

```bash
# 只识别+红框标注（不启动 Web）
python ocr_debug_overlay.py

# 运行自动化验证
python test_self_verify.py

# 启动完整 Agent（需要 OpenAI Key）
python main.py
```

## 配置

编辑 `config.json`（首次运行自动生成）:

```json
{
  "capture": {
    "interval_seconds": 3,
    "max_image_width": 1920
  },
  "ocr": {
    "lang": "ch",
    "confidence_threshold": 0.3
  },
  "llm": {
    "openai": {
      "api_key": "你的Key",
      "model": "gpt-4o-mini"
    }
  }
}
```

配置 OpenAI Key 后，`main.py` 会自动总结截图内容并写入知识库。
