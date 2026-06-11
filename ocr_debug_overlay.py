"""
OCR 识别结果可视化 — 在屏幕上用 1px 红框实时标注所有识别到的文字区域。

触发方式: 全局热键 Ctrl+Alt+Shift+C
退出: Esc 键（窗口聚焦时）或 Ctrl+C（终端）

原理:
  1. 截取当前前台窗口 → PaddleOCR 识别文字 + 坐标
  2. 全屏透明 Canvas 窗口（鼠标穿透）
  3. 将 OCR 返回的 bbox 坐标映射到屏幕坐标 → 画 1px 红框
"""
import ctypes
import threading
import tkinter as tk
from typing import List, Optional, Tuple

import mss
import numpy as np
from PIL import Image

# ── Win32 常量和函数 ──────────────────────────────────────────

user32 = ctypes.windll.user32

# RegisterHotKey / UnregisterHotKey
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
WM_HOTKEY = 0x0312
VK_C = 0x43

# 扩展窗口样式
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

# PaddleOCR 单例
_ocr_instance = None


def get_ocr(lang: str = "ch"):
    """Lazy-load PaddleOCR v3 单例。"""
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR
        _ocr_instance = PaddleOCR(
            use_textline_orientation=False,
            lang=lang,
            enable_mkldnn=False,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
        )
    return _ocr_instance


def get_window_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """获取窗口客户区的屏幕坐标 (left, top, right, bottom)。"""
    from ctypes import wintypes

    if not user32.IsWindow(hwnd):
        return None
    if not user32.IsWindowVisible(hwnd):
        return None
    if user32.IsIconic(hwnd):
        return None

    client_rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(client_rect))

    pt = wintypes.POINT()
    pt.x = 0
    pt.y = 0
    user32.ClientToScreen(hwnd, ctypes.byref(pt))

    left = pt.x
    top = pt.y
    right = pt.x + (client_rect.right - client_rect.left)
    bottom = pt.y + (client_rect.bottom - client_rect.top)
    return (left, top, right, bottom)


def capture_foreground_window() -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """截取前台窗口客户区，返回 (PIL Image, (left, top, width, height))。"""
    hwnd = user32.GetForegroundWindow()
    rect = get_window_rect(hwnd)
    if rect is None:
        raise RuntimeError("无法获取前台窗口区域")

    left, top, right, bottom = rect
    width = right - left
    height = bottom - top

    if width <= 0 or height <= 0:
        raise RuntimeError("窗口尺寸无效")

    monitor = {"left": left, "top": top, "width": width, "height": height}
    with mss.mss() as sct:
        screenshot = sct.grab(monitor)
        img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

    return img, (left, top, width, height)


class OCRDebugOverlay:
    """
    全屏透明叠加层，绘制 OCR 红框。

    全局热键 Ctrl+Alt+Shift+C 触发 OCR 捕获。
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("OCR Debug — Ctrl+Alt+Shift+C 触发")

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        self.root.geometry(f"{screen_w}x{screen_h}+0+0")

        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.55)
        self.root.configure(bg="black")

        # 鼠标穿透
        hwnd_tk = ctypes.windll.user32.GetParent(self.root.winfo_id())
        style = ctypes.windll.user32.GetWindowLongW(hwnd_tk, -20)
        ctypes.windll.user32.SetWindowLongW(
            hwnd_tk, -20,
            style | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        )

        self.canvas = tk.Canvas(
            self.root, width=screen_w, height=screen_h,
            bg="black", highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # 底部提示条
        tip_y = screen_h - 55
        self.tip_bg = self.canvas.create_rectangle(
            0, tip_y - 5, screen_w, tip_y + 35,
            fill="#000000", outline="", stipple="",
        )
        self.tip_text = self.canvas.create_text(
            screen_w // 2, tip_y + 15,
            text="Ctrl+Alt+Shift+C  触发 OCR 识别  |  Esc 退出",
            fill="#00ff88", font=("Microsoft YaHei", 13, "bold"),
        )

        # 绑定 Esc
        self.root.bind("<Escape>", lambda e: self.destroy())

        # 注册全局热键 Ctrl+Alt+Shift+C
        self._register_hotkey()

    def _register_hotkey(self) -> None:
        """注册 Win32 全局热键 Ctrl+Alt+Shift+C (id=1)。"""
        hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
        mods = MOD_CONTROL | MOD_ALT | MOD_SHIFT
        ok = user32.RegisterHotKey(hwnd, 1, mods, VK_C)
        if not ok:
            print("⚠️ 热键注册失败（可能被其他程序占用 Ctrl+Alt+Shift+C）")
        else:
            print("✅ 全局热键已注册: Ctrl+Alt+Shift+C")

        # 拦截 WM_HOTKEY 消息
        self.root.bind("<<Hotkey-1>>", lambda e: self._async_refresh())

    def _poll_hotkey(self) -> None:
        """轮询 Windows 消息队列中的 WM_HOTKEY，转发为 tkinter 事件。"""
        try:
            msg = ctypes.wintypes.MSG()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            # PeekMessage: 非阻塞检查
            while user32.PeekMessageW(ctypes.byref(msg), hwnd, 0, 0, 0x0001):  # PM_REMOVE
                if msg.message == WM_HOTKEY and msg.wParam == 1:
                    self.root.event_generate("<<Hotkey-1>>", when="tail")
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            pass
        self.root.after(50, self._poll_hotkey)

    def _async_refresh(self) -> None:
        """在后台线程中执行 OCR，避免阻塞 UI。"""
        # 显示"处理中"
        self.canvas.delete("bbox")
        self.canvas.itemconfig(self.tip_text, text="🔄 OCR 识别中...", fill="#ffff00")
        thread = threading.Thread(target=self._do_ocr, daemon=True)
        thread.start()

    def _do_ocr(self) -> None:
        """后台执行：截屏→OCR→回主线程绘制。"""
        try:
            img, (left, top, win_w, win_h) = capture_foreground_window()
        except RuntimeError as e:
            self.root.after(0, lambda: self._show_error(str(e)))
            return

        # OCR (v3 API)
        try:
            ocr = get_ocr(lang="ch")
            raw = ocr.predict(np.array(img))
        except Exception as e:
            self.root.after(0, lambda: self._show_error(f"OCR 错误: {e}"))
            return

        if not raw:
            self.root.after(0, lambda: self._show_result(0, "⚠️ 未识别到文字"))
            return

        # v3 format: raw[0] is dict with rec_texts, rec_scores, rec_polys
        r = raw[0]
        texts = r.get("rec_texts", [])
        polys = r.get("rec_polys", [])

        # 提取有效的 bbox（过滤空文本）
        bboxes: List[list] = []
        for i, text in enumerate(texts):
            if text and text.strip() and i < len(polys):
                bboxes.append(polys[i])

        if not bboxes:
            self.root.after(0, lambda: self._show_result(0, "⚠️ 未识别到文字"))
            return

        # 缩放比例
        scale_x = win_w / img.width if img.width != win_w else 1.0
        scale_y = win_h / img.height if img.height != win_h else 1.0

        # 回主线程绘制
        self.root.after(0, lambda: self._draw_bboxes(bboxes, left, top, scale_x, scale_y))

    def _draw_bboxes(
        self,
        bboxes: List[list],
        left: int,
        top: int,
        scale_x: float,
        scale_y: float,
    ) -> None:
        """在主线程 Canvas 上绘制 1px 红框。"""
        self.canvas.delete("bbox")

        for bbox in bboxes:
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x1 = min(xs) * scale_x + left
            y1 = min(ys) * scale_y + top
            x2 = max(xs) * scale_x + left
            y2 = max(ys) * scale_y + top

            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline="#ff0000",
                width=1,
                tag="bbox",
            )

        count = len(bboxes)
        self.canvas.itemconfig(
            self.tip_text,
            text=f"✅ {count} 个文字区域  |  Ctrl+Alt+Shift+C 重新识别  |  Esc 退出",
            fill="#00ff88",
        )
        # 红框自动消失
        self.root.after(8000, lambda: self._fade_bboxes())

    def _fade_bboxes(self) -> None:
        """让红框逐渐透明后删除（避免一直遮挡屏幕）。"""
        self.canvas.delete("bbox")
        self.canvas.itemconfig(
            self.tip_text,
            text="Ctrl+Alt+Shift+C  触发 OCR 识别  |  Esc 退出",
            fill="#00ff88",
        )

    def _show_result(self, count: int, msg: str) -> None:
        """显示结果消息。"""
        self.canvas.delete("bbox")
        fill = "#00ff88" if count > 0 else "#ff8800"
        self.canvas.itemconfig(self.tip_text, text=msg, fill=fill)
        if count == 0:
            self.root.after(3000, self._fade_bboxes)

    def _show_error(self, msg: str) -> None:
        """显示错误消息。"""
        self.canvas.delete("bbox")
        self.canvas.itemconfig(self.tip_text, text=f"❌ {msg}", fill="#ff4444")
        self.root.after(3000, self._fade_bboxes)

    def run(self) -> None:
        """启动 UI 主循环 + 热键轮询。"""
        self._poll_hotkey()
        self.root.mainloop()

    def destroy(self) -> None:
        """清理退出。"""
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            user32.UnregisterHotKey(hwnd, 1)
        except Exception:
            pass
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    print("=" * 55)
    print("  OCR Debug Overlay — 红框标注识别到的文字")
    print("  Ctrl+Alt+Shift+C  = 触发 OCR 截屏识别")
    print("  Esc (窗口聚焦时)   = 退出")
    print("=" * 55)
    app = OCRDebugOverlay()
    app.run()
