#!/usr/bin/env python3
"""WordCam · 拍照学单词 — 松果CAM (MaixCAM2, MaixPy 4.12.6)

流程：
  实时预览（顶部清晰度条，提示拧镜头对焦）
    → 触摸「拍照」：关摄像头、送一帧 JPEG 给 MiniCPM-V
    → 模型只找出画面里面积最大的物体，返回英文单词 + 中文
    → VoxCPM2 合成这个单词的读音（SSE 流式 WAV）
    → aplay 从板载扬声器播出，同屏显示单词/中文/音标

MAP Key：/root/.wordcam_key（或环境变量 MODELBEST_API_KEY）。
依赖：MaixPy 自带 camera/display/touchscreen/image + 板子自带 cv2（对焦清晰度）+ aplay。
"""
import base64
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
from maix import app, camera, display, image, touchscreen

# ---------------------------------------------------------------- 配置
API_ORIGIN = "https://api.modelbest.cn"
VISION_MODEL = os.environ.get("WORDCAM_VISION_MODEL", "MiniCPM-V-4.7-1B")
TTS_MODEL = "VoxCPM2"
KEY_FILE = Path(os.environ.get("WORDCAM_KEY_FILE", "/root/.wordcam_key"))
FONT_PATH = "/maixapp/share/font/SourceHanSansCN-Regular.otf"
BUSY_FILE = Path("/maixapp/modelbest/run/busy")
AUDIO_DEV = "plughw:0,1"          # MaixCAM2 板载扬声器（aplay 设备）

CAM_W, CAM_H = 640, 480
TAP_SLEEP_S = 0.01                  # 触摸轮询间隔（结果/错误页空闲只轮询触摸，不重绘）
FOCUS_EVERY_S = 0.18               # 清晰度计算频率
WARMUP_S = 1.3                     # 摄像头初始化后等自动曝光稳定（之前读到的是彩噪，同预装 AE_SETTLE_S=1.2）
AUTO_ARM_S = 0.6                   # 曝光稳定后再等 0.6s 才允许自动拍照（留时间摆好物体）
AUTO_HOLD_S = 0.7                  # 清晰度达标并保持 0.7s 后自动拍照
AUTO_MIN_SCORE = 18.0              # 清晰度绝对下限（Laplacian 方差）：失焦/画面太平时低于它不自动拍
AUTO_RATIO = 0.90                  # 当前清晰度需达到近期峰值（0.995 衰减）的 90%

PROMPT = (
    "找出这张照片里「占据画面面积最大」的那个实物物体（不要选墙、地板、桌面、天空等背景），"
    "给出它最简单的英文名词（单数）、中文意思，以及一句简单易懂的英文例句（小学水平，不超过 8 个词，句中要包含这个单词）。\n"
    '只输出 JSON，不要任何其他文字，每个值都要用英文双引号包住：{"en": "英文单词", "zh": "中文意思", "sentence": "This is a ..."}\n'
    '如果画面里没有可识别的实物，输出 {"en": "", "zh": "", "sentence": ""}。'
)

# ---------------------------------------------------------------- 颜色
BG = image.Color.from_rgb(15, 18, 26)
PANEL = image.Color.from_rgb(28, 34, 48)
BTN_DIM = image.Color.from_rgb(52, 60, 76)
WHITE = image.Color.from_rgb(245, 247, 250)
DIM = image.Color.from_rgb(150, 160, 175)
ACCENT = image.Color.from_rgb(64, 196, 160)
ACCENT_TXT = image.Color.from_rgb(10, 30, 24)
WARN = image.Color.from_rgb(240, 170, 70)
RED = image.Color.from_rgb(225, 90, 90)

# 按钮矩形 (x, y, w, h)
BTN_SHOOT = (220, 394, 200, 64)
BTN_REPLAY = (30, 404, 275, 58)
BTN_RETAKE = (335, 404, 275, 58)
BTN_RETRY = (180, 386, 280, 64)


# ---------------------------------------------------------------- 工具函数
def wav_pcm(data):
    """解析 VoxCPM 的 WAV（RIFF/data 的 size 可能是 0xffffffff 占位，按实际到 EOF）。返回 (pcm_bytes, rate)。"""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("TTS 返回的不是 WAV 数据")
    rate = 48000
    pcm = b""
    i = 12
    while i + 8 <= len(data):
        cid = data[i:i + 4]
        size = int.from_bytes(data[i + 4:i + 8], "little")
        if size == 0xFFFFFFFF:
            body = data[i + 8:]
        else:
            body = data[i + 8:i + 8 + size]
        if cid == b"fmt " and len(body) >= 16:
            rate = int.from_bytes(body[4:8], "little")
        elif cid == b"data":
            pcm = body
            break
        i += 8 + (0 if size == 0xFFFFFFFF else size)
    if not pcm:
        raise ValueError("WAV 里没有音频数据")
    return pcm, rate


def play_pcm(pcm, rate):
    """aplay 直接吃 raw S16_LE 单声道，避免 wave 头 size=0xffffffff 的坑。"""
    proc = subprocess.Popen(
        ["aplay", "-q", "-D", AUDIO_DEV, "-r", str(rate), "-f", "S16_LE", "-c", "1", "-t", "raw"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        proc.communicate(pcm, timeout=30)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def api_key():
    key = os.environ.get("MODELBEST_API_KEY", "").strip()
    if key:
        return key
    try:
        key = KEY_FILE.read_text().strip()
    except OSError:
        key = ""
    if not key:
        raise RuntimeError("缺少 MAP API Key：请把个人 Key 写入 " + str(KEY_FILE))
    return key


def post_api(path, payload, timeout=120):
    req = urllib.request.Request(
        API_ORIGIN + path, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key()})
    return urllib.request.urlopen(req, timeout=timeout)


def error_text(exc):
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read(300).decode("utf-8", "ignore")
        except Exception:
            body = ""
        return f"MAP {exc.code}: {body}".strip()
    if isinstance(exc, urllib.error.URLError):
        return "网络不通：请检查 WiFi（" + str(exc.reason) + "）"
    return f"{type(exc).__name__}: {exc}"


def _clean(value):
    s = str(value or "").strip()
    return "" if s.lower() in ("null", "none", "n/a", "na", "-", "无", "未知") else s


def parse_object(text):
    """从模型回答里抠出 {en, zh, sentence}。

    实测 1B 模型经常输出「JSON 形状但 sentence 值不带引号」（{"en":"bag","zh":"包","sentence": This bag is big}），
    json.loads 会失败，所以先按字段用正则各抓各的，最后才回退到严格 JSON / 裸词。
    """
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    def quoted(*keys):
        for key in keys:
            m = re.search(r'"%s"\s*:\s*"([^"]*)"' % key, text)
            if m:
                v = _clean(m.group(1))
                if v:
                    return v
        return ""

    def loose(*keys):
        # 值没加引号：取到下一个字段的逗号或结尾的 }
        for key in keys:
            m = re.search(r'"%s"\s*:\s*([^,}\n]+)' % key, text)
            if m:
                v = _clean(m.group(1).strip().strip('"\''))
                if v:
                    return v
        return ""

    def sentence():
        v = quoted("sentence", "example", "example_sentence")
        if v:
            return v
        # sentence 常是最后一个字段且裸写（可能内含逗号），一直取到结尾的 }
        m = re.search(r'"(?:sentence|example|example_sentence)"\s*:\s*(.+?)\s*\}\s*$', text, re.S)
        if m:
            return _clean(m.group(1).strip().strip('"\''))
        return loose("sentence", "example", "example_sentence")

    en = quoted("en", "word", "english")
    zh = quoted("zh", "meaning", "chinese")
    sentence_text = sentence()
    if en:
        return en, zh, sentence_text
    # 再试一次严格 JSON（嵌套/转义更规范的情况）
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                en = _clean(obj.get("en") or obj.get("word") or obj.get("english") or "")
                zh = _clean(obj.get("zh") or obj.get("meaning") or obj.get("chinese") or "")
                sentence_text = _clean(obj.get("sentence") or obj.get("example") or obj.get("example_sentence") or "")
                if en:
                    return en, zh, sentence_text
        except Exception:
            pass
    en = loose("en", "word", "english")
    if en:
        return en, zh or loose("zh", "meaning", "chinese"), sentence_text
    # 兜底：拿第一行里的第一个英文词（跳过 en/zh/json 之类的字段名）
    skip = {"en", "zh", "sentence", "json", "word", "english", "chinese", "example"}
    for m in re.finditer(r"[A-Za-z][A-Za-z\-']{1,30}", text):
        w = m.group(0).strip()
        if w.lower() not in skip:
            return w, "", ""
    return "", "", ""


def speak_text(en, sentence):
    """TTS 输入：先读单词，再读例句。"""
    s = (sentence or "").strip()
    if not s:
        return en
    if s[-1] not in ".!?":
        s += "."
    return f"{en}. {s}"


def recognize(jpeg):
    """MiniCPM-V 找出面积最大的物体 -> (en, zh, sentence)。"""
    payload = {
        "model": VISION_MODEL, "stream": False,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}},
        ]}],
    }
    with post_api("/v1/chat/completions", payload) as resp:
        data = json.loads(resp.read())
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    en, zh, sentence = parse_object(content)
    if en:
        en = en[:1].upper() + en[1:]
    return en, zh, sentence


def synthesize(text):
    """VoxCPM2 SSE -> (pcm, rate)。"""
    payload = {"model": TTS_MODEL, "input": text, "response_format": "wav"}
    buf = bytearray()
    with post_api("/v1/audio/speech", payload) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            try:
                ev = json.loads(line[6:])
            except Exception:
                continue
            typ = ev.get("type")
            if typ == "speech.audio.delta":
                enc = ev.get("audio") or ev.get("delta") or ""
                if enc:
                    buf.extend(base64.b64decode(enc))
            elif typ == "speech.audio.done":
                break
            elif typ == "error":
                raise RuntimeError("TTS 服务返回错误")
    return wav_pcm(bytes(buf))


def mark_busy():
    try:
        BUSY_FILE.parent.mkdir(parents=True, exist_ok=True)
        BUSY_FILE.write_text(str(os.getpid()))
    except Exception:
        pass


def clear_busy():
    try:
        if BUSY_FILE.read_text().strip() == str(os.getpid()):
            BUSY_FILE.unlink()
    except Exception:
        pass


LOG_FILE = Path("/tmp/wordcam.log")


def log(msg):
    try:
        with open(LOG_FILE, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + str(msg) + "\n")
    except Exception:
        pass


def hit(rect, x, y):
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def draw_button(canvas, rect, label, bg, fg, scale=1.6):
    x, y, w, h = rect
    canvas.draw_rect(x, y, w, h, bg, thickness=-1)
    tw, th = image.string_size(label, scale=scale)
    canvas.draw_string(int(x + (w - tw) / 2), int(y + (h - th) / 2), label, fg, scale=scale)


def draw_center(canvas, y, text, color, scale=1.0):
    tw, th = image.string_size(text, scale=scale)
    canvas.draw_string(int((CAM_W - tw) / 2), int(y), text, color, scale=scale)
    return th


def wrap_lines(text, max_w, scale=1.15, max_lines=4):
    lines, cur = [], ""
    for ch in str(text):
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if cur and image.string_size(cur + ch, scale=scale)[0] > max_w:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] += "…"
    return lines


class FocusMeter:
    """实时清晰度：中央区域灰度 Laplacian 方差 / 近期最好值 -> 0..1（同预装扫码页算法）。"""

    def __init__(self):
        self.last = 0.0
        self.ratio = 0.0
        self.best = 0.0
        self.score = 0.0
        self.has_sample = False
        self.ok = True

    def update(self, frame, now):
        if now - self.last < FOCUS_EVERY_S:
            return
        self.last = now
        try:
            arr = image.image2cv(frame, ensure_bgr=False, copy=False)
            h, w = arr.shape[:2]
            mid = arr[h // 4:3 * h // 4, w // 4:3 * w // 4, 0]
            score = float(cv2.Laplacian(mid, cv2.CV_64F).var())
            self.score = score
            self.has_sample = True
            self.best = max(score, self.best * 0.995)
            self.ratio = min(1.0, score / self.best) if self.best > 0 else 0.0
        except Exception:
            self.ok = False


class TouchWatcher(threading.Thread):
    """独立触摸采集线程：不跟 UI 帧率走，按下沿立刻回调。

    之前 TapDetector 跟着主循环每帧 poll 一次（预览帧 ~30fps 且卡在 cam.read/show），
    快速点按时按下/抬起事件可能同帧被 read() 合成“已抬起”而丢掉；结果页 10ms 轮询也受 GIL 争用。
    现在 available(20ms 阻塞) 一有事件就醒，按下沿记一次。
    """

    def __init__(self, on_down):
        super().__init__(daemon=True)
        self.ts = touchscreen.TouchScreen()
        self.on_down = on_down
        self.down = False
        self.stopped = False

    def run(self):
        while not self.stopped:
            try:
                if not self.ts.available(0):
                    # 必须用非阻塞 + sleep：available(timeout) 阻塞期间不释放 GIL，会把 UI 线程饿死
                    # （实测 20ms 阻塞使预览循环从 ~30fps 掉到 6fps，绘制/清晰度耗时虚增 10 倍）。
                    time.sleep(0.004)
                    continue
                ev = self.ts.read()
            except Exception:
                time.sleep(0.05)
                continue
            if not ev or len(ev) < 3:
                continue
            x, y, pressed = int(ev[0]), int(ev[1]), int(ev[2])
            if pressed and not self.down:
                self.down = True
                try:
                    self.on_down(x, y)
                except Exception as exc:
                    log(f"touch cb error {exc!r}")
            elif not pressed:
                self.down = False


# ---------------------------------------------------------------- 应用
class WordCam:
    def __init__(self):
        image.load_font("zh", FONT_PATH, size=26)
        image.set_default_font("zh")
        self.disp = display.Display()
        self.w, self.h = self.disp.width(), self.disp.height()
        self.cam = None
        self.focus = FocusMeter()
        self.ready_at = 0.0           # 到这个时刻之前画面可能还是彩噪，忽略拍照
        self.state = "preview"        # preview | processing | result | error
        self.status = ""              # 副标题/进度文案
        self.result = None            # (en, zh, sentence)
        self.audio = None             # (pcm, rate)
        self.error = ""
        self.playing = False
        self.lock = threading.Lock()
        self._play_id = 0             # 播放代次：新点击会打断旧 aplay
        self._play_proc = None
        self._result_key = None       # 结果页脏检查：状态没变就不重绘
        self._error_key = None        # 错误页脏检查
        self._processing_drawn = False
        self.hold_since = None        # 清晰度达标开始保持的时刻（自动拍照）
        self._last_focus_log = 0.0
        self._action = None           # 触摸线程置的待办：shoot | retake（UI 循环消费）
        self._last_tap_at = 0.0
        self._watcher = None
        self._perf = {"read": 0.0, "focus": 0.0, "draw": 0.0, "show": 0.0, "n": 0, "elapsed": 0.0}

    # ---- 摄像头
    def open_camera(self):
        if self.cam is not None:
            return
        self.cam = camera.Camera(CAM_W, CAM_H)
        try:
            self.cam.skip_frames(12)
        except Exception:
            pass
        self.focus = FocusMeter()
        self.hold_since = None
        self.ready_at = time.monotonic() + WARMUP_S

    def close_camera(self):
        cam, self.cam = self.cam, None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass

    # ---- 后台任务
    def start_pipeline(self, jpeg):
        threading.Thread(target=self._pipeline, args=(jpeg,), daemon=True).start()

    def _pipeline(self, jpeg):
        try:
            t0 = time.time()
            en, zh, sentence = recognize(jpeg)
            log(f"recognize -> {en!r} / {zh!r} / {sentence!r} in {time.time() - t0:.2f}s")
            if not en:
                raise LookupError("没在画面里认出一个明确的物体，靠近一点再拍一次")
            self.result = (en, zh, sentence)
            self._result_key = None
            self.status = "正在合成读音…"
            self.state = "result"
            t0 = time.time()
            pcm, rate = synthesize(speak_text(en, sentence))
            log(f"tts {len(pcm)} bytes @{rate}Hz in {time.time() - t0:.2f}s")
            self.audio = (pcm, rate)
            self.status = ""
            self.play_async()
        except Exception as exc:
            self.error = error_text(exc)
            log("ERROR " + self.error)
            self._error_key = None
            self.status = ""
            self.state = "error"

    def play_async(self):
        """点击播放：立刻打断上一遍并重播（不再因为正在播放而被忽略）。"""
        audio = self.audio
        if not audio:
            return
        with self.lock:
            self._play_id += 1
            my_id = self._play_id
            prev, self._play_proc = self._play_proc, None
            self.playing = True
        if prev is not None:
            try:
                prev.kill()
            except Exception:
                pass
        threading.Thread(target=self._play, args=(my_id, audio), daemon=True).start()

    def stop_playback(self):
        with self.lock:
            self._play_id += 1
            prev, self._play_proc = self._play_proc, None
            self.playing = False
        if prev is not None:
            try:
                prev.kill()
            except Exception:
                pass

    def _play(self, my_id, audio):
        pcm, rate = audio
        proc = None
        try:
            proc = subprocess.Popen(
                ["aplay", "-q", "-D", AUDIO_DEV, "-r", str(rate), "-f", "S16_LE", "-c", "1", "-t", "raw"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with self.lock:
                if my_id != self._play_id:      # 已被更新的点击取代
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return
                self._play_proc = proc
            ms = int((time.monotonic() - self._last_tap_at) * 1000)
            log(f"play start (tap+{ms}ms)" if ms < 5000 else "play start")
            proc.communicate(pcm, timeout=30)
            log("play done")
        except Exception as exc:
            log("play error " + str(exc))
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            with self.lock:
                if my_id == self._play_id:
                    self._play_proc = None
                    self.playing = False

    def is_playing(self):
        with self.lock:
            return self.playing

    # ---- 页面绘制
    def _shoot(self, img, reason):
        jpeg = img.to_jpeg(90).to_bytes()      # 先编码，再关摄像头（文档：不先 close 会触发 AX_POOL 错误）
        log(f"capture({reason}) jpeg={len(jpeg)} bytes")
        self.close_camera()
        self.stop_playback()
        self.result, self.audio, self.error = None, None, ""
        self._result_key, self._error_key, self._processing_drawn = None, None, False
        self.status = "正在识别最大的物体…"
        self.state = "processing"
        self.start_pipeline(jpeg)

    def frame_preview(self, t):
        p0 = time.monotonic()
        img = self.cam.read()
        p1 = time.monotonic()
        if img is None:
            return
        action = self._action
        self._action = None
        self.focus.update(img, t)
        p2 = time.monotonic()
        warming = t < self.ready_at
        w = self.w

        # ---- 自动拍照判定：清晰（绝对分 + 相对近期峰值）且稳定 AUTO_HOLD_S ----
        auto = False
        holding = False
        if not warming and self.focus.has_sample:
            sharp = self.focus.ratio >= AUTO_RATIO and self.focus.score >= AUTO_MIN_SCORE
            if sharp and t >= self.ready_at + AUTO_ARM_S:
                if self.hold_since is None:
                    self.hold_since = t
                holding = True
                auto = (t - self.hold_since) >= AUTO_HOLD_S
            else:
                self.hold_since = None
        if t - self._last_focus_log >= 1.0:        # 每秒一条清晰度日志，方便调阈值
            self._last_focus_log = t
            log(f"focus score={self.focus.score:.1f} ratio={self.focus.ratio:.2f} best={self.focus.best:.1f}"
                + (" holding" if holding else ""))

        # 顶部条
        img.draw_rect(0, 0, w, 54, PANEL, thickness=-1)
        img.draw_string(14, 15, "拍照学单词", WHITE, scale=1.3)
        # 清晰度条
        fx, fy, fw = 492, 20, 134
        img.draw_string(fx - 46, 15, "对焦", DIM, scale=1.0)
        img.draw_rect(fx, fy, fw, 14, BTN_DIM, thickness=-1)
        good = self.focus.ratio >= 0.8
        fill = int(fw * max(0.0, min(1.0, self.focus.ratio)))
        if fill > 0:
            img.draw_rect(fx, fy, fill, 14, ACCENT if good else RED, thickness=-1)
        if warming:
            draw_center(img, 60, "相机启动中…", WARN, 1.1)
        elif holding:
            draw_center(img, 60, "清晰！即将自动拍照…", ACCENT, 1.1)
        elif not good and self.focus.ok:
            draw_center(img, 60, "画面偏模糊：轻轻转动镜头对焦", WARN, 1.0)
        elif self.focus.score < AUTO_MIN_SCORE:
            draw_center(img, 60, "对准物体，清晰后自动拍照", DIM, 1.0)
        # 取景框
        img.draw_rect(170, 112, 300, 216, ACCENT, thickness=2)
        # 底部条 + 拍照按钮（手动兜底，也用于画面太平时强制拍）
        img.draw_rect(0, 376, w, 104, PANEL, thickness=-1)
        draw_button(img, BTN_SHOOT, "拍  照", ACCENT if not warming else BTN_DIM,
                    ACCENT_TXT if not warming else DIM, 1.8)
        p3 = time.monotonic()
        self.disp.show(img)
        p4 = time.monotonic()
        self._perf["read"] += p1 - p0
        self._perf["focus"] += p2 - p1
        self._perf["draw"] += p3 - p2
        self._perf["show"] += p4 - p3
        n = self._perf["n"] + 1
        self._perf["n"] = n
        if self._perf["elapsed"] == 0.0:
            self._perf["elapsed"] = p0
        if p4 - self._perf["elapsed"] >= 2.0:
            el = p4 - self._perf["elapsed"]
            log("preview perf ms/frame: read=%.0f focus=%.0f draw=%.0f show=%.0f total=%.0f (%.1ffps)" % (
                self._perf["read"] / n * 1000, self._perf["focus"] / n * 1000,
                self._perf["draw"] / n * 1000, self._perf["show"] / n * 1000,
                el / n * 1000, n / el))
            self._perf = {"read": 0.0, "focus": 0.0, "draw": 0.0, "show": 0.0, "n": 0, "elapsed": 0.0}

        if not warming and (auto or action == "shoot"):
            self._shoot(img, "auto" if auto else "tap")

    def frame_processing(self):
        canvas = image.Image(self.w, self.h, bg=BG)
        draw_center(canvas, 190, "正在识别最大的物体…", WHITE, 1.6)
        draw_center(canvas, 240, "MiniCPM-V 正在看图", DIM, 1.1)
        self.disp.show(canvas)

    def _draw_result(self, en, zh, sentence):
        canvas = image.Image(self.w, self.h, bg=BG)
        draw_center(canvas, 14, "画面里最大的物体是", DIM, 1.0)
        # 单词：按宽度缩字号
        scale = 3.2
        while scale > 1.8 and image.string_size(en, scale=scale)[0] > 580:
            scale -= 0.2
        y = 44
        y += draw_center(canvas, y, en, ACCENT, scale) + 4
        if zh:
            y += draw_center(canvas, y, zh, WHITE, 1.7) + 12
        if sentence:
            for line in wrap_lines(sentence, 540, 1.25, 2):
                y += draw_center(canvas, y + 2, line, WHITE, 1.25) + 4
        # 状态行
        if self.status:
            draw_center(canvas, 356, self.status, DIM, 1.0)
        elif self.is_playing():
            draw_center(canvas, 356, "正在朗读…", ACCENT, 1.0)
        # 按钮
        if self.audio:
            draw_button(canvas, BTN_REPLAY, "再听一遍", ACCENT, ACCENT_TXT, 1.5)
        else:
            draw_button(canvas, BTN_REPLAY, "合成中…", BTN_DIM, DIM, 1.5)
        draw_button(canvas, BTN_RETAKE, "再拍一张", PANEL, WHITE, 1.5)
        self.disp.show(canvas)

    def frame_result(self):
        if self._action == "retake":
            self._action = None
            self.stop_playback()
            self.result, self.audio, self.error = None, None, ""
            self._result_key = None
            self.state = "preview"
            self.open_camera()
            return
        en, zh, sentence = self.result
        # 只在内容变化时重绘（空闲时零重绘，触摸响应不再被整屏渲染拖慢）
        key = (self.status, self.is_playing(), bool(self.audio))
        if key != self._result_key:
            self._result_key = key
            self._draw_result(en, zh, sentence)

    def frame_error(self):
        if self._action == "retake":
            self._action = None
            self.error = ""
            self._error_key = None
            self.state = "preview"
            self.open_camera()
            return
        if self._error_key == self.error:
            return
        self._error_key = self.error
        canvas = image.Image(self.w, self.h, bg=BG)
        draw_center(canvas, 120, "出了点问题", RED, 1.8)
        y = 180
        for line in wrap_lines(self.error, 560, 1.1, 4):
            draw_center(canvas, y, line, WHITE, 1.1)
            y += 32
        draw_button(canvas, BTN_RETRY, "再拍一张", ACCENT, ACCENT_TXT, 1.6)
        self.disp.show(canvas)

    def _on_touch_down(self, x, y):
        """触摸线程回调（按下沿即时）：回放直接起播，其余置待办交给 UI 循环下一轮消费。"""
        self._last_tap_at = time.monotonic()
        state = self.state
        log(f"tap ({x},{y}) state={state}")
        if state == "result":
            if self.audio and hit(BTN_REPLAY, x, y):
                self.play_async()                     # 不等 UI 循环，立刻打断重播
            elif hit(BTN_RETAKE, x, y):
                self._action = "retake"
        elif state == "error":
            if hit(BTN_RETRY, x, y):
                self._action = "retake"
        elif state == "preview":
            if self.cam is not None and hit(BTN_SHOOT, x, y) and time.monotonic() >= self.ready_at:
                self._action = "shoot"

    # ---- 主循环
    def run(self):
        log(f"app start pid={os.getpid()}")
        mark_busy()
        self._watcher = TouchWatcher(self._on_touch_down)
        self._watcher.start()
        try:
            self.open_camera()
            while not app.need_exit():
                t = time.monotonic()
                state = self.state
                if state == "preview":
                    self.frame_preview(t)
                elif state == "processing":
                    if not self._processing_drawn:      # 静态加载页只画一次，别空转占 CPU
                        self.frame_processing()
                        self._processing_drawn = True
                    time.sleep(TAP_SLEEP_S)
                elif state == "result":
                    self.frame_result()
                    time.sleep(TAP_SLEEP_S)
                elif state == "error":
                    self.frame_error()
                    time.sleep(TAP_SLEEP_S)
        finally:
            if self._watcher is not None:
                self._watcher.stopped = True
            self.close_camera()
            self.stop_playback()
            clear_busy()
            log("app exit")


def main():
    WordCam().run()


if __name__ == "__main__":
    main()
