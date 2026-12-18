# WordCam · 拍照学单词（松果CAM / PineaCam）

对着一个物体拍照，自动找出**画面里面积最大的物体**，在屏幕上给出它的英文单词、中文意思和一句简单英文例句，并用板载扬声器把「单词 + 例句」读出来。

## 用到的硬件与模型（投稿信息）

| 项 | 内容 |
|---|---|
| 硬件 | 松果 CAM（MaixCAM2：AX630C / 640×480 触摸屏 / 摄像头 / 麦克风 / 1W 扬声器 / Wi-Fi 6） |
| 视觉理解 | MAP `MiniCPM-V-4.7-1B`（`POST /v1/chat/completions`，OpenAI 兼容，图片 base64 内嵌） |
| 语音合成 | MAP `VoxCPM2`（`POST /v1/audio/speech`，`response_format:"wav"`，SSE 流式分片） |
| 板端 | MaixPy 4.12.6（Ubuntu 22.04 / Python 3.13）+ 系统自带 `cv2`、`aplay` |

## 交互流程

1. **预览页**：实时摄像头画面 + 对焦清晰度条（Laplacian 方差，越满越清晰）+ 取景框；**对焦清晰并保持 0.7s 自动拍照**（屏幕提示「清晰！即将自动拍照…」）；底部「拍照」按钮保留作手动兜底（画面太平时用）。
2. **拍照**：触摸「拍照」→ 取一帧编码 JPEG → 关闭摄像头 → 调用 MiniCPM-V。
3. **结果页**：**拍到的照片做上半屏背景**（自动裁切放大到物体附近），单词对应的物体保持原亮度并加**薄荷绿高亮框**，框外压暗；下半屏为纯深色面板，白色/亮绿文字显示单词 + 中文 + 英文例句，**文字颜色与照片内容无关，保证清晰可读**；VoxCPM2 合成「单词 + 例句」读音从扬声器播放；下方「再听一遍」「再拍一张」。
4. **错误页**：网络/模型错误时中文提示原因 + 「再拍一张」。

## 部署 / 运行

板子通过 USB 或 Wi-Fi 连到电脑，`ssh root@<板子IP>`（默认密码 `sipeed`）。

```bash
# 1) 把 MAP 个人 API Key 写到板子上（不要放进代码仓库）
printf '%s' 'sk-...' > /root/.wordcam_key && chmod 600 /root/.wordcam_key

# 2) 安装应用
scp -r app.yaml main.py icon.png root@<板子IP>:/maixapp/apps/wordcam/
ssh root@<板子IP> 'python3 /maixapp/apps/gen_app_info.py'

# 3) 板子首页翻到最后一页，点「拍照学单词 / WordCam」
```

也可以从 SSH 直接切过去：

```bash
ssh root@<板子IP> "python3 -c \"from maix import app; app.switch_app('wordcam')\""
```

可选环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `WORDCAM_VISION_MODEL` | `MiniCPM-V-4.7-1B` | 可换成 `MiniCPM-V-4.7-35B-A3B`（更准，延迟略高） |
| `WORDCAM_KEY_FILE` | `/root/.wordcam_key` | Key 文件路径 |
| `MODELBEST_API_KEY` | — | 直接给 Key（优先于文件） |

运行日志：板子 `/tmp/wordcam.log`；launcher 运行日志 `/maixapp/tmp/last_run.log`。

## 实测数据（本机板子 2026-12-18）

| 环节 | 耗时 | 备注 |
|---|---|---|
| 拍照编码 | ~0.3s | 640×480 JPEG 约 36KB |
| MiniCPM-V 识别 | 0.7–1.4s | 返回 `{"en":"Bag","zh":"包","sentence":"This is a bag on the table."}` |
| VoxCPM2 合成 | 0.6–1.0s | 例句整句约 4.0s 音频（384KB@48kHz），单词约 1.3s |
| aplay 播放 | 约音频时长 | `-D plughw:0,1` 直出 |

## 实现要点（踩过的坑）

- **摄像头初始化后有 ~1.2s 彩噪期**：自动曝光没收敛时读到的是 RGB 噪点（同预装应用 `AE_SETTLE_S=1.2`）。应用在启动后 1.3s 内禁止拍照并提示「相机启动中…」。
- **拍照后先 `cam.close()` 再调模型**：否则再次打开摄像头触发 `AX_POOL` 报错（松果CAM 文档明确警告）。编码 JPEG 要在 close 之前完成。
- **`maix.audio.Player.play()` 阻塞期间不释放 GIL**：改用 `aplay -D plughw:0,1 -r 48000 -f S16_LE -c 1 -t raw` 管道播放。
- **VoxCPM2 的 WAV 头里 RIFF/data size 是 `0xffffffff` 占位**：不能用 wave 模块的 `getnframes()`，改为自己解析 `fmt ` / `data` chunk，`data` 读到 EOF。
- **忙碌标记**：运行期间把 pid 写进 `/maixapp/modelbest/run/busy`，退出时删除，防止 OTA 在演示中途升级。
- **字体**：`image.load_font('zh', '/maixapp/share/font/SourceHanSansCN-Regular.otf', size=26)`，中英文共用。
- **对焦**：MaixCAM2 默认 M12 镜头为手动对焦，MaixPy 无 AF 接口、OIS 无 VCM；应用只给清晰度条提示用户拧镜头（`ov_os04d10` 传感器）。

## 目录

```
wordcam/
├── app.yaml    # MaixPy 应用清单（id: wordcam）
├── main.py     # 全部逻辑：UI 状态机 + MAP API + 音频播放
├── icon.png    # 首页图标
└── README.md
```

## 说明

- 本应用调用 MAP 平台按个人 Key 计费，Key 只保存在板子 `/root/.wordcam_key`（600 权限），不随仓库分发。
- 需要板子联网（Wi-Fi）才能调用模型；离线时结果页会提示「网络不通：请检查 WiFi」。


## 交互性能优化（2026-12-18 第二轮）

- **结果页脏重绘**：原来每 50ms 重建 640×480 画布 + 全屏 `disp.show()`，CPU 一直喂给无变化的画面，点按钮要排队。现在用 `(status, playing, has_audio)` 作为 key，内容不变不画；空闲时只每 10ms 轮询一次触摸。
- **处理中页只画一次**：`processing` 状态不再每帧重建画布，避免空转抢 CPU。
- **点击「再听一遍」立即生效**：每次点击递增 `_play_id`，先 `kill()` 掉上一个 `aplay` 再起新线程播放；不再出现「正在播放时点了没反应」。
- **模型 JSON 容错**：1B 模型经常把 `sentence` 值写成不带引号（`"sentence": This bag is big}`），`json.loads` 失败后按字段正则兜底解析；例句字段缺失才退回旧行为。
- **例句朗读**：TTS 输入为 `"{en}. {sentence}"`，一次合成先读单词再读例句。


## 自动拍照（2026-12-18 第三轮）

- 触发条件：自动曝光稳定（1.3s）后再等 0.6s 允许拍；`ratio ≥ 0.90` 且 `score ≥ 18`（Laplacian 方差）连续保持 0.7s → 自动 `_shoot(img, "auto")`。
- 阈值依据：实测模糊桌面照 score≈8，失焦高斯模糊 sigma 2≈2，纯色/渐变≈0，彩噪≈49000（已由 1.3s 预热规避）；当前桌面场景约 16–28。
- 预览页每秒往 `/tmp/wordcam.log` 写一条 `focus score=.. ratio=.. best=..`，用于按现场场景标定 `AUTO_MIN_SCORE`。
- 手动「拍照」按钮保留（画面纹理太少 score 上不去时用）。


## 触摸响应 & 预览帧率（2026-12-18 第四轮，根因）

- 现象：按钮「还是不灵敏」。实测预览循环只有 **6.4fps**（`preview perf ms/frame: read=2 focus=84 draw=53 show=17 total=156`），点按后要等下一帧最长 ~156ms 才被消费。
- 根因：新加的触摸线程用 `touchscreen.available(20)` **阻塞 20ms 且不释放 GIL**，把 UI 主线程饿死——同一批绘制/清晰度代码单独跑 `focus` 4.8ms、`draw` 6.9ms，在应用里虚增 10 倍。
- 修复：触摸线程改 `available(0)` 非阻塞 + `time.sleep(0.004)`（sleep 释放 GIL）；触摸按下沿回调直接触发播放（不等 UI 循环）。
- 修复后：**59.6fps**（`read=5 focus=0 draw=8 show=3 total=17ms`），`tap (x,y) state=` 与 `play start (tap+Nms)` 写入 `/tmp/wordcam.log` 可查实际点击延迟。


## 结果页背景与高亮（2026-12-18 第五轮）

- 模型输出增加 `bbox: [x1,y1,x2,y2]`（0-1000 归一化），提示词要求「占据面积最大」物体的矩形位置。
- `build_result_page()`：上半屏 640×268 横幅，以 bbox 为中心、四周留 70% 上下文裁切后缩放；**bbox 内保持原亮度、框外 ×0.42 压暗**，并画深色外沿 + 亮薄荷绿粗框；无 bbox 时用整图居中裁切。
- 下半屏 268..480 纯深色面板（#0f121a），只用白字 + 亮薄荷绿字 —— 文字颜色与照片内容无关，不会出现「照片里绿色物体 + 绿色字」看不清的问题。
- 单词/中文/例句自动缩字号：单词最长可缩到 scale 1.2；例句单行、放不下截断加 `…`，底部留给按钮不再重叠。
- 播放状态直接在按钮文字上反馈：`合成中…` → `正在朗读…` → `再听一遍`。


## 对焦成功率 & 按钮命中（2026-12-18 第六轮）

- 旧自动拍照（`score≥18 且 ratio≥0.90 保持 0.7s`）的毛病：只要分数刚越过 18 就拍，往往还在拧镜头、照片是糊的；也容易被「一直糊但稳定」的场景骗过。
- 新判据：
  - **基线**：曝光稳定后前 0.6s 采样中位数 `base`；`thr = max(18, base×1.6)`。清晰度要**明显高于失焦基线**。
  - **绝对清晰直通**：`score ≥ 60` 也放行（低纹理场景 / 一开始就对好焦时，相对提升看不出来）。
  - **稳定性**：最近 0.5s 内若 `score` 涨幅 >1.3×（还在拧镜头）→ 不算对好焦，重置计时。
  - **保持更久**：达标持续 0.9s 才自动拍；`ratio ≥ 0.85`（抖动容忍略放宽）。
  - 预热彩噪期不参与清晰度采样（之前 warmup 的噪声可能污染 best/基线）。
- 现场实测：`score=73.5 base=73.5 thr=118 → auto capture → Bag/包/bbox`（绝对直通 60 生效）。
- **按钮宽容边**：实测手指点按会落到按钮边界外 5–16px（如 `(458,478)` 而按钮底 462），之前被丢弃才显得「不灵敏」。`hit()` 增加 `pad_x/pad_y`：结果页按钮 ±10/±18，拍照按钮 ±14/±12。
- 连接方式补充：USB 网卡掉线时，板子 Wi-Fi 在手机热点 `172.20.10.3`（同热点下 ssh 可用）；板子当前前台若是 `settings` 等其它应用，`app.switch_app('wordcam')` 只会写 `/tmp/run_app.txt`，需等当前应用退出 daemon 才会拉起。
