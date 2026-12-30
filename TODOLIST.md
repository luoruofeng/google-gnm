# change_face 换脸工具 TODO List

> 说明：`- [ ]` 表示未完成，`- [x]` 表示已完成。
> 目标：提供 `change_face` 命令，把指定图像中的脸换到视频文件或实时摄像头视频流中的人物脸上，输出换脸后的视频/视频流，并提供 Web UI。支持 CUDA 加速，环境/全局参数集中在配置文件中。

## 1. 工程结构与配置

- [x] 创建 `change_face` Python 包，可通过 `change_face` 命令或 `python -m change_face` 运行
  - [x] 在 `pyproject.toml` 注册 `change_face` 命令行入口
  - [x] 拆分子命令：`video`（视频文件）、`webcam`（摄像头实时）、`web`（Web UI）、`doctor`（环境自检）、`config`（查看生效配置）
- [x] 集中式配置文件 `change_face.yaml`（不把路径、阈值、端口等写死在代码里）
  - [x] 模型路径、CUDA/cuDNN DLL 目录、执行提供程序优先级（cuda → cpu）
  - [x] 人脸检测/换脸阈值、蒙版羽化、时序平滑、颜色匹配等算法参数
  - [x] 视频编码（ffmpeg/cv2）、音频保留、输出目录
  - [x] 摄像头索引/分辨率/帧率/镜像、浏览器端帧率与 JPEG 质量
  - [x] Web 服务 host/port、上传大小限制、示例源脸目录
  - [x] `env` 段：启动时写入进程环境变量；配置值支持 `${VAR}` / `${VAR:-默认值}` 展开
  - [x] 支持 `--config` 指定配置文件、`CHANGE_FACE_CONFIG` 环境变量覆盖

## 2. 换脸核心（ONNX Runtime + CUDA）

- [x] 推理运行时
  - [x] 安装 `onnxruntime-gpu` + cuDNN，自动探测/加载 CUDA 12.8 与 cuDNN DLL
  - [x] 按配置优先级选择 Provider，CUDA 不可用时自动回退 CPU 并给出提示
  - [x] `change_face doctor` 输出实际 Provider、模型文件与 ffmpeg 状态
- [x] 人脸检测（SCRFD `det_10g.onnx`）
  - [x] 多尺度特征图 anchor 解码（bbox + 5 关键点），NMS
  - [x] 支持只换最大脸 / 换全部脸，按最小人脸尺寸过滤
- [x] 人脸对齐与身份特征（ArcFace 5 点对齐 + `w600k_r50.onnx`）
  - [x] 源图人脸检测 → 对齐 112 → 512 维身份向量并归一化
  - [x] 支持 `face_image_demo/1~4.png` 等任意源脸图片
- [x] 换脸模型（`inswapper_128.onnx`）
  - [x] 从模型读取 `emap`，计算 latent 向量
  - [x] 目标脸对齐 128 → 推理 → 逆仿射贴回原图
  - [x] 面部椭圆蒙版 + 羽化融合（可配置），可选均值/方差颜色匹配
  - [x] 视频/实时场景关键点时序平滑，减少抖动
  - [x] 修复“换脸效果不明显”：128 对齐模板补上 insightface 的 +8px 水平偏移（此前目标脸在 128 画布中偏左 8px，模型输入分布不匹配导致换脸变弱）
  - [x] 修复“换脸效果不明显”：蒙版由偏左小椭圆 + 重度羽化改为整脸椭圆（scale 1.1、blur 6、默认 `color_match: mean_std`），避免换脸结果被原脸稀释（同帧源脸相似度 0.41 → 0.61+）
  - [x] 修复“下巴下方黑色细横线”：蒙版在 128 对齐图裁剪框四边衰减到 0，不再把模型边界黑色 padding 贴回画面
  - [x] 修复“脸部周围一圈发虚模糊”：蒙版默认 `swap.mask_blur: 0`（硬边，不再做羽化半透明混合），边缘衰减带收窄至框边 3%，并新增 `swap.sharpen: 0.35` 轻度 USM 锐化补偿 128 分辨率放大后的发软

## 3. 视频文件换脸（`change_face video`）

- [x] 输入视频 → 输出新视频：`--input`、`--source`、`--output`
- [x] 支持 `--start` / `--end`（秒）只处理视频片段
- [x] 优先使用 ffmpeg 管道编码 H.264 并保留音频，不可用时回退 OpenCV VideoWriter
- [x] 终端进度显示（帧数、百分比、FPS、耗时、预计剩余时间）
- [x] 使用 `test.mp4` 的 46s–59s 片段 + `face_image_demo` 源脸完成验证

## 4. 实时摄像头换脸

- [x] 服务端摄像头模式（`change_face webcam`）
  - [x] OpenCV 采集摄像头帧并实时换脸
  - [x] 本地窗口实时预览（`--show`），`q`/`ESC` 退出（自动化验证用 `--no-show` 录制模式，窗口路径由代码实现）
  - [x] 可同时录制为换脸后的视频文件（`--output`）
  - [x] 实时 FPS/延迟统计
- [x] 浏览器摄像头模式（Web UI 内）
  - [x] 浏览器 `getUserMedia` 采集摄像头 → WebSocket 发送帧 → 服务端换脸 → 返回帧实时显示
  - [x] 与指定源脸绑定，实时显示 FPS 与单帧延迟（WS 协议已用客户端脚本验证；headless 浏览器无摄像头权限，页面上的真实摄像头采集需在有摄像头的桌面浏览器中体验）
- [x] 服务端摄像头 MJPEG 流（`change_face web --camera`）
  - [x] 摄像头线程持续换脸，`/api/camera.mjpeg` 输出 MJPEG 视频流，网页 `<img>` 直接观看

## 5. Web UI（`change_face web`）

- [x] 基于 aiohttp 的本地 Web 服务
  - [x] 首页：源脸选择（`face_image_demo` 示例缩略图或上传自定义图片）
  - [x] 视频换脸页：上传视频、填写起止时间、提交后台任务
  - [x] 任务进度轮询、完成播放与下载结果
  - [x] 浏览器摄像头实时换脸页
  - [x] 服务端摄像头流页面（启用摄像头时）
  - [x] API：`/api/health`、`/api/sources`、`/api/source`、`/api/jobs/{id}`、`/api/jobs/{id}/result`、`WS /ws/swap`、`/api/camera.mjpeg`

## 6. 测试与交付

- [x] 验证 CUDA 实际生效（`doctor`、处理速度）
- [x] 使用 `face_image_demo/1~4.png` 分别作为源脸做图像/视频换脸验证
- [x] 在 46s–59s 测试片段上完成视频换脸并检查输出画面
- [x] 用本地摄像头验证实时换脸（窗口预览 + 录制；自动化验证为 `--no-show` 录制模式）
- [x] 浏览器自动化验证 Web UI：上传视频换脸全流程、服务端摄像头 MJPEG（浏览器摄像头实时换脸走同一 WS 协议，已用脚本验证）
- [x] 输出示例文件放到 `outputs/`，在本文档记录使用方法
- [x] 勾选本 TODO List 全部完成项

## 7. 面部表情迁移到 Blender 人物

- [x] 下载开源、免费商用、带面部骨骼的 Blender 人物作为开发/演示资产
  - [x] Rain v3.3（Blender Studio，CC BY 4.0）：`assets/blender_characters/rain/Rain v3.3/rain_v3.2.blend` + `textures/`
  - [x] 署名文件 `assets/blender_characters/rain/ATTRIBUTION.txt`（`Rain (c) Blender Studio (CC BY 4.0)`）
  - [x] 默认角色路径写入配置 `paths.blender_character`
- [x] 表情提取（MediaPipe Face Landmarker）
  - [x] 模型 `models/mediapipe/face_landmarker.task` 加入 `models.files`，可用 `download-models` 下载
  - [x] 逐帧提取 52 个 ARKit blendshape（`_neutral` + 眼/眉/口/颊/鼻/下颌）
  - [x] 指数平滑、表情增益、丢脸保持与衰减（`lost_hold_frames` / `lost_decay`），时间戳严格递增
  - [x] 视频文件提取（支持 `--start/--end` 片段与 ffmpeg/OpenCV 回退）与摄像头实时采集 `WebcamExpressionCollector`
- [x] Blender 端写入（`change_face/blender_apply.py`，在 bpy 或外部 Blender 子进程中运行）
  - [x] `rain` profile：识别 `RIG-rain` / CloudRig 面部主控骨骼，按校准的轴向/符号把 blendshape 映射为骨骼 rotation/location 关键帧
  - [x] `shape_keys` profile：识别 ARKit 命名的形态键（`Face` 等），按名称写入形态键关键帧
  - [x] `bones` profile：通用骨骼驱动，支持自动推断主控骨骼与手动 `mapping` JSON（`{ARKit名: [{bone, property, index, scale}]}`）
  - [x] `auto` profile 自动识别目标类型（rain → shape_keys → bones）
  - [x] 分层 Action API（Blender 4.4+/5.x）批量写入 LINEAR 关键帧（`action.fcurve_ensure_for_datablock` + `foreach_set`）
  - [x] 设置场景帧率（支持 29.97 等非整数 FPS：`fps` + `fps_base`）与帧范围 1~N
  - [x] 保存前 `make_paths_absolute()` 使外部贴图路径不因另存失效；写摘要 JSON 供 CLI 报告
- [x] 运行环境探测与 CLI 集成
  - [x] `change_face/blender.py`：优先 `bpy` 模块（`pip install bpy`，5.3.1 已验证），其次 PATH 中 `blender`，可用 `paths.blender` 指定可执行文件
  - [x] `video`：`--source` 与 `--blender` 可单独或同时提供（同时提供=先换脸再提取表情）；仅 `--blender` 时不加载换脸引擎
  - [x] `webcam`：`--source` 与 `--blender` 可单独或同时提供；仅表情采集时不换脸，`q/ESC` 或 Ctrl+C 退出后生成 .blend
  - [x] 新增参数：`--blender/--character`、`--blend-output`、`--profile`、`--gain`、`--mapping`
  - [x] `doctor` 新增 face_landmarker 模型、Blender 运行环境、默认 Rain 角色检查
  - [x] `pyproject.toml` 打包 `blender_apply.py`；`change_face.yaml` 新增 `expression` 节与 `paths.face_landmarker_model` / `paths.blender` / `paths.blender_character`
- [x] 验证
  - [x] `test.mp4` 全片（469 帧，全部检测到人脸）表情迁移到 Rain，生成 29 条骨骼通道、帧范围 1~469 @30FPS 的 .blend
  - [x] 合成 6 姿态（neutral/smile/jaw_open/brows_up_wide/frown_sad/pucker，fps=29.97）渲染验证表情可辨认、非整数帧率正确
  - [x] shape_keys profile（临时 ARKit 形态键文件）与 bones profile（Rain 推断映射）验证通过
  - [x] 换脸 + 表情组合模式（`video -s ... --blender ...`）端到端通过
  - [x] 摄像头仅表情采集路径用 mock 摄像头回放 `test.mp4` 验证（`run_webcam(session=None)` + `WebcamExpressionCollector` + .blend 生成）；真实摄像头待有设备时体验
  - [x] `change_face doctor --no-camera` 全部检查通过（含 bpy 5.3.1 与 Rain 角色）

## 使用方法（快速开始）

工作目录：`c:\Users\luoru\Desktop\google-gnm`，Python 环境：`.venv`（已安装依赖与 `change_face` 入口，也可用 `.venv\Scripts\python.exe -m change_face`）。

```powershell
# 环境自检（CUDA / 模型 / ffmpeg / 摄像头）与查看生效配置
.\.venv\Scripts\change_face.exe doctor
.\.venv\Scripts\change_face.exe config

# 下载缺失模型（config 中 models.files，ModelScope 优先）
.\.venv\Scripts\change_face.exe download-models

# 1) 视频文件换脸：可只处理一个片段（--start/--end 单位秒，须小于视频时长）；不指定 --output 时自动写入 outputs/
.\.venv\Scripts\change_face.exe video -s face_image_demo/1.png -i test.mp4
.\.venv\Scripts\change_face.exe video -s face_image_demo/2.png -i test.mp4 --start 2 --end 8 -o outputs/demo.mp4 --no-audio

# 2) 摄像头实时换脸：窗口预览（q/ESC 退出），可同时录制；--camera N 选择设备
.\.venv\Scripts\change_face.exe webcam -s face_image_demo/2.png
.\.venv\Scripts\change_face.exe webcam -s face_image_demo/2.png --no-show --camera 0 -o outputs/cam.mp4

# 3) Web UI：默认 http://127.0.0.1:7860 ；--camera 同时开启服务端摄像头 MJPEG 流
.\.venv\Scripts\change_face.exe web
.\.venv\Scripts\change_face.exe web -s face_image_demo/1.png --camera --no-open

# 4) 配置覆盖：--config 指定其他配置文件，--set 临时覆盖任意配置项
.\.venv\Scripts\change_face.exe web --config my.yaml --set web.port=8000 --set detector.score_threshold=0.4

# 5) 表情迁移到 Blender 人物（--blender 可配 --source，二者至少提供一个）
#    仅表情：把视频人物表情迁移到 Rain，生成带关键帧时间轴的 .blend（不加载换脸引擎）
.\.venv\Scripts\change_face.exe video -i test.mp4 --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend"
#    换脸 + 表情：先输出换脸视频，再把同一片段的表情写入 .blend
.\.venv\Scripts\change_face.exe video -i test.mp4 -s face_image_demo/1.png -o outputs/demo.mp4 `
  --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend" --blend-output outputs/demo_expression.blend --start 2 --end 8
#    自定义 profile / 增益 / 骨骼映射；仅表情时 -o 以 .blend 结尾也可作为 Blender 输出路径
.\.venv\Scripts\change_face.exe video -i test.mp4 --blender my_character.blend --profile shape_keys --gain 1.2
.\.venv\Scripts\change_face.exe video -i test.mp4 --blender my_character.blend --profile bones --mapping my_mapping.json

# 6) 摄像头实时表情采集到 Blender：实时采集，q/ESC（或无窗口 Ctrl+C）退出后生成 .blend
.\.venv\Scripts\change_face.exe webcam --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend"
.\.venv\Scripts\change_face.exe webcam -s face_image_demo/2.png --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend" `
  --no-show -o outputs/cam.mp4 --blend-output outputs/cam_expression.blend
```

配置项集中在 `change_face.yaml`（`env` 环境变量、`paths` 路径、`runtime` Provider/DLL/CUDA、`detector`、`swap`、`video`、`expression` 表情迁移、`camera`、`web`、`models`），所有阈值/端口/路径均可在其中调整。
表情相关配置：`expression.profile`（`auto/rain/shape_keys/bones`）、`expression.gain`（提取增益 0~2）、`expression.blender_gain`（写入附加增益）、`expression.smooth_alpha`、`expression.lost_decay`、`expression.lost_hold_frames`、`expression.max_faces`、三项置信度与 `expression.mapping`（手动骨骼映射）；路径相关：`paths.face_landmarker_model`、`paths.blender`（留空自动探测 bpy/外部 blender）、`paths.blender_character`（默认 Rain）。

Blender 依赖：当前环境已通过 `.\.venv\Scripts\pip install bpy` 安装 Blender 5.3.1 的 Python 模块，无需另装 Blender 桌面程序；也可在 PATH 放置 `blender.exe` 或在 `paths.blender` / 环境变量 `CHANGE_FACE_BLENDER` 指定路径。表情提取模型已加入 `download-models`（`face_landmarker.task`，约 3.6 MB）。

Rain 角色（`assets/blender_characters/rain/`）：作者 Blender Studio，许可 CC BY 4.0，来源 https://studio.blender.org/characters/rain/v3/ ；署名见 `assets/blender_characters/rain/ATTRIBUTION.txt`（`Rain (c) Blender Studio (CC BY 4.0)`）。该资产仅作开发/演示使用，再分发请保留署名。

示例产物（`outputs/`）：
- `test_20261229_111203_swapped.mp4`：修复后对 `test.mp4` 全片换脸（源脸 `1.png`，469 帧，保留音频；已修复换脸过弱、下巴下方黑色细横线、脸部周围羽化模糊带等问题，并用 `swap.sharpen=0.35` 提升五官清晰度）
- `rain_v3.2_test_20261229_161958_expression.blend`：对 `test.mp4` 全片（469 帧）提取表情并写入 Rain 的 `RIG-rain`（Action `change_face_expression`，29 条骨骼通道，帧范围 1~469 @30 FPS，保留贴图绝对路径）
- `rain_v3.2_test_expression_preview.jpg`：上述 .blend 在多个时间点（第 1/60/120/200/280/360/420/469 帧）的渲染拼图，可直接看出张嘴、嘴角/眉毛/眼睑的变化

说明：源脸与目标脸差距越大（性别/年龄/是否戴眼镜），inswapper 越会保留目标的眼镜、发型与脸型轮廓，这属于模型本身的特性；如需更贴近源脸可调大 `swap.mask_scale`（如 1.2），脸部想更清晰可调大 `swap.sharpen`（如 0.5），想边缘更柔可调大 `swap.mask_blur`（默认 0=硬边）。
