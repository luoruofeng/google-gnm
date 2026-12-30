# GNM 中文说明（新手友好版）

本文件是对 Google 开源项目 GNM 的中文导读，帮助第一次接触这个仓库的同学快速看懂它是什么、能做什么、怎么装、怎么用。

## 一、这个仓库从哪里来

- 原始项目：Google 的 GNM，地址 https://github.com/google/GNM
- 项目主页：https://google.github.io/GNM/
- 论文：GNM Head: A Generative aNthropometric Model of the human head，https://arxiv.org/abs/2607.23687
- 开源协议：Apache License 2.0，允许非商业和商业使用
- 本仓库是镜像：由 stone700 在 2026-12-24 从 GitHub 克隆并推送到 Gitee，方便国内网络快速访问学习
- 同步的上游提交：69a73d4（2026-12-21 的 main 分支），上游之后如果更新，需要重新同步
- 本仓库在上游基础上额外增加了新手向中文说明 `README.zh-CN.md`，以及两个本地扩展命令行工具 `change_face`（换脸 + 表情迁移）和 `change_blender_body`（GNM 全身动作/表情生成 Blender 时间轴），其余模型与库代码和上游一致

## 二、GNM 是什么

GNM 的全名是 Generative aNthropometric Model and Ecosystem，读作 genome，取自 human genome。它是一个参数化 3D 人体模型和配套感知工具的开源生态，属于 3DMM（三维可形变模型）方向。

用通俗的话说：它用一组数字参数描述人的头、身体长什么样，改这些参数就能改变人脸形状、表情、头部姿态，或者把一张照片、一段手机视频变成可驱动的 3D 人头。

## 三、仓库里有哪些东西

目前有两个已发布的包：

1. GNM Shape，参数化 3D 统计形状模型库
   - GNM Head：头部和面部几何，皮肤、眼球、牙齿、舌头可以分别控制，支持语义参数采样
   - GNM Body（预览版）：全身、头部、手部统一模型，骨骼和软组织身份可以分开控制，支持表情和骨骼姿态
   - 支持 NumPy、JAX、PyTorch、TensorFlow 四种后端
   - 说明文档：gnm/shape/README.md、gnm/shape/README_HEAD.md、gnm/shape/README_BODY.md
2. GNM Head Prediction，单目推理与拟合套件
   - 输入一张普通 RGB 图片或一段单目视频，输出可表达的 3D GNM Head 网格
   - 带渲染和可视化工具：GNMMeshVisualizer、GNMStudioVisualizer、OpenXRAvatarVisualizer，以及 GMR 和 Fitter 示例
   - 可以把结果转成 68 个 OpenXR 表情参数，用于 XR 角色
   - 说明文档：gnm/prediction/README.md

## 四、本仓库新增的两个命令行工具

这两个工具都基于 GNM 和 MediaPipe，把「视频/摄像头里的人」变成「可继续编辑的 3D 角色动画」，但侧重点不同：

| 工具 | 一句话作用 | 主要输出 | 依赖的 GNM 能力 |
| --- | --- | --- | --- |
| `change_face` | 把一张源脸图片换到视频/摄像头中人物的脸上，并可同时把人物表情迁移到已有的 Blender 人物（如 Rain） | 换脸视频、实时视频流、Web UI、带动画的 `.blend` | MediaPipe 面部表情 + Blender 骨骼/形态键驱动（不依赖 GNM 网格，默认使用 Rain 等已有角色） |
| `change_blender_body` | 把视频/摄像头中人物的**全身动作和面部表情**提取出来，生成 GNM 全身人物 + 骨架 + 表情形态键的 Blender 时间轴动画 | 轨道 JSON（`.json`）和带动画的 `.blend` | GNM Body v4 全身参数化模型（64 控制关节、383 维表情 PCA） |

两者的实现思路和 `change_face` 的子命令风格一致：配置文件驱动（`change_face.yaml` / `change_blender_body.yaml`）、`video` 处理视频文件、`webcam` 处理摄像头实时流、`doctor` 自检、`config` 查看生效配置、`download-models` 下载模型。

### 4.1 change_face：换脸 + 表情迁移

**作用**

- 视频换脸：给定一张源脸图片（或 `face_image_demo/` 中的示例脸），把输入视频里人物的脸替换成源脸，输出新视频（优先用 ffmpeg 编码 H.264 并保留原音轨）。
- 实时换脸：从本机摄像头采集画面，实时换脸并可同时录制视频。
- Web UI：启动本地网页服务，支持上传视频换脸、浏览器摄像头实时换脸（WebSocket 回传帧）和服务端摄像头 MJPEG 流。
- 表情迁移到 Blender：把视频/摄像头中人物的面部表情提取为 52 个 ARKit blendshape，写入指定的 `.blend` 人物（如 Rain），生成带关键帧的 `.blend`；`--source` 和 `--blender` 可单独使用，也可同时使用（先换脸再迁移表情）。

**原理说明**

1. **人脸检测**：SCRFD（`models/buffalo_l/det_10g.onnx`）输出每张脸的人脸框和 5 个关键点，做 NMS 后按面积/最小尺寸筛选目标脸。
2. **对齐与身份特征**：用 5 个关键点把源脸和目标脸仿射对齐到标准尺寸；ArcFace（`models/buffalo_l/w600k_r50.onnx`）把源脸编码成 512 维身份向量，再通过 `models/inswapper_128.onnx` 自带的 `emap` 转成换脸模型使用的 latent 向量。
3. **换脸推理**：目标脸对齐到 128×128 送入 inswapper，得到换脸结果后逆仿射贴回原图；用面部椭圆蒙版融合，默认做均值/方差颜色匹配（`swap.color_match: mean_std`）并轻度 USM 锐化（`swap.sharpen: 0.35`），补偿 128 分辨率放大后的发软。
4. **时序稳定**：连续帧之间对同一张脸的关键点做指数平滑（`swap.smooth_landmarks` / `swap.smooth_alpha`），抑制视频和实时画面的抖动。
5. **推理加速**：ONNX Runtime 按 `runtime.providers` 顺序尝试 CUDA → CPU（也支持 DirectML），自动探测 CUDA Toolkit / cuDNN / pip 包里的 DLL 目录；CUDA 不可用时自动回退 CPU。
6. **表情迁移原理**：MediaPipe Face Landmarker（`models/mediapipe/face_landmarker.task`）逐帧输出 52 个 ARKit blendshape 分数 → 指数平滑、增益和丢脸保持/衰减 → 在 Blender 子进程中按目标角色类型写入关键帧：
   - `rain` profile：识别 Rain v3.3（CloudRig）的面部主控骨骼，把 blendshape 映射成骨骼旋转/位移，已验证生成 29 条骨骼通道；
   - `shape_keys` profile：把分数按名称写入与 ARKit 同名的形态键（Shape Key）；
   - `bones` profile：通用骨骼驱动，支持自动推断或通过 `expression.mapping` 手动指定 `{ARKit名: [{bone, property, index, scale}]}`；
   - `auto` profile：自动按 rain → shape_keys → bones 的顺序选择；
   - 关键帧通过 Blender 4.4+/5.x 分层 Action API 批量写入，并设置场景帧率和 1~N 帧范围。
7. **视频编解码**：优先通过 ffmpeg 管道逐帧解码/编码，保留音轨；ffmpeg 不可用时回退 OpenCV VideoWriter。

**如何使用**

工作目录为仓库根目录，以下假设已经安装依赖并创建了 `.venv`（也可以用 `python -m change_face` 代替可执行文件）：

```powershell
# 环境自检（ONNX Runtime Provider、CUDA、模型、ffmpeg、Blender、摄像头）
.\.venv\Scripts\change_face.exe doctor

# 下载缺失模型（按 change_face.yaml 的 models.files 顺序，ModelScope 优先、hf-mirror/GitHub 回退）
.\.venv\Scripts\change_face.exe download-models

# 查看当前生效的完整配置
.\.venv\Scripts\change_face.exe config

# 1) 视频换脸：默认输出到 outputs/<视频名>_<时间戳>_swapped.mp4
.\.venv\Scripts\change_face.exe video -s face_image_demo/1.png -i test.mp4
#    只处理片段（秒），并指定输出、不保留音频
.\.venv\Scripts\change_face.exe video -s face_image_demo/2.png -i test.mp4 --start 2 --end 8 -o outputs/demo.mp4 --no-audio

# 2) 摄像头实时换脸：默认弹窗预览（q/ESC 退出），--no-show 后台运行并录制
.\.venv\Scripts\change_face.exe webcam -s face_image_demo/2.png
.\.venv\Scripts\change_face.exe webcam -s face_image_demo/2.png --no-show --camera 0 -o outputs/cam.mp4

# 3) Web UI：默认 http://127.0.0.1:7860 ，--camera 同时开启服务端摄像头 MJPEG 流
.\.venv\Scripts\change_face.exe web
.\.venv\Scripts\change_face.exe web -s face_image_demo/1.png --camera --no-open

# 4) 表情迁移到 Blender 人物（不换脸，仅提取表情写入 Rain，默认输出到 outputs/）
.\.venv\Scripts\change_face.exe video -i test.mp4 --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend"
#    换脸 + 表情同时进行；也可指定 --profile shape_keys / bones 和 --gain 1.2
.\.venv\Scripts\change_face.exe video -i test.mp4 -s face_image_demo/1.png -o outputs/demo.mp4 `
  --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend" --blend-output outputs/demo_expression.blend --start 2 --end 8
#    摄像头实时采集表情，退出后生成 .blend
.\.venv\Scripts\change_face.exe webcam --blender "assets\blender_characters\rain\Rain v3.3\rain_v3.2.blend"

# 5) 配置覆盖：--config 指定其它 yaml，--set 临时改任意配置项
.\.venv\Scripts\change_face.exe web --config my.yaml --set web.port=8000 --set swap.mask_scale=1.2
```

依赖与资源说明：

- 需要额外安装 `onnxruntime-gpu`（或 `onnxruntime`）、`mediapipe`、`aiohttp` 和 `bpy`（`pip install bpy`，已验证 5.3.1；也可在 PATH 或 `paths.blender` 指定外部 Blender）。
- 默认 Blender 角色 Rain v3.3 位于 `assets/blender_characters/rain/Rain v3.3/rain_v3.2.blend`，作者 Blender Studio，许可 CC BY 4.0，署名见 `assets/blender_characters/rain/ATTRIBUTION.txt`。
- 示例源脸在 `face_image_demo/1.png ~ 4.png`；示例产物在 `outputs/`（如 `test_20261229_111203_swapped.mp4`、`rain_v3.2_test_20261229_161958_expression.blend` 及渲染拼图 `rain_v3.2_test_expression_preview.jpg`）。

### 4.2 change_blender_body：全身动作 + 表情 → Blender 时间轴

**作用**

- 输入一段视频（或摄像头实时流），用 GNM Body v4 全身模型重建人物的**骨骼姿态**（64 个控制关节）和**面部表情**（383 维 PCA 系数），直接生成一个自带 GNM 全身网格、骨架、蒙皮权重和表情形态键的 Blender 文件（`.blend`），在 Blender 里打开就是一条可播放、可继续编辑的时间轴动画。
- 同时保存轨道 JSON（每帧的关节旋转、位移、表情系数、检测状态），方便二次处理或作为动画数据源。
- 姿态和表情都在同一个 GNM Body 空间里，因此骨架动作和表情形态键天然对齐，同一条时间轴同时驱动身体动作与面部表情。

**原理说明**

1. **GNM Body 模型**：使用 GNM v4 的 BODY 变体（首次运行会从远程缓存到 `~/.cache/gnm/models/v4_0`，之后可离线加载）。模型包含 37105 个模板顶点、74000 个三角面、64 个控制关节（每个顶点带蒙皮权重）、352 维身份 PCA 和 383 维表情 PCA（线性表情基，每个分量是 37105×3 的顶点位移）。工具固定零身份，只重建姿态和表情。
2. **身体姿态解析拟合**：MediaPipe Pose Landmarker（`models/mediapipe/pose_landmarker_full.task`）逐帧输出 33 个 3D/2D 人体关键点（世界坐标 + 可见度）→ 映射到 GNM 静止关节位置后，按解析几何关系逐关节求旋转：
   - 骨盆（hips）由左右肩和左右髋四点求朝向；
   - 脊柱、肩部、手臂（肩→肘→手→指尖）和腿（髋→膝→踝→脚尖）分别根据对应的关键点方向计算旋转向量；
   - 头部优先使用 Face Landmarker 的人脸姿态矩阵，没有则用双眼/鼻尖点求朝向；
   - 未观测到的关节继承父关节旋转；
   - 旋转四元数做半球对齐 + 指数平滑（`body.smooth_alpha`）；丢失人体时先保持若干帧（`lost_hold_frames`），再逐帧衰减（`lost_decay`）。
3. **面部表情转换**：MediaPipe Face Landmarker 输出 52 个 ARKit blendshape → 复用地 `gnm/shape/demos/gnm_realtime_demo.py` 的 `MP_TO_OPENXR` 映射到 68 个 OpenXR Head 表情 → 用 GNM 自带的 `OpenXRToPCAConverter(pca_gnm=head, openxr_gnm=openxr, lambda_=1e-4)` 转成 383 维 GNM 表情 PCA 系数。GNM Body 与 GNM Head 共用同一套 383 个 `expression_names`，所以同一组系数可以直接驱动 Body 网格的面部表情。转换前同样做指数平滑、增益、丢脸保持与衰减。
4. **视频与实时流处理**：视频优先用 ffmpeg 管道解码（加 `-fps_mode passthrough` 避免变帧率视频被补帧；按实际解码帧数和片段时长修正轨道帧率），ffmpeg 不可用时回退 OpenCV；支持 `--start/--end` 截取片段。摄像头模式逐帧采集，退出时按实测 fps 生成轨道并写入 `.blend`。
5. **Blender 端重建**（`change_blender_body/blender_apply.py`，只依赖 bpy + numpy + 标准库，由 bpy 模块或外部 Blender 子进程执行）：
   - 网格：GNM 零身份、零表情模板顶点 + 三角面，创建材质并建立 64 个顶点组，按 GNM `skinning_weights` 写入蒙皮权重；
   - 骨架：为 64 个关节创建 Armature，骨骼静止朝向取 GNM 的 `bone_aligned_template_joint_orientations`（每根骨骼的局部坐标系对齐 GNM 的骨对齐朝向），每帧姿态骨骼的 `rotation_quaternion` 由关节旋转向量转成四元数，`hips` 骨骼的 `location` 由世界位移经骨对齐基变换得到；
   - 表情形态键：Blender 的 Shape Key `value` 硬限制在 `[0,1]` 且不能为负，而 GNM 表情 PCA 系数有正有负且常超过 1，因此把最活跃的前 K 个表情分量（按「系数峰值 × 表情基范数」排序，K 默认 64，可用 `--shape-key-count` 调整）拆成正、负两个形态键：`<表达式名>_pos` 和 `<表达式名>_neg`；形态键几何按该分量的时间峰值放大，动画曲线值归一化到 `[0,1]`，两者相乘精确还原 `系数 × gain × 表情基`；
   - 动画：使用 Blender 4.4+/5.x 分层 Action API 批量写入所有曲线（线性插值），场景帧率设为轨道 fps、帧范围为 1~N。
   - 数值一致性：生成的 `.blend` 中评估后的网格与 GNM 原生 LBS 参考实现对比，选中表情分量误差约 `1e-6`，骨骼静止朝向误差约 `1e-6`。
6. **运行环境自动选择**：优先使用当前 Python 的 `bpy` 模块（`pip install bpy`），否则查找 PATH 或 `paths.blender` 指定的 `blender` 可执行文件。

**如何使用**

```powershell
# 环境自检（MediaPipe 模型、GNM Body 模型加载、ffmpeg、Blender、摄像头）
.\.venv\Scripts\change_blender_body.exe doctor
# 本地没有 MediaPipe 模型时下载（配置见 change_blender_body.yaml 的 models.files）
.\.venv\Scripts\change_blender_body.exe download-models
# 查看生效配置
.\.venv\Scripts\change_blender_body.exe config

# 1) 视频生成全身动作 + 表情动画：默认输出
#    outputs/<视频名>_<时间戳>_body_track.json 与 outputs/<视频名>_<时间戳>_body.blend
.\.venv\Scripts\change_blender_body.exe video -i test_body.mp4
#    只处理片段，指定 .blend / 轨道 JSON 路径，调整表情增益和形态键数量
.\.venv\Scripts\change_blender_body.exe video -i test.mp4 --start 0 --end 5 `
  -o outputs/clip_body.blend --track-output outputs/clip_track.json --gain 1.0 --shape-key-count 64
#    只提取轨道 JSON，不启动 Blender
.\.venv\Scripts\change_blender_body.exe video -i test.mp4 --no-blend

# 2) 摄像头实时采集：默认弹窗预览（q/ESC 退出），退出时生成 .blend 与轨道 JSON
.\.venv\Scripts\change_blender_body.exe webcam
.\.venv\Scripts\change_blender_body.exe webcam --no-show --camera 0 `
  -o outputs/webcam_body.blend --track-output outputs/webcam_track.json

# 3) 配置覆盖示例
.\.venv\Scripts\change_blender_body.exe video -i test.mp4 --set expression.gain=1.2 --set body.smooth_alpha=0.6
```

输出文件说明：

- `.blend`：包含 GNM 全身网格、骨架（64 根骨骼）、蒙皮权重和两个 Action——骨架动作（绑定 Armature 对象）和表情形态键动作（绑定 `mesh.shape_keys`）。在 Blender 中选中时间轴即可播放；`get_shape_keys()` 中除了 `Basis` 就是 `<表达式名>_pos` / `<表达式名>_neg` 形态键，动作曲线是线性插值的。
- `*_track.json`：`format: "gnm_body_motion_track"`，记录 `fps`、`joint_names`、`joint_parents`、`expression_names` 以及每帧的 `rotations`（64×3 旋转向量）、`translation`（骨盆位移）、`expression`（383 维）、`body_detected` / `face_detected`。
- 默认输出目录在 `change_blender_body.yaml` 的 `paths.output_dir`（默认 `outputs/`），文件名包含时间戳避免覆盖。
- 主要配置项：`body` 节（关键点可见度阈值、平滑系数、丢失保持/衰减帧数、MediaPipe 置信度）、`expression` 节（表情增益、平滑、丢失保持/衰减、置信度）、`blender` 节（写入增益 `gain`、形态键数量 `shape_key_count`、子进程超时）、`camera` 节（设备编号、分辨率、帧率、镜像、是否预览）、`video` 节（是否用 ffmpeg、进度回调间隔）。
- 环境变量：`CHANGE_BLENDER_BODY_CONFIG` 指定配置文件，`CHANGE_BLENDER_BODY_POSE_MODEL` / `CHANGE_BLENDER_BODY_FACE_MODEL` 覆盖模型路径，`CHANGE_BLENDER_BODY_BLENDER` 指定 Blender 可执行文件。
- 示例产物：`outputs/test_20261230_150002_body.blend`（`test.mp4` 全片 469 帧，含头部动作与表情）和 `outputs/test_body_20261230_150224_body.blend`（`test_body.mp4` 全片 584 帧，全身动作）。

## 五、安装前要准备什么

需要的东西：

- Python 3.12 或更高版本，官方在 3.12 和 3.13 上测过
- 建议用虚拟环境，mamba、conda、venv、uv 都行
- LLVM：渲染默认走 CPU 后端，需要 LLVM
  - Linux 一般系统自带或可装：sudo apt-get install libllvm18
  - macOS 需要 Homebrew 安装并设置环境变量：
    brew install llvm
    export DRJIT_LIBLLVM_PATH="$(brew --prefix llvm)/lib/libLLVM.dylib"
  - Windows 的 PyPI 轮子不带 LLVM-C.dll，可以执行：
    mamba install -n gnm -c conda-forge libllvm-c19
    或 winget install -e --id LLVM.LLVM，然后设置环境变量指向 C:\Program Files\LLVM\bin\LLVM-C.dll
- ffmpeg：视频示例要用，需要加入 PATH
- 可选 kagglehub：只有从 Kaggle 加载模型检查点时才需要，pip install kagglehub
- 显卡：默认用 CPU 渲染；有 NVIDIA 显卡时可以在代码里传 device=RenderDevice.GPU 使用 CUDA

注意：这个仓库本身大约 400MB，克隆时预留空间，国内用 Gitee 这个镜像会比直连 GitHub 快很多。

## 六、快速开始

第一步，准备环境（示例用 mamba，没有 mamba 可以用 python -m venv）：

    mamba create -n gnm python=3.12
    mamba activate gnm

第二步，获取代码并安装：

    git clone https://gitee.com/stone700/google-gnm.git
    cd google-gnm
    pip install -e ".[all]"

也可以只安装需要的子包，具体看各子目录 README。

第三步，按子目录 README 跑示例：

- 想看头部参数模型：看 gnm/shape/README_HEAD.md
- 想看身体预览模型：看 gnm/shape/README_BODY.md
- 想从照片或视频拟合 3D 人头：看 gnm/prediction/README.md

说明：上游根 README 没有给出可直接复制的完整运行脚本，也没有给出 checkpoint 下载命令，示例代码和具体用法都在各个子包 README 和项目主页里。

## 七、给新手的阅读顺序

1. 先看本文件，知道 GNM 是做什么的
2. 打开项目主页 https://google.github.io/GNM/ 看效果图
3. 按兴趣选一个方向：
   - 只想用模型参数：读 gnm/shape/README_HEAD.md
   - 想从图片或视频生成 3D 人头：读 gnm/prediction/README.md
4. 最后再看论文 https://arxiv.org/abs/2607.23687 了解原理

## 八、注意事项和局限

- GNM Body 目前还是预览版，功能可能会变
- 渲染吃资源，纯 CPU 会比较慢，有 NVIDIA 显卡可以开 GPU
- 上游 README 没有写训练数据集来源，也没有写具体的 API 签名和参数维度
- 项目介绍文章提到：官方说明模型只用经同意或合成的数据训练，输出参数不能用于识别个人
- 本仓库是学习镜像，不保证和上游实时同步；需要最新代码时请以 GitHub 上游为准

## 九、常用链接

- 上游仓库：https://github.com/google/GNM
- 本镜像仓库：https://gitee.com/stone700/google-gnm
- 项目主页：https://google.github.io/GNM/
- 身体模型页面：https://google.github.io/GNM/body/index.html
- 技术报告：https://arxiv.org/abs/2607.23687
- 许可证：Apache 2.0，见仓库 LICENSE 文件
