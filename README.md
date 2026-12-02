# Video2Motion

上传一段人体动作视频 → 重建 3D 人体动作 → 导出 3ds Max **BIP** 动作文件 + 网页 **3D 预览**。

单机 Windows 服务：Flask 起一个网页，调用内置的 ExMR 推理链做动作重建，
再用 3ds Max 生成 BIP、用 Blender / 3ds Max 生成网页里的 GLB 预览。
安装包内已包含推理链所需的全部 Python runtime 与模型权重（`video2motion/`），
无需再安装其他 AI 框架。

## 快速开始

前置条件：

- Windows 10/11，NVIDIA 显卡（8GB 显存可跑，建议 12GB+）
- Python 3.10+（装的时候勾上 *Add python.exe to PATH*）
- Blender 2.90.1 + `smpl_blender_addon`（「预览模型=默认」时用）
- Autodesk 3ds Max 2016（BIP 导出、「预览模型=男/女」时用）

```bat
REM 1) 取代码
git clone https://github.com/yijianyouxie/Video2Motion_Next.git

REM 2) 建环境：装 flask / numpy / av / torch 到项目内的 .venv
setup.bat

REM 3) 下载可公开获取的模型权重（约 9.4GB，自动校验 sha256）
setup.bat --download

REM 4) 按提示手动补 3 类受许可限制的文件（见下表），然后复核
setup.bat --check

REM 5) 启动
Start.bat
```

浏览器会自动打开 <http://127.0.0.1:8000>。之后每次只需双击 `Start.bat`。

> 只想先确认环境是否齐全：`setup.bat --check`（不安装任何东西，只打印自检结果）。

### 运行文件从哪来

`video2motion/` 里有 10.5GB 的两套推理 runtime 和约 12GB 模型权重，git 仓库只放代码（69MB）。
其余按下表准备：

| 内容 | 体积 | 怎么得到 |
|---|---|---|
| 代码（本仓库） | 69 MB | `git clone` |
| `video2motion/runtime`、`runtime_exmr` | 10.5 GB | `setup.bat --build-runtime` 现场构建（按下表说明，下载 7.6GB）；也可直接用发布包里的预构建版本 |
| 模型权重：ExMR、Sapiens2-1B、HaMeR、YOLO | ~9.4 GB | `setup.bat --download` 自动下载并校验 |
| SAM 3D Body（`model.ckpt`、`model_config.yaml`、`assets/mhr_model.pt`） | ~2.8 GB | 在 [sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) 接受条款后下载 |
| SMPL-X Neutral、MANO Right | ~110 MB | 在 [SMPL-X](https://smpl-x.is.tue.mpg.de/) / [MANO](https://mano.is.tue.mpg.de/) 注册后下载 |

手动文件的落位（路径与文件名不要改）：

```
video2motion/models/flowhmr/sam/model.ckpt
video2motion/models/flowhmr/sam/model_config.yaml
video2motion/models/flowhmr/sam/assets/mhr_model.pt
video2motion/models/body_models/smplx/SMPLX_NEUTRAL.npz
video2motion/models/body_models/mano/MANO_RIGHT.pkl
```

每个权重旁边会生成 `*.receipt.json`（记录大小与 mtime）。`--download` 会自动写这份回执；
如果是手工拷进来的，要保留文件时间戳（`robocopy /DCOPY:DAT`），否则会被判定为文件损坏。

### 不想用发布包里的 runtime？

项目根目录的 `runtime-lock.json` 记录了每套 runtime 的确切构成：Python 版本
（shared 用 3.10.22、exmr 用 3.12.10）和 182 个 wheel 的文件名、URL、sha256。
`setup.bat --build-runtime` 会：

1. 用 [uv](https://github.com/astral-sh/uv) 装好对应版本的独立 Python（缺 uv 时自动下载）；
2. 把 Python 复制成 `video2motion/runtime` / `runtime_exmr`；
3. 按锁文件逐个下载 wheel（存在 `.tools/wheels`，可断点续跑）、校验 sha256，
   用 `--no-deps` 装进去；
4. 跑 `worker_boot.py --runtime-check` 自检。

下载 7.6GB、占地 10.5GB，按带宽可能要几十分钟到几小时。构建失败不会影响已存在的
`video2motion/`，可以反复重试。单独重建某一套：`python build_runtime.py --group shared`。

### 其他命令

| 命令 | 作用 |
|---|---|
| `setup.bat` | 建 `.venv` + 装依赖 + 自检 + 生成 `config.py` |
| `setup.bat --venv-only` | 只建 `.venv` 并装依赖（`Start.bat` 首次启动自动用） |
| `setup.bat --build-runtime` | 按 `runtime-lock.json` 重建两套推理 runtime（7.6GB 下载，10.5GB 落地） |
| `setup.bat --download` | 下载可公开获取的模型权重（约 9.4GB，断点续传 + sha256 校验） |
| `setup.bat --check` | 只自检：依赖、两套推理 runtime、关键模型 |
| `setup.bat --clean` | 删除运行产物（`tasks/`、`logs/`、临时参数文件） |
| `.venv\Scripts\python.exe app.py 8001` | 指定端口启动 |

## 安装包里有什么

| 目录 / 文件 | 说明 |
|---|---|
| `video2motion/` | ExMR 推理链：两套独立 Python runtime（3.10 / 3.12）+ 模型权重，约 22GB。runtime 随发布包提供、权重可自动下载，详见上一节 |
| `.venv/` | 网页服务用的 Python 环境（flask / numpy / av / torch），`setup.bat` 自动创建 |
| `config.py` | 本机路径：Blender 与 3ds Max 的可执行文件。首次运行自动从模板生成 |

服务端依赖只有 `flask / numpy / av / torch`（见 `requirements.txt`）；
ExMR 自身的依赖装在 `video2motion/runtime` 与 `video2motion/runtime_exmr` 里，已随包提供。

## 目录

```
app.py                    Flask 后端：上传、串行任务队列、BIP 导出、GLB 预览
exmr_pipeline.py          ExMR 段执行器：驱动 video2motion 的 worker 链，产出 BVH + npz
setup.py / setup.bat      一键搭建
Start.bat                 启动（首次自动建 .venv，异常自动重启最多 3 次）
clean_bvh_autodesk.py     BVH 清理（本仓库只用 --arm-only 做手臂 T→A）
convert_npz_22to24.py     SMPL 22 → 24 关节
bvh_to_bip.ms             3ds Max：BVH → biped .bip
max_export_fbx.ms         3ds Max：角色 + BIP → FBX（男/女预览用）
fbx_to_glb.py             Blender：FBX → GLB
blender_export_glb.py     Blender：SMPL npz → GLB（默认预览用）
failure_log.py            失败记录与重启计数
templates/index.html      单页前端
static/                   viewer.js、three.js、demo 示例
3DModelTemplate/          male / female 角色场景（.max + 贴图）
config.example.py         本机配置模板
video2motion/             ExMR worker 链（随包提供）
  worker_boot.py / mocap/      worker 实现与 runtime 选择
  runtime/                     Python 3.10：prepare / track / correct / export / rig
  runtime_exmr/                Python 3.12：exmr_preprocess / features / exmr
  models/                      ExMR 用到的权重（exmr / sapiens2 / sam / hamer / smplx …）
  third_party/                 ExMR、GVHMR(hmr4d)、KimodoMotionCorrection
  tools/bin/                   ffmpeg、ffprobe
  native_compat/               pytorch3d 兼容层
```

## 管线

```
浏览器上传视频
  → POST /api/video-info     存进 video2motion 上传目录（文件名稳定，复用工程缓存）
  → POST /api/generate       进入串行任务队列（同一时刻只跑一个任务）
  → exmr_pipeline.py         驱动 worker：
        prepare → track → exmr_preprocess → exmr_features → exmr
        → correct → export → rig（52 关节 Humanoid52）
        → copy_bvh + clean_bvh_autodesk --arm-only（手臂 T→A）
        → smpl_params_global → smpl_22.npz
  → app.py
        bvh_to_bip.ms + 3ds Max  → motion.bip
        convert_npz_22to24       → smpl_24.npz
        GLB 预览：默认=Blender SMPL；男/女=3ds Max 角色
  → 网页 3D viewer + BIP 下载
```

运行产物在 `tasks/<task_id>/`：`motion.bip`、`model.glb`、`smpl_22.npz`、`smpl_24.npz`、
`exmr_biped.bvh`、`exmr_ta.bvh`、`exmr_result.json`。

## 界面参数

| 参数 | 说明 |
|---|---|
| 相机 | Static（固定机位）/ Moving（手持、移动镜头，多跑一次相机估计） |
| 启用动作修正 | 总开关。关闭时：不做接触/重心/头部/脚朝向修正，同时关闭全局平滑、不拉直脊柱；子选项会被清空并禁用 |
| 脚部贴地 | 脚部接触 IK 修正，减少滑步 |
| 重心平衡 | 把重心拉回脚底支撑面 |
| 拉直脊柱 | 重建导出骨架的脊柱（只改绑定骨架，不改动作） |
| 头部姿态回正 | 整片颈-头俯仰偏置归零 |
| 脚部朝向 | 整片脚尖内八 / 踝内扣归零 |
| 预览使用模型 | 默认=Blender SMPL；男/女=3ds Max 角色（需要 BIP） |
| 肘朝向 | `point(1)` 默认；胳膊旋转异常时试 `angle(0)` |

## 常见问题

- **首次启动慢**：要下载 torch（约 200MB）；首次推理会把模型硬链接到 runtime，也要几十秒。
- **BIP 导出失败或卡住**：3ds Max headless 偶发被弹窗阻塞。BIP 失败会触发服务重启（退出码 42，最多 3 次）；GLB 预览失败只降级，不影响 BIP。
- **提示模型损坏 / 缺少模型**：模型旁的 `*.receipt.json` 记着文件大小与 mtime，手工搬运 `video2motion/` 时要用保留时间戳的方式（`robocopy /DCOPY:DAT`）。
- **移动或重命名整个目录后缓存失效**：工程 key 含视频绝对路径，`video2motion/projects/` 下的旧工程可以直接删掉重跑。
- **显存**：8GB 可以跑，但和别的占卡程序同时开容易 OOM。

## 作者环境

以下配置是开发时实测通过的环境，仅作参考：

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 3050，8GB 显存 |
| 显卡驱动 | 610.62（CUDA UMD 13.3） |
| CPU | Intel Core i7-8700 @ 3.20GHz（6 核 12 线程） |
| 内存 | 32GB |
| 操作系统 | Windows 10 企业版 22H2（19045） |
| 网页服务环境 | Python 3.13.2（项目内 `.venv`），torch 2.15.0+cpu |
| ExMR 推理环境 | `video2motion/runtime` Python 3.10.22 + torch 2.7.1+cu128；`video2motion/runtime_exmr` Python 3.12.10 + torch 2.8.0+cu128 |
| Blender | 2.90.1 + `smpl_blender_addon` |
| 3ds Max | 2016 |

8GB 显存能跑完整条管线，但长视频建议分批处理；如果显卡更好，推理会明显更快。

## 第三方组件

`video2motion/third_party/` 内含 ExMR、GVHMR(hmr4d)、KimodoMotionCorrection 等开源组件，
各自的 LICENSE 保留在对应目录下。
