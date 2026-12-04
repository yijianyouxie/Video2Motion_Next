# Video2Motion_Next

上传一段人体动作视频 → 重建 3D 人体动作 → 导出 3ds Max **BIP** 动作文件 + 网页 **3D 预览**。

单机 Windows 服务：Flask 起一个网页，调用内置的 ExMR 推理链做动作重建，
再用 3ds Max 生成 BIP、用 Blender / 3ds Max 生成网页里的 GLB 预览。

> ⚠️ **仅限教育、研究与非营利用途。** 内置的 ExMR / GVHMR 采用非商业许可，SMPL-X、MANO
> 不得再分发。使用前请先读[第三方组件与许可](#第三方组件与许可)。

## 界面与功能展示

> 以下截图、动图和视频全部来自**真实运行的网页界面**（`Start.bat` 启动后访问
> <http://127.0.0.1:8000>）：示例视频、3D 动作与 BIP 均取自仓库自带的 `static/demo/`，
> 预览无需跑 GPU 推理、无需 3ds Max / Blender；

> **演示素材声明**：`static/demo/` 中的原始视频、`docs/showcase/` 中由它们生成的
> 截图 / GIF / 演示视频，素材均下载自抖音平台，著作权归原作者所有。本项目仅将其用于
> 非商业的功能演示与效果展示，不主张任何权利。若你是相关权利人，认为这些素材不宜出现
> 在本项目中，请通过仓库 Issue 联系维护者，我们会尽快移除。基于这些素材导出的 BIP /
> GLB / npz 等示例文件同样仅限非商业用途。

### 主界面

![Video2Motion 主界面：左侧上传视频，右侧 3D 动作预览，下方参数配置](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/01_home.png)

打开页面即加载示例：左侧是原始人体动作视频，右侧是重建后的 3D 人体动作，左右时间轴实时同步。
右上角显示管线版本，点击「下载 BIP 动作文件」即可得到可直接导入 3ds Max 的 `.bip`。

### 三个视频转动作效果

| 示例 | 视频 → 3D 动作同步效果 | 动作文件 |
|---|---|---|
| 去年夏天（静态机位） | ![示例一：原视频与 3D 动作同步播放](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/demo1.gif) | [last_year_summer_30.bip](static/demo/last_year_summer_30.bip) |
| 男子舞蹈 | ![示例二：男子舞蹈动作重建](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/demo2.gif) | [man_dance_30.bip](static/demo/man_dance_30.bip) |
| 女子舞蹈 | ![示例三：女子舞蹈动作重建](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/demo3.gif) | [women_dance_30.bip](static/demo/women_dance_30.bip) |

### 3D 视角旋转

![鼠标拖拽自由旋转 3D 人体动作预览](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/view_rotate.gif)

右侧预览支持正面 / 背面 / 左侧 / 右侧 / 顶视一键切换，也可以按住鼠标左键自由旋转、滚轮缩放，
配合逐帧播放检查脚底接触、关节朝向等细节。

![3D 视角切换按钮](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/06_views.png)

### 功能演示视频

https://github.com/user-attachments/assets/358b8ec5-8dcb-4496-a53b-2cc8d4a17728

[下载视频源文件](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/showcase_demo.mp4)

### 完整界面与参数说明

![参数配置区：相机、动作修正、预览模型、肘朝向](https://github.com/yijianyouxie/Video2Motion_Next/releases/download/showcase-assets-v1/09_params.png)

各参数的含义和推荐设置见下方 [界面参数](#界面参数) 一节。

## 快速开始

前置条件：

- Windows 10/11，NVIDIA 显卡（8GB 显存可跑，建议 12GB+）
- Python 3.10+（装的时候勾上 *Add python.exe to PATH*）
- 磁盘预留 30GB（两套 runtime 10.5GB + 权重 12GB + 运行缓存）
- **Autodesk 3ds Max 2016 或更高**（必装。BIP 导出只能靠它，「预览模型=男/女」也依赖它）
- **Blender 2.90.1 + `smpl_blender_addon`**（3D 预览必装。默认和男/女两种预览都要用 Blender
  做最后的 GLB 转换——男/女是 3ds Max 导 FBX、再由 Blender 转 GLB。只导出 BIP、
  不需要网页预览时才可以不装）

```bat
REM 1) 取代码
git clone https://github.com/yijianyouxie/Video2Motion_Next.git
cd Video2Motion_Next

REM 2) 一条命令搭好：网页环境 + ffmpeg + 两套 runtime + 公开权重 + 自检
setup.bat

REM 3) 手动补 5 个受许可限制的文件（见下）

REM 4) 启动
Start.bat
```

浏览器会自动打开 <http://127.0.0.1:8000>。之后每次只需双击 `Start.bat`。

`setup.bat` 依次做四件事，已经完成的会自动跳过：

| 步骤 | 内容 | 下载量 |
|---|---|---|
| 1 | 建 `.venv`，装 flask / numpy / av / torch | ~250 MB |
| 2 | 下载 ffmpeg / ffprobe 到 `video2motion/tools/bin` | ~114 MB |
| 3 | 按 `runtime-lock.json` 重建两套推理 runtime | ~7.6 GB |
| 4 | 下载可公开获取的模型权重（sha256 校验） | ~9.4 GB |

合计约 17GB，按带宽可能要几十分钟到几小时。每一步都支持中断续跑，重跑不会重复下载；
断电或断网恢复后再执行一次 `setup.bat` 即可。

### setup.bat 跑完后：手动补 5 个文件

这 5 个文件来自 3 个网站，都要求账号和许可协议，脚本不能代下。**按下表的"具体选哪个"挑**，
这些站点同一个页面上有很多相似型号，选错会加载失败。

| 目标位置（相对 `video2motion/models/`） | 页面 | 具体下哪个 |
|---|---|---|
| `flowhmr/sam/model.ckpt` | <https://huggingface.co/facebook/sam-3d-body-dinov3> | 登录并接受仓库条款，在 **Files and versions** 页下载根目录的 `model.ckpt`（约 2.1GB） |
| `flowhmr/sam/model_config.yaml` | 同上 | 同一页的 `model_config.yaml`（约 1.5KB） |
| `flowhmr/sam/assets/mhr_model.pt` | 同上 | 同一页 `assets/` 目录下的 `mhr_model.pt`（约 696MB） |
| `body_models/smplx/SMPLX_NEUTRAL.npz` | <https://smpl-x.is.tue.mpg.de/download.php> | 注册并登录 → **SMPL-X Model** 区选 **"Download SMPL-X v1.1 (NPZ+PKL, 830 MB)"** → 下 `models_smplx_v1_1.zip` → 解压取 `models/smplx/SMPLX_NEUTRAL.npz`。**不要**选 pkl、VPoser、SMPL-X 2020、Julia、male/female、removed-head-bun 变体 |
| `body_models/mano/MANO_RIGHT.pkl` | <https://mano.is.tue.mpg.de/download.php> | 注册并登录 → **Models & Code → Models & Code** → 下 `mano_v1_2.zip` → 解压取 `mano_v1_2/models/MANO_RIGHT.pkl`。**不要**选 SMPL+H 或 `MANO_LEFT.pkl` |

放好之后跑 `setup.bat --check`，这 5 个位置都会显示 OK。

每个权重旁边会有 `*.receipt.json`（记录大小与 mtime）。`--download` 会自动写这份回执；
手工拷进来的必须保留文件时间戳（用 `robocopy /DCOPY:DAT`），否则会被判定为文件损坏。

#### 配置 Blender / 3ds Max 可执行文件路径

同一份 `config.py`（首次运行自动生成，不入库）里还要填两个软件路径：

| 配置项 | 用途 | 示例 |
|---|---|---|
| `BLENDER_EXE` | 3D 预览（默认模型）把 SMPL 导出为 GLB | `r'C:\Program Files\Blender Foundation\Blender 2.90\blender.exe'` |
| `MAX_EXE` | BIP 导出，以及「预览模型=男/女」时的角色 GLB | `r'C:\Program Files\Autodesk\3ds Max 2016\3dsmax.exe'` |

留空时 `app.py` 会自动探测常见安装位置；探测不到会在启动时打印提示，说明哪个功能会受影响。
改完保存、重启 `Start.bat` 生效。只导出 BIP、不看网页 3D 预览时可以不装 Blender。

`setup.bat` / `setup.bat --check` 跑完会在控制台打印一份**搭建汇总**，列出还缺哪些手动文件和
对应的下载页，以及上面的路径配置提示。

## 安装要准备哪些东西

`video2motion/` 是推理链的落脚点，其中只有代码随仓库分发：

| 内容 | 体积 | 怎么得到 |
|---|---|---|
| 代码（本仓库，含 `video2motion/mocap`、`third_party`） | ~85 MB | `git clone` |
| `video2motion/runtime`、`runtime_exmr` | 10.5 GB | `setup.bat` 自动构建 |
| 模型权重：ExMR、Sapiens2-1B、HaMeR、YOLO | ~9.4 GB | `setup.bat` 自动下载并校验 |
| ffmpeg / ffprobe | ~280 MB | `setup.bat` 自动下载；已有则放 `video2motion/tools/bin/` 或加入 PATH |

## runtime 是怎么构建的

项目根目录的 `runtime-lock.json` 钉死了每套 runtime 的构成：Python 版本
（shared 用 3.10.22、exmr 用 3.12.10）和 182 个 wheel 的文件名、URL、sha256。
`setup.bat` 的第 3 步会：

1. 用 [uv](https://github.com/astral-sh/uv) 装好对应版本的独立 Python（本机缺 uv 时自动下载）；
2. 把 Python 复制成 `video2motion/runtime` / `runtime_exmr`；
3. 按锁文件逐个下载 wheel（缓存在 `.tools/wheels`，可断点续跑）、校验 sha256，
   用 `--no-deps` 精确安装；
4. 跑 `worker_boot.py --runtime-check` 自检。

单独重建某一套：`python build_runtime.py --group shared`；
换了缓存盘：`python build_runtime.py --root D:\v2m`（只影响输出位置，缓存仍在 `.tools`）。

## 其他命令

| 命令 | 作用 |
|---|---|
| `setup.bat` | **一条命令搭好**：网页环境 + ffmpeg + 两套 runtime + 公开权重 + 自检（已完成的跳过） |
| `setup.bat --venv-only` | 只建 `.venv` 并装依赖（`Start.bat` 首次启动自动用） |
| `setup.bat --build-runtime` | 重建两套推理 runtime（7.6GB 下载，10.5GB 落地） |
| `setup.bat --fetch-tools` | 下载 ffmpeg / ffprobe 到 `video2motion/tools/bin/`（约 114MB，sha256 校验） |
| `setup.bat --download` | 下载可公开获取的模型权重（9.4GB，断点续传 + sha256） |
| `setup.bat --check` | 只自检：依赖、ffmpeg、两套 runtime、关键模型 |
| `setup.bat --clean` | 删除运行产物（`tasks/`、`logs/`、临时参数文件） |
| `.venv\Scripts\python.exe app.py 8001` | 指定端口启动 |

## 仓库结构

```
app.py                    Flask 后端：上传、串行任务队列、BIP 导出、GLB 预览
exmr_pipeline.py          ExMR 段执行器：驱动 video2motion 的 worker 链，产出 BVH + npz
setup.py / setup.bat      一键搭建（环境 / runtime / 权重 / 自检 / 清理）
build_runtime.py          按 runtime-lock.json 重建推理 runtime
runtime-lock.json         runtime 的 Python 版本与 182 个 wheel 的 URL / sha256
Start.bat                 启动（首次自动建 .venv，异常自动重启最多 3 次）
clean_bvh_autodesk.py     BVH 清理（只用 --arm-only 做手臂 T→A）
convert_npz_22to24.py     SMPL 22 → 24 关节
bvh_to_bip.ms             3ds Max：BVH → biped .bip
max_export_fbx.ms         3ds Max：角色 + BIP → FBX（男/女预览用）
fbx_to_glb.py             Blender：FBX → GLB
blender_export_glb.py     Blender：SMPL npz → GLB（默认预览用）
failure_log.py            失败记录与重启计数
templates/index.html      单页前端
static/                   viewer.js、three.js、demo 示例
3DModelTemplate/          male / female 角色场景（.max + 贴图）
config.example.py         本机配置模板（Blender / 3ds Max 路径）
video2motion/             ExMR 推理链
  worker_boot.py / mocap/      worker 实现与 runtime 选择
  third_party/                 ExMR、GVHMR(hmr4d)、KimodoMotionCorrection（含 LICENSE）
  native_compat/               pytorch3d 兼容层
  runtime/  runtime_exmr/      安装时生成（Python 3.10 / 3.12）
  models/                      安装时下载（权重）
  tools/bin/                   ffmpeg、ffprobe
  cache/  projects/            运行时生成（视频暂存、工程、中间结果）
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

- **安装耗时长**：`--build-runtime` 7.6GB、`--download` 9.4GB，按带宽从几十分钟到几小时。两者都可断点续跑。
- **`--check` 报 `缺少 ffmpeg`**：跑 `setup.bat --fetch-tools`；也可自己把 `ffmpeg.exe`、`ffprobe.exe` 放进 `video2motion/tools/bin/`，或加入 PATH。
- **BIP 导出失败或卡住**：3ds Max headless 偶发被弹窗阻塞。BIP 失败会触发服务重启（退出码 42，最多 3 次）；GLB 预览失败只降级，不影响 BIP。
- **提示模型损坏 / 缺少模型**：模型旁的 `*.receipt.json` 记着文件大小与 mtime，手工搬运要保留时间戳（`robocopy /DCOPY:DAT`）。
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
| ExMR 推理环境 | `runtime` Python 3.10.22 + torch 2.7.1+cu128；`runtime_exmr` Python 3.12.10 + torch 2.8.0+cu128 |
| Blender | 2.90.1 + `smpl_blender_addon` |
| 3ds Max | 2016 |

8GB 显存能跑完整条管线，但长视频建议分批处理；如果显卡更好，推理会明显更快。

## 许可证

本项目自有代码（`app.py`、`exmr_pipeline.py`、`setup.py`、`build_runtime.py`、`*.ms`、
前端等）采用 [MIT 许可](LICENSE)。

但 MIT **只覆盖自有代码**：`video2motion/third_party/` 下的 ExMR / GVHMR 等按各自许可，
模型权重由使用者另行下载并按原许可使用。它们是非商业 / 研究用途许可，**本项目无权再授权**，
所以整个安装包对外只能是「教育、研究、非营利用途」。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 第三方组件与许可

本项目把 ExMR 推理链接了进来，所以**整个安装包仅限教育、研究与非营利用途**，
且不能整体再授权。完整清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，要点：

| 组件 | 许可 | 关键限制 |
|---|---|---|
| ExMR（代码 + 权重） | 自定义非商业许可（GVHMR 派生） | 禁止商用；衍生作品必须开源；商用需联系作者 |
| GVHMR（hmr4d） | 自定义非商业许可（ZJU） | 同上 |
| SAM 3D Body | SAM License（HF 门控） | 需登录接受条款；发表成果需引用 |
| Sapiens2（代码 + 权重） | Sapiens2 License（Meta） | 禁用于监控/生物特征识别/深度伪造；分发需附许可全文 |
| HaMeR | MIT | 保留版权声明；checkpoint 依赖 MANO |
| Ultralytics YOLOv8 | **AGPL-3.0** | 本地单机使用无影响；若做成对外服务需开源或购买商业授权 |
| SMPL-X / MANO | 非商业研究许可 | **禁止再分发**，只能各人自行注册下载 |
| three.js r160 | MIT | 已附带 LICENSE |
| KimodoMotionCorrection | Apache-2.0 | 保留 LICENSE 与 notices |

由此带来三条硬性要求：

1. **不得用于商业用途** —— 要用请分别联系 ExMR（Leibniz University Hannover）与 GVHMR（ZJU）的作者；
2. **不要把 SMPL-X / MANO 文件打包进任何分发包** —— 许可只授予注册者本人，本项目只提供下载地址；
3. **发表论文时按各项目要求引用**（ExMR、GVHMR、Sapiens2、SAM 3D Body、HaMeR）。

其他组件的完整版权声明留在原处：`video2motion/third_party/*/LICENSE`、
`video2motion/third_party/ExMR/THIRD_PARTY_NOTICES.md`、`video2motion/third_party/ExMR/licenses/`。
