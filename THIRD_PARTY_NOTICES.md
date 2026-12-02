# 第三方组件声明 / Third-party notices

本仓库（下称"本项目"）只包含自有代码与少量第三方代码、模型。**本项目的自有代码不含任何
可用于商业用途的授权**，理由见下文 ExMR / GVHMR 的条款；整个安装包仅限
**教育、研究与非营利用途**。

第三方组件各自保留其原有许可，本文件只做汇总；权威文本在对应目录内。

## 一、随仓库分发的代码

| 组件 | 位置 | 许可证 | 需要履行的义务 |
|---|---|---|---|
| ExMR | `video2motion/third_party/ExMR/` | 自定义非商业许可（GVHMR 派生，Copyright 2025-2026 Leibniz University Hannover） | 保留 LICENSE 与版权声明；衍生作品必须开源；禁止商用；商用需联系作者 |
| GVHMR (hmr4d) | `video2motion/third_party/GVHMR/` | 自定义非商业许可（Copyright 2022-2023 ZJU 3D Vision Group） | 同上；商用联系 xwzhou@zju.edu.cn |
| KimodoMotionCorrection | `video2motion/third_party/KimodoMotionCorrection/` | Apache-2.0 | 保留 LICENSE 与 notices |
| ExMR 内置的 DINOv3 / SAM 3D Body / Sapiens2 / HaMeR 代码 | `third_party/ExMR/third_party/` | 各自许可 | 见 `third_party/ExMR/THIRD_PARTY_NOTICES.md` |
| three.js r160 | `static/vendor/three/` | MIT | 保留 LICENSE（已附） |

## 二、运行时安装的 Python 包

两套推理 runtime 由 `runtime-lock.json` 构建，全部来自 PyPI / PyTorch 官方源，
各自许可见安装后的 `*.dist-info`。其中需要特别注意：

| 包 | 许可证 | 说明 |
|---|---|---|
| `ultralytics`（含 YOLOv8 权重） | **AGPL-3.0** | `app.py` 默认只监听 127.0.0.1，是本地单机服务、不对外提供网络服务，因此不触发 AGPL 第 13 条；若改成监听 0.0.0.0 或对局域网/公网提供服务，需要一并开源或购买 Ultralytics 商业授权 |
| `smplx`、`opencv-python`、`timm`、`pytorch3d` | MIT / Apache-2.0 / BSD-3 | 常规署名即可 |

## 三、需要用户自行下载的模型权重

| 模型 | 来源 | 许可证 | 本项目是否分发 |
|---|---|---|---|
| ExMR | `twehrbein/ExMR`（Hugging Face） | 非商业（与 ExMR 代码同许可） | 否，`setup.bat --download` 由用户下载 |
| Sapiens2-1B | `facebook/sapiens2-pose-1b` | Sapiens2 License（Meta） | 否，用户下载；许可全文随 ExMR 代码一同分发 |
| SAM 3D Body | `facebook/sam-3d-body-dinov3` | SAM License（门控，需登录接受条款） | 否，用户下载 |
| HaMeR | `geopavlakos/HaMeR`（HF Space） | MIT（checkpoint 依赖 MANO） | 否，用户下载 |
| SMPL-X Neutral | smpl-x.is.tue.mpg.de | 非商业研究许可，**禁止再分发** | 否，必须用户本人注册下载 |
| MANO Right | mano.is.tue.mpg.de | 非商业研究许可，**禁止再分发** | 否，必须用户本人注册下载 |

## 四、使用限制（请务必阅读）

1. **不得商用。** ExMR / GVHMR 明确写着 "for educational, research and non-profit purposes only"，
   且 "Any modification based on this work must be open-source and prohibited for commercial use"。
   想商用必须分别联系两边的作者取得授权。
2. **不得再分发 SMPL-X / MANO 模型文件。** 这两个是 Max Planck 学会的注册制模型，许可只授予
   注册者本人。本仓库因此只提供下载地址，不提供文件。
3. **引用要求。** 使用本工具产出的结果发表论文时，需要引用 ExMR、GVHMR、Sapiens2、SAM 3D Body、
   HaMeR 等对应论文（各项目页面列出了应引用的条目）。
4. **Sapiens2 额外限制。** 不得用于监控、生物特征识别、深度伪造等用途，见
   `video2motion/third_party/ExMR/licenses/Sapiens2_LICENSE.md`。

## 五、本项目自有代码

`app.py`、`exmr_pipeline.py`、`setup.py`、`build_runtime.py`、`*.ms`、`templates/`、
`static/` 下的前端等原创代码采用 **MIT 许可**（见仓库根目录 `LICENSE`）。

MIT 只覆盖上述自有代码，不覆盖本文件第一到第三节列出的第三方组件与模型权重，
它们各自的许可更严格（非商业 / 不可再分发），本项目无权代为再授权。
因此**整个仓库与安装包只能用于教育、研究与非营利用途**。

## 六、演示素材

`static/demo/` 下的示例视频，以及 `docs/showcase/` 中由它们生成的截图、GIF、演示视频，
原始素材下载自抖音平台，著作权归原作者所有。本项目仅将其用于非商业的功能演示与效果
展示，不主张任何权利，也不授予使用者任何再分发许可。权利人如认为这些素材不宜出现在
本项目中，可通过仓库 Issue 联系维护者，我们会尽快移除。基于这些素材导出的 BIP / GLB /
npz 等示例文件同样仅限非商业用途。

`3DModelTemplate/` 下的角色场景文件用于 3D 预览演示，请使用者自行确认其授权状态。
