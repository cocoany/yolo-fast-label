# 标循环 · Label Loop

[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Platform: Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11-lightgrey.svg)](#快速启动)
[![Syntax CI](https://github.com/cocoany/yolo-fast-label/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cocoany/yolo-fast-label/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/cocoany/yolo-fast-label?style=flat&logo=github)](https://github.com/cocoany/yolo-fast-label/stargazers)

**简体中文** | [English](README.en.md)

一个本地运行的 YOLO 闭环标注与主动学习工作台：**人工标注 → 数据增强 → 训练 → 批量预标 → 复查 → 导出 → 再训练**。后端使用 FastAPI，前端是无需构建的原生 HTML / CSS / JavaScript，面向 Windows 单机使用，数据默认保存在本机。

<img src="docs/screenshots/demo.gif" width="900" alt="标循环 9 秒演示：标注 → 训练 → 预标 → 复查 → 导出">

当前版本：**v0.14.1** · [GitHub 仓库](https://github.com/cocoany/yolo-fast-label) · [交接文档](HANDOFF.md) · [操作教程](docs/OPERATION_GUIDE.md) · [更新日志](CHANGELOG.md)

许可证：**AGPL-3.0-or-later** · [贡献指南](CONTRIBUTING.md) · [安全政策](SECURITY.md) · [第三方许可声明](THIRD_PARTY_NOTICES.md)

## 为什么是标循环

- **一个本地工作台，从标注走到再训练**：不用在标注工具、训练脚本、预标脚本和导出脚本之间来回切换。
- **模型先画，人只做判断**：预标注结果全部是草稿；只有人工确认或确认无目标的图片才会进入训练集。
- **高置信可批量接受，但人工改过的框不会被批量误收**：修改任意框后该框的旧模型置信度失效；只有整张草稿的所有框都保留模型分数且全部达到阈值，才允许整图批量确认，空结果草稿不会被批量接受。
- **多模型叠加预标**：一个模型标不全时，叠加第二个模型只替换指定类别的旧模型框，其他类别框和所有手动框保留。
- **数据、训练、导出默认留在本机**：图片与标注保存在本地 `studio_data/`；只有公开模型搜索、模型下载和你主动配置的 AI 接口会访问外部网络。

## 和常见工具的定位差异

| | 标循环 · Label Loop | Label Studio | CVAT | Roboflow | Supervisely |
|---|---|---|---|---|---|
| 形态 | 本地单机 Web 工作台，Windows 一键脚本 | 通用标注平台，可自托管 | 自托管（Docker） | 云端平台为主 | 平台 / 企业自托管 |
| 上手门槛 | 解压 + Python venv，无需账号 / Docker | 需部署，扩展功能常配 Docker / ML backend | 需 Docker，自托管配置较多 | 注册账号，使用云服务 | 注册账号 / 企业部署 |
| 模型预标 | 内置，项目模型或自定义 `.pt` | ML backend 支持 | 支持模型辅助标注 | 支持 | 支持 |
| 应用内直接训练 YOLO | ✅ 内置训练、模型血缘、快照 | 需外部训练 / 企业版流程 | 需外部训练或集成 | ✅ 云端训练 | ✅ 平台内训练（按方案） |
| 训练与导出共用同一套增强方案 | ✅ 24 项参数，训练 / 离线导出一致 | 取决于后端配置 | 不以此为主要流程 | ⚠️ 预处理 / 增强分别配置 | ⚠️ 取决于流程 |
| 数据默认完全留在本机 | ✅ | ✅（自托管时） | ✅（自托管时） | ❌ 云端 | ⚠️ 取决于部署 |
| 多人协作 / 权限 / 多任务 | ❌ 单用户 | ✅ | ✅ | ✅ | ✅ |
| 任务类型 | 仅目标检测（TXT / XML / JSON 导出） | 图像 / 文本 / 音频等 | 图像 / 视频 / 3D 等 | 多类检测 / 分类 / 分割等 | 多类视觉任务 |

> 上表用于说明产品定位，不是完整功能评测；各平台功能、部署方式与许可会变化，以官方最新文档为准（核对日期：2026-12-31）。

**适合**：个人开发者、小团队、Windows 桌面、数据不能出网的 YOLO 目标检测项目。  
**不适合**：需要多人分角色 / 权限 / 审批的团队，或需要分割 / 姿态 / OBB / 视频等任务的项目；当前只支持目标检测，Linux / macOS 需手工启动，文件选择方式见下文。

## 界面截图

![标注工作台](docs/screenshots/label.png)

## 功能概览

- **标注工作台**：多项目管理、类别增删改、拖拽画框、移动、四角缩放、删除、改类别、撤回 / 重做、自动保存、确认标注 / 确认无目标；支持浏览器上传和本机文件夹导入图片。
- **导入已有标注**：YOLO TXT、Pascal VOC XML、COCO JSON；类别按名称自动匹配或补充；默认只补未标注图片，可选择覆盖。
- **边标边存**：选择本机文件夹和 TXT / XML / JSON 类型后，切换图片时自动写入单张标注文件，并维护 `classes.txt` 与 `autosave_manifest.json`。
- **沉浸标注**：全屏标注工作区；右侧显示已标注数量、进度、当前第几张和筛选内总数；画布支持滚轮等比缩放、适应窗口、中键拖动平移，放大不改变长宽比。
- **数据增强**：24 项增强参数、4 个内置方案和自定义方案；同一套方案支持训练时的在线增强和导出的离线增强；训练 / 验证 / 测试集的划分固定。
- **训练与模型**：支持 YOLO26、YOLO11、YOLOv8 官方权重和项目内续训；单线程任务队列、按轮保存模型和评测结果；无 CUDA 时自动回退 CPU。
- **批量预标**：使用项目模型或自定义 `.pt` 权重；类别按名称映射、缺失类别自动创建；支持仅未标注 / 未标注 + 草稿 / 全部（含已确认，覆盖前备份）三种预标范围，以及“叠加到已有草稿”的第四种范围；可试跑 20 张。
- **多模型叠加预标**：先用一个模型（如头盔）生成草稿，再切换成另一个模型（如反光背心），处理范围选择“叠加到已有草稿”并勾选第二个模型负责的类别。新模型只替换勾选类别的旧模型框，其他类别框、手动修改的框和手动框保留；只处理已有草稿，已确认 / 无目标图片不动。
- **公开模型搜索**：批量预标右侧输入目标（如“鱼”“安全帽”“车辆”），先把目标翻译成英文、生成相关英文检索词并并行搜索 10 个来源，再读取来源网页标题和简介；卡片主标题保留网页原名（Hugging Face 模型卡 H1、Ultralytics 数据集页 H1 等），配置 AI 后另显示简短“AI 中文名”并生成中文简介与相关度重排。卡片标出“基于 YOLO26s / YOLOv8n 等”架构版本、来源、许可证和下载按钮；下载时显示真实百分比、已下载字节 / 总大小，完成后符合条件 `.pt` 可继续“载入预标”。
- **复查队列**：空结果优先、低置信优先；支持人工改框、确认、确认无目标和批量接受草稿。
- **导出数据集**：TXT / XML / JSON；可直接写入所选文件夹（覆盖同名文件前确认）或在所选位置新建子文件夹；也可下载 ZIP。
- **Agent Skill**：[`yolo-model-search`](.agents/skills/yolo-model-search/SKILL.md) 让 coding agent 通过本机接口搜索、比较和下载公开模型。

## 快速启动

需要 Python 3.8+（Windows 10/11 是主要验证环境）。图片推理和训练默认使用 CPU；如果已安装 CUDA 版 PyTorch，会自动使用本机 GPU。

```powershell
# 在仓库根目录创建环境
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 前台启动并自动打开浏览器
.\.venv\Scripts\python.exe run_studio.py
```

启动后打开 <http://127.0.0.1:8765>。Windows 用户也可以直接双击：

- **`打开工具.bat`**：如果服务未运行，会在后台启动、等待服务就绪并打开浏览器；如果已经在运行则直接打开。
- **`start_studio.bat`**：在前台启动并保留控制台日志。

常用参数：

```powershell
.\.venv\Scripts\python.exe run_studio.py --port 8770
.\.venv\Scripts\python.exe run_studio.py --no-browser
```

### Linux / macOS 选择本机文件和目录

安装依赖后，在图形桌面运行 `python run_studio.py`。窗口会弹在**运行后端的电脑**上。Linux 优先用 Zenity，macOS 优先用系统选择器（`osascript`）。工具缺失或启动失败时，标循环会尝试 Python 自带的可选模块 `tkinter`。主动取消不会再次弹窗。

如果没有窗口，先在同一环境运行 `python -m tkinter`，检查能否打开测试窗口。Debian / Ubuntu 使用系统 Python 时可安装 `python3-tk`。无图形桌面时，可用「＋ 图片」从浏览器上传图片，导出时可选下载 ZIP。

## 公开模型搜索

在 **批量预标 → 找开源 YOLO 模型** 中使用。当前接入：

| 来源 | 说明 |
|---|---|
| Ultralytics Platform | 官方与社区公开 YOLO 模型，按场景 / 任务检索，下载 `.pt` |
| Hugging Face | 社区微调模型；按 `hf-mirror.com` → `huggingface.co` 顺序读取，端点固定不开放设置 |
| Roboflow Universe | 场景模型丰富；搜索和下载需要 Roboflow API Key |
| ModelScope 魔搭 | 官方与社区模型，包含部分中文场景模型 |
| Kaggle Models | 官方与少量社区模型；自动下载并解压 PyTorch 模型包 |
| GitHub | 项目仓库中的微调权重；未配置 Token 时匿名 API 限额较低 |
| MMYOLO | OpenMMLab 系列基础模型库；多为 COCO 权重，需要转换 |
| PaddleDetection | PP-YOLOE 等基础模型库；需要 Paddle 推理或转换 |
| ONNX Model Zoo | 传统 YOLOv2 / v3 / v4 ONNX 模型 |
| NVIDIA TAO | YOLO 基础模型；权重需 NGC 账号从官方下载 |

搜索流程：**中文目标 → AI 翻译成英文 / 生成相关词 → 全平台搜索 → 读取来源网页详情 → 中文简介、相关度重排**。卡片标题不再统一套用查询词，而是按网页定名：

- **Hugging Face**：读取模型页 `/owner/repo`，标题取模型卡片里的 `div.model-card-content h1`（如 `lambari-fish-counting-yolo26s-640-v1` 或模型 README 自定义标题 `Yolo11n Fish Detector | Grayscale`）；仓库完整名作为副标题。简介素材来自 README / 模型卡。
- **Ultralytics Platform**：进入模型的关联数据集页（如 `https://platform.ultralytics.com/joe-mar-closa/datasets/freshness-detection-of-nile-tilapiav11-freshness-detection-of-nile-tilapiayolo26`），标题取页面 `h1`，简介取数据集说明段落；卡片“来源页面”也指向该数据集页。没有关联数据集时进入对应项目页并取项目 `h1`，简介使用模型详情中的训练和指标信息。
- **其他来源**：使用各自网页 / 仓库 / 模型详情返回的实际名称（GitHub 仓库名、ModelScope 中文名或模型名、Kaggle 标题等），不再全部变成同一个通用标题。

配置可用的 AI 接口后，AI 会在原名下方生成一个简短中文别名（界面标为“AI 中文名 · …”，接口字段为 `title_zh`），并用 2–3 句中文概括网页简介；卡片 `p.model-summary` 始终显示中文简介。没有 AI Key 时，标题仍保留网页原名，简介由模型说明中的用途 / 场景、架构、训练信息（预训练权重、输入尺寸、轮数）、数据规模（帧数、标注框）和指标确定性生成，不是简单罗列元数据。结果卡片保留架构标识（如“基于 YOLO26n”）、来源、任务、兼容性、类别、许可证、相关度和下载进度。

下载通过后端任务执行：界面显示真实进度条（百分比、已下载字节 / 总大小、下载中 / 解压中状态）；服务器没有返回总大小时使用不确定进度动画。下载完成后卡片显示保存路径和“载入预标”按钮（仅 Ultralytics 兼容 `.pt`）。

在 **API / AI 设置** 中，固定展示的只有默认 **DeepSeek** 的 API 地址、模型名（默认 `deepseek-chat`）和 API Key；这些由使用者自行填写。其他 OpenAI 兼容 AI 接口通过“＋ 添加 AI 接口”手动添加（名称、API 地址、模型名、Key，并可选择当前使用的接口）；Hugging Face、Roboflow、ModelScope、GitHub、Kaggle 平台凭据通过“＋ 添加平台 API”逐项手动添加，可删除或更换。**不再固定展示或保留 Hugging Face 端点、Roboflow API Key、ModelScope Token、GitHub Token、Kaggle 凭据等字段**；Roboflow Universe 只有在用户手动添加其 API Key 后才启用。API Key 只保存在运行后端本机的 `studio_data/model_search_config.json`（该文件不会进入 Git，也不会回显到浏览器）；不配置任何 Key 时，公开来源仍能匿名搜索。

> 网络说明：搜索和下载会把搜索词 / 模型标识发送给对应模型平台，下载权重时由平台或 CDN 提供文件；**项目图片、标注和训练数据不会发送到这些模型平台**。如果启用 AI Key，搜索词和候选模型元数据会发送到你配置的 AI 接口。各平台的模型许可证和下载条款请以来源页面为准。

## 数据与隐私

- 项目图片、标注、模型、增强结果和训练记录默认全部保存在本机 `studio_data/`，可通过环境变量 `STUDIO_DATA_DIR` 修改位置。
- `studio_data/`、`training/`、`exports/`、`output/`、`test/`、模型权重（`*.pt` / `*.pth` / `*.onnx`）、日志、本机 API Key 和 `.claude/` 等本地配置均在工作区忽略规则中。
- 对外发布前请保留 `.gitignore` 的排除规则；不要把测试项目、客户图片、内部训练集、作者账号、个人路径或 API Key 提交到仓库。
- 提交问题时如果必须附日志或截图，请先移除项目名称、文件名、本机路径和 API Key。
- 服务默认只监听 `127.0.0.1`，目前没有用户认证；不要把服务直接暴露到公网或不受信任的网络。只加载来源可信的 `.pt` 模型权重，更多说明见 [SECURITY.md](SECURITY.md)。

## 模型搜索 Agent Skill

仓库自带 [`.agents/skills/yolo-model-search/SKILL.md`](.agents/skills/yolo-model-search/SKILL.md) 和一个仅使用 Python 标准库的 [CLI 脚本](.agents/skills/yolo-model-search/scripts/model_search_cli.py)：

```powershell
# 查询来源和 Key 配置状态（不显示密钥）
.\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py status

# 搜索中文目标
.\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py search "鱼类" --limit 8

# 下载刚搜索出的模型到指定目录
.\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py download RESULT_ID --dir "D:\models"
```

CLI 默认访问 `http://127.0.0.1:8765`；结果 ID 在服务端缓存约 30 分钟，过期后重新搜索。CLI 的 `download` 是同步调用（完成后输出保存路径），界面上的卡片下载才是带百分比的后台任务；搜索输出会显示中文标题、架构版本和中文摘要。

## 项目结构

```text
run_studio.py                 Studio 启动入口
launch_studio.py              后台启动、就绪检查与复用检测
打开工具.bat / start_studio.bat Windows 启动脚本
requirements.txt              Python 依赖
README.en.md                  English README
LICENSE                       AGPL-3.0-or-later 完整许可证文本
CONTRIBUTING.md               贡献指南
SECURITY.md                   安全政策与漏洞报告方式
CODE_OF_CONDUCT.md            社区行为准则
THIRD_PARTY_NOTICES.md        第三方组件、模型来源与许可说明
CHANGELOG.md                  更新日志
.github/                      Issue / Pull Request 模板与语法检查 CI

studio/                       后端（FastAPI）
  app.py                      页面服务和 API 路由
  store.py                    SQLite 项目、图片、标注、模型和任务存储
  jobs.py                     导入 / 训练 / 预标单线程队列
  model_search.py             公开模型搜索、AI 重排、爬取与下载
  custom_models.py            自定义 .pt 模型识别与登记
  augment.py / offline_*.py   数据增强引擎、参数和离线导出
  exporter.py                 数据集导出与文件夹写入
  quick_export.py             边标边存
  label_importer.py           标注导入
  system_dialogs.py           本机文件夹 / 文件选择
  demo.py                     演示项目

studio_web/                   前端
  index.html
  app.js                      页面渲染、画布编辑器、搜索与 API 调用
  styles.css

docs/                         操作教程、界面截图与展示素材
docs/screenshots/demo.gif      9 秒流程演示（合成数据）
docs/assets/social-preview.png 社交分享预览图（1280×640）
.agents/skills/               Agent Skill：公开 YOLO 模型搜索
```

## 开发检查

```powershell
node --check studio_web\app.js
.\.venv\Scripts\python.exe -m compileall -q studio
.\.venv\Scripts\python.exe -m py_compile run_studio.py launch_studio.py
```

GitHub Actions 会在 Python 3.8 和 Node.js 20 上执行同类语法检查（`.github/workflows/ci.yml`）。当前还没有完整的自动化测试套件，行为性改动请在隔离数据目录上手工验证受影响的流程。

UI 联调建议用隔离数据目录，不要直接对正式 `studio_data/` 做破坏性测试：

```powershell
$env:STUDIO_DATA_DIR = "D:\temp\studio_ui_test"   # 复制一份 studio_data 后再测试
.\.venv\Scripts\python.exe run_studio.py --no-browser --port 8766
```

更完整的架构、发布检查、已知限制和数据边界见 [HANDOFF.md](HANDOFF.md)。

## 许可证

本项目采用 **GNU Affero General Public License v3.0 或任何更晚版本**（SPDX：`AGPL-3.0-or-later`）。完整条款见 [LICENSE](LICENSE)。

- 你可以免费使用、修改、分发和商用，但分发修改版时须按 AGPL 提供对应源代码，并让整个作品继续按 AGPL 授权。
- 如果你修改了本项目并通过网络向用户提供交互服务，须以显著方式向这些用户提供对应源代码，即使你并没有分发安装包。
- 本项目的关键依赖 Ultralytics YOLO 采用 AGPL-3.0 / Enterprise 双许可。若要把 Ultralytics YOLO 用于闭源商业产品、私有内部工具、SaaS 或嵌入式设备而不愿按 AGPL 开源整个项目，需要自行取得 Ultralytics 的商业许可。
- 第三方模型、公共模型平台上的权重和数据集有各自的许可证，不在本项目许可证的覆盖范围内；本仓库不包含模型权重。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

参与贡献请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)；发现问题请按 [SECURITY.md](SECURITY.md) 处理安全漏洞；社区交流请遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。

## 致谢

感谢 Ultralytics、FastAPI、OpenMMLab、PaddlePaddle、ONNX Model Zoo、Kaggle、Hugging Face、Roboflow、ModelScope 等开源项目与公开模型社区。各来源的模型与数据集权利归原作者所有。
