# 交接文档 · 标循环 / Label Loop

版本：**v0.13.0**  
仓库：<https://github.com/cocoany/yolo-fast-label>

本文面向后续维护者，说明当前架构、运行方式、发布边界、已知限制和接下来的工作。面向使用者的步骤见 [README.md](README.md) 和 [操作教程](docs/OPERATION_GUIDE.md)。

## 1. 当前定位

这是一个本地单机 Web 工作台：

```text
图片 / 已有标注
   ↓
人工标注（含沉浸标注）
   ↓
数据增强 + YOLO 训练（本地 / 可选 GPU）
   ↓
项目模型或自定义 .pt 批量预标
   ↓
复查队列（草稿 → 确认 / 修正）
   ↓
导出 TXT / XML / JSON（或继续下一轮训练）
```

前端是 FastAPI 直接托管的原生 HTML / CSS / JavaScript，没有 Node 构建步骤。服务默认只监听 `127.0.0.1:8765`。训练、推理、图片和标注数据都在本机；只有公开模型搜索会访问外部模型平台。

## 2. 发布内容与隐私边界

当前 GitHub 仓库是一次 **干净历史的开源发布**，不包含旧 Gitee 仓库的历史提交或私有文件。以下内容不进入开源仓库：

- `studio_data/`：项目数据库、上传或导入的图片、标注、备份、模型输出、预览和本地搜索配置。
- `training/`：训练数据、数据集划分、实验记录、报告和权重。
- `exports/`、`output/`、`test/`：本地导出、可执行文件和联调输出。
- 任何模型权重：`*.pt`、`*.pth`、`*.onnx`、`*.exe`。
- `.claude/`、`.studio_logs/`、`.playwright-cli/` 和个人 IDE / 缓存目录。
- 旧版参考文件 `main.py`、`script.js`、`style.css`、`yolo_label.html` 及旧 `README.en.md`；它们与当前 FastAPI Studio 无运行依赖。
- `docs/screenshots/random_erasing_example.png`：含真实场景样例图；其余截图使用的是合成演示项目。

文档中的本机绝对路径示例已替换为通用文本。开源提交使用 GitHub noreply 身份，不使用个人邮箱。

**不要提交**：API Key、Token、`.env`、`studio_data/`、`training/`、模型权重、用户图片或任何内部标注。`.gitignore` 已覆盖这些路径，但 `git add -A` 前仍应检查 `git status`。

## 3. 运行与环境

### 环境

- Python 3.8+；当前开发和验证环境为 Windows 10/11。
- 依赖见 `requirements.txt`：FastAPI、Uvicorn、Pillow、PyYAML、Ultralytics、requests、lxml。
- 训练 / 推理使用 PyTorch。CPU 可运行；安装 CUDA 版 PyTorch 后 Ultralytics 会自动选择 GPU。
- 不需要 Node 运行时参与应用运行；`node --check` 只用于前端语法检查。

### 启动方式

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_studio.py --no-browser
```

- `打开工具.bat`：`launch_studio.py` 检查 `http://127.0.0.1:8765/api/health`；未运行时后台启动 `run_studio.py --no-browser`，等待就绪后打开浏览器；已经运行时直接打开浏览器。服务日志在 `.studio_logs/studio.log`。
- `start_studio.bat`：前台启动，便于看日志或 Ctrl+C 停止。
- `launch_studio.py` 也支持 `--no-browser`、`--port`；使用日志目录前会创建 `.studio_logs/`。

### 数据目录

默认 `studio_data/`，可用 `STUDIO_DATA_DIR` 指向别的目录：

- `studio.db`：项目、图片、类别、标注、模型、任务等 SQLite 数据。
- `projects/<id>/images/`、`external_models/`、`backups/`、`previews/`、`runs/` 等。
- `downloaded_models/`：模型搜索的默认下载目录。
- `model_search_config.json`：本机保存的搜索 / AI / 平台 API Key，文件权限尽量设为 `0600`；该文件不在 Git 中，接口只返回“是否配置”，不回显密钥。

`STUDIO_DATA_DIR` 必须在启动进程前设置。测试时应复制一份 `studio_data` 或创建新的数据目录，不要拿正式项目做覆盖范围、删除类别或导出覆盖测试。

## 4. 代码结构

### 后端 `studio/`

| 文件 | 职责 |
|---|---|
| `app.py` | FastAPI 入口；所有 REST API 路由、静态文件服务、请求模型 |
| `store.py` | SQLite 持久化；项目 / 图片 / 类别 / 标注 / 模型 / 任务、划分与统计 |
| `jobs.py` | 单线程任务队列：导入、训练、批量预标；服务重启将运行中任务标为失败 |
| `model_search.py` | 10 个公开模型来源适配器、AI 关键词扩展 / 重排、结果缓存与下载 |
| `custom_models.py` | 自定义 `.pt` 检测权重检查、基础架构识别、类别映射和登记 |
| `augment.py`、`offline_augment.py`、`offline_params.py`、`offline_geometry.py` | 在线 / 离线增强、方案管理、参数约束、几何变换 |
| `exporter.py` | TXT / XML / JSON 生成、文件夹直写与 ZIP |
| `quick_export.py` | 标注工作台“边标边存”和类别文件同步 |
| `label_importer.py` | 外部 TXT / XML / JSON 标注导入 |
| `system_dialogs.py` | 本机文件夹 / 文件选择窗口以及打开目录 |
| `importer.py` | 图片校验、去重、复制 |
| `demo.py` | 合成演示项目 |
| `config.py` | 路径、类别颜色、官方权重列表、默认设置 |

### 前端 `studio_web/`

- `app.js`：单页状态 `state`、视图渲染、轮询、`BoxEditor` 画布编辑器、沉浸模式、批量预标和公开模型搜索。
- `styles.css`：工作台、沉浸层、搜索面板、模型卡片和响应式布局。
- `index.html`：外壳、静态资源版本查询参数、启动页弹层。

应用中还有一份内置图谱式“操作教程”，与 `docs/OPERATION_GUIDE.md` 内容对应；改用户文案时优先改内置教程，避免两处严重不一致。

## 5. 关键功能实现说明

### 标注与画布

- `BoxEditor` 以归一化坐标 `(x, y, w, h)` 保存框，画布只负责像素映射与绘制。
- 画布尺寸随图片在页面中的显示尺寸变化（`ResizeObserver`），坐标映射使用图片 / canvas 的实际客户端矩形，而不是假设固定尺寸。
- 沉浸标注把同一个 `BoxEditor` 挂到全屏 overlay 的 `<img>/<canvas>` 上；通过重设 stage 的像素宽高而不是 CSS `transform: scale()` 来缩放，因此长宽比不变、指针命中框仍然正确。`state.editor` 指向当前活动编辑器。
- 快速确认、无目标、上一张 / 下一张会 flush 草稿并重新加载列表；确认不会自动把草稿设为标注以外的任何状态。

### 训练与预标

- 数据划分在首次训练时固定并复用；新增确认图片沿用已有划分。
- 训练、导入、预标共享一个单线程任务队列，避免争用 GPU / 显存。
- 预标结果全部写入草稿；`全部图片` 是显式覆盖操作，开始时先备份当前全部标注。
- 自定义模型加载只接受目标检测 `.pt`（Ultralytics 兼容）。对于无法从元数据识别基础架构的模型，要求人工选择基础架构；模型类别按名称映射到当前项目并自动补齐缺失类别。

### 导出

- 格式：TXT（`labels/confirmed`、`data.yaml` 等）、XML（Pascal VOC）、JSON（COCO）。
- 文件夹导出支持：
  - `direct`：直接写入所选目录，写入前必须确认；只覆盖本次同名文件，不删除无关旧文件；
  - `subfolder`：在所选父目录下新建默认的时间戳子文件夹。
- ZIP 导出通过临时目录打包后由 `FileResponse` 返回。

### 公开模型搜索 `studio/model_search.py`

入口：`POST /api/model-search/search`、`POST /api/model-search/download`、`GET/PUT /api/model-search/config`。

来源与实现方式：

| id | 来源 | 主要访问方式 | 直接下载 |
|---|---|---|---|
| `ultralytics` | Ultralytics Platform | 公共 Explore / 模型接口；官方签名文件 URL | `.pt` |
| `huggingface` | Hugging Face | API；默认 `hf-mirror.com`，可选官方 / Token | `.pt` / `.onnx` 等 |
| `roboflow` | Roboflow Universe | 官方 `/universe/search` 与 `ptFile`；**需要 API Key** | `.pt` |
| `modelscope` | ModelScope | 模型搜索 PUT API、仓库文件 API | `.pt` / `.onnx` / `.pth` |
| `kaggle` | Kaggle Models | 公共模型列表 / 详情 / 下载 API；可选 Basic 凭据 | 下载 tar.gz 后安全解压权重 |
| `github` | GitHub | 仓库搜索 + Git tree；可选 Token | raw 权重 |
| `mmyolo` | MMYOLO | 公开 Model Zoo 文档爬取 | 仅链接 / 需转换 |
| `paddle` | PaddleDetection | GitHub 模型窗文档爬取 | `.pdparams`，需转换 |
| `onnx` | ONNX Model Zoo | README 爬取 | 仅链接 |
| `nvidia` | NVIDIA TAO | 基础目录 | 仅链接 / 需 NGC |

实现要点：

- 搜索词先经过内置中文词典（如 `鱼类 → fish / fishery / fisheries / aquaculture / seafood`）；配置 AI Key 后再调用 OpenAI 兼容的 `/chat/completions` 做扩展和重排。AI Key 不配置时仍使用词典与规则排序。
- 各 provider 并行查询；返回统一的模型卡片字段。公开页面来源使用 `requests` + `lxml` / Markdown 解析，不依赖后端启动浏览器。
- 非 Platform 来源要有显式关键词命中才进入结果；Platform 使用相关度接口返回，在最终结果中为每个有命中的来源至少保留一张卡片（`MAX_RESULTS = 36`），保证“全平台”不会因排序截断而丢掉整个来源。
- 搜索时 `_RESULT_CACHE` 保存结果约 30 分钟，下载接口按 `result_id` 取回缓存的服务端结果，避免前端伪造任意下载 URL。重启服务会使旧结果 ID 失效。
- 下载：
  - 目标路径可为空（默认目录）或后端电脑上的绝对路径；不存在时递归创建。文件名会清洗，重名自动加后缀，不覆盖已有文件。
  - 单文件最大 3 GB；下载先写同目录临时文件再 `os.replace`，失败清理临时文件。
  - Kaggle 包在临时目录下载，只用安全 tar 成员解压权重，跳过绝对/上跳路径、非普通文件；多个权重时放入单独目录并返回主权重路径。
  - Platform 签名 URL 每次下载时重新获取，避免过期。
  - 来源缺少 Key 或接口不支持权重下载时，返回明确原因；UI 上显示“不可直接下载”或“未配置 Key”。
- 设置由 `update_config` 写 `model_search_config.json`；清空密钥通过 `clear_keys: true`（当前 UI 主要提供输入覆盖，接口支持全量清除）。
- **限制**：Roboflow 与真实 AI 提供方的在线调用未在真实 Key 下完整验证；AI 流程使用本地 mock OpenAI 接口测试。不同平台接口 / 反爬策略可能变化，出错时 UI 显示来源 `error` 状态并保留其他来源结果。

要新增来源：在 `PROVIDER_META` 加元数据，在 `_PROVIDER_FUNCTIONS` 加 provider 函数，使用 `_make_item` 生成统一卡片；需要下载时在 `_resolve_download` / `download_result` 分支解析。不要在结果中直接信任前端传入的 URL。

## 6. 发布前验证建议

本次实现后已做：

- `node --check studio_web/app.js`
- `.\.venv\Scripts\python.exe -m py_compile studio\app.py studio\model_search.py`
- 隔离数据目录启动 v0.13.0 测试服务；真实查询“鱼类”“YOLO”，检查来源状态、卡片中文摘要、相关度排序、下载路径与按钮。
- 真实下载 Hugging Face、GitHub、ModelScope、Kaggle 的小权重；用“载入预标”打开自定义模型确认窗口。
- 用本地 mock OpenAI 接口验证 AI Key 保存、不回显、关键词扩展、AI 中文标题 / 摘要 / 重排。
- 验证沉浸标注的等比滚轮缩放（例如 182% 时仍匹配 640×420 比例）、放大画框坐标、确认后保持缩放与滚动。

还没有自动化测试套件。后续改动至少重复上述语法检查；涉及任务队列、数据划分、导出、模型搜索时请增加隔离数据目录上的回归测试。可用 Playwright / Chrome 联调 UI；验证模型下载时不要把测试路径指向正式 `studio_data/`。

## 7. 已知限制与待办

1. **许可证未定**：仓库没有 `LICENSE`；Ultralytics 生态常涉及 AGPL-3.0，商业闭源使用及第三方模型许可需逐项确认后再公开。
2. **Roboflow**：需要真实 Key 才能测试搜索和下载；Cloudflare 会阻止普通页面爬取，所以使用官方 API / SDK 端点。
3. **AI 接口**：默认地址是 `https://api.deepseek.com/v1`、模型 `deepseek-chat`，但支持任何 OpenAI 兼容 `/chat/completions` 端点；真实提供方 / 不同模型对响应格式的兼容性需实际验证。
4. **格式兼容**：预标只接受 Ultralytics 兼容的目标检测 `.pt`。MMYOLO、PaddleDetection、ONNX、NVIDIA TAO 的卡片主要用于基础模型发现；分割 / 姿态 / OBB 等任务也只作为候选，不能直接预标。
5. **来源接口**：公开模型站点可能改版、限流或需要登录；参数错误、反爬或网络异常只影响该来源并显示为来源错误。Platform 的签名权重下载可能较慢。
6. **仅 detector**：应用不提供分类、分割、姿态、OBB 或视频任务的训练 / 预标；官方权重列表以 `config.AVAILABLE_WEIGHTS` 为准。
7. **Windows-first**：`打开工具.bat` / `start_studio.bat` 和系统文件夹选择依赖 Windows 桌面；其它平台可手工运行 `run_studio.py`，但文件夹选择窗口行为需再验证。
8. **安全**：模型搜索结果缓存 ID 只在单进程内存内；若将来部署多 worker，需把缓存 / 下载解析改为共享存储。不要暴露服务到不可信网络；当前没有用户认证。
9. **文档同步**：内置教程、`docs/OPERATION_GUIDE.md` 与 README 可能随迭代产生措辞差异；以界面内置教程为主要用户入口。

## 8. Git 与发布流程

- **本次发布记录（2026-12-31）**：干净历史的首次提交 `c3d3ac9` 已推送到 `https://github.com/cocoany/yolo-fast-label` 的 `main` 分支。仓库发布时保持私有（属于闭源测试阶段），公开前请按本节的许可证和隐私检查完成最终复核。已从 GitHub 重新克隆验证：远程内容为 48 个文件，不包含本机数据、权重、私有文件或排除的截图。
- 本地原有 `origin` 指向旧 Gitee 仓库；GitHub 发布采用一份干净历史的新提交，不包含旧仓库中追踪的 `yolov8n.pt` 和旧版参考文件。
- 首次发布步骤（维护者）：

```powershell
git init -b main
git add -A
git status --short                 # 确认没有 studio_data、training、*.pt、密钥、日志
git commit -m "Initial open-source import"
git remote add github https://github.com/cocoany/yolo-fast-label.git
git push -u github main
```

- 提交作者建议使用 GitHub noreply 地址，不填个人邮箱。
- GitHub 仓库当前可以是私有状态；公开前先完成许可证决定、隐私复核和一次干净的 `git status`。
- 修改文档或代码后务必确认没有把 `model_search_config.json`、导出的测试结果、浏览器测试截图或生成日志误加入暂存区。

## 9. 下一步建议

1. 决定 LICENSE（考虑 AGPL-3.0 兼容性）并加入仓库。
2. 为 `model_search`、导出和任务队列补一套轻量自动化测试（至少请求 mock 测试与核心纯函数测试）。
3. 加入 GitHub Actions 做 Python 编译 / JavaScript 语法检查。
4. 在获得 API Key 后实际验证 Roboflow 和真实 AI 接口，并记录示例配置。
5. 根据用户反馈补充模型搜索的来源筛选、分页和下载进度条。
6. 将用户可见的版本号和 `studio/__init__.py` 保持同步；升级前端静态资源时同时更新 `studio_web/index.html` 的 `?v=` 查询参数。
