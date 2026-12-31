# 交接文档 · 标循环 / Label Loop

版本：**v0.14.1**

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
| `system_dialogs.py`、`tk_picker.py` | 本机文件夹 / 文件选择、独立子进程中的 Tk 回退以及打开目录 |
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
- **多模型叠加预标（v0.14.0）**：`POST /predict` 支持 `scope="stack"` 和 `stack_classes`（当前模型类别 key 列表）。只处理 `status='draft'` 的已有草稿；`store.list_all_images_for_job("stack")` 对应该范围。正常预标模型仍用 `save_prediction` 整图写草稿；叠加使用新增的 `store.save_stacked_prediction`：在同一事务里读取草稿，仅移除勾选类别中 `source="model"` 的旧模型框，保留其他类别和所有非模型框（手动框 / 手动修改框），追加新模型框，按分数重排并返回最终框数。`_predict_job` 只把 `key in stack_class_set` 的预测框交给合并函数；不写入未勾选类别。合并后 `review_flag` 按最终框重算：空框 `empty`、含手动框 `manual`、有低于 `review_threshold` 的模型框 `low_conf`、否则 `high`。`updated_at <= started_at` 与 `status='draft'` 是原子保护条件，已确认 / 无目标 / 任务开始后被人改过的图片不会被修改。空结果只移除选中类别的旧模型框，不会把其他类别框清空，也不会把已确认图片改成草稿。API 在入队前验证 `stack_classes` 非空、属于当前模型且属于项目类别；任务内再次验证。
- **叠加 UI**：批量预标的处理范围新增“叠加到已有草稿（推荐多模型分工）”；选中时显示当前模型全部类别复选框（默认全选，`predStackClass`）和“叠加时只写入这些类别”说明。试跑按钮变为“叠加试跑 20 张”，全量按钮变为“叠加预标全部草稿 →”，目标数按 `stats.draft` 计算；全量会二次确认说明保留其他类别 / 手动框并只替换选中类别模型框。类别过多时 `.stack-class-grid` 最高约 180px 并内部滚动；`.predict-left` / `.predict-left-col` 使用 `minmax(0,1fr)` 防止大量类别复选项把左栏撑宽覆盖模型搜索面板。
- 自定义模型加载只接受目标检测 `.pt`（Ultralytics 兼容）。对于无法从元数据识别基础架构的模型，要求人工选择基础架构；模型类别按名称映射到当前项目并自动补齐缺失类别。

### 导出

- 格式：TXT（`labels/confirmed`、`data.yaml` 等）、XML（Pascal VOC）、JSON（COCO）。
- 文件夹导出支持：
  - `direct`：直接写入所选目录，写入前必须确认；只覆盖本次同名文件，不删除无关旧文件；
  - `subfolder`：在所选父目录下新建默认的时间戳子文件夹。
- ZIP 导出通过临时目录打包后由 `FileResponse` 返回。

### 公开模型搜索 `studio/model_search.py`

入口：`POST /api/model-search/search`、`POST /api/model-search/download`（同步，供 Agent Skill CLI）、`POST /api/model-search/download/start`、`GET /api/model-search/download/status/{task_id}`、`GET/PUT /api/model-search/config`。

来源与实现方式：

| id | 来源 | 主要访问方式 | 直接下载 |
|---|---|---|---|
| `ultralytics` | Ultralytics Platform | 公共 Explore / 模型接口；官方签名文件 URL | `.pt` |
| `huggingface` | Hugging Face | API；固定按 `hf-mirror.com` → `huggingface.co`，Token 仅在用户手动添加平台 API 后使用 | `.pt` / `.onnx` 等 |
| `roboflow` | Roboflow Universe | 官方 `/universe/search` 与 `ptFile`；**需要 API Key** | `.pt` |
| `modelscope` | ModelScope | 模型搜索 PUT API、仓库文件 API | `.pt` / `.onnx` / `.pth` |
| `kaggle` | Kaggle Models | 公共模型列表 / 详情 / 下载 API；Basic 凭据由用户手动添加 | 下载 tar.gz 后安全解压权重 |
| `github` | GitHub | 仓库搜索 + Git tree；Token 由用户手动添加 | raw 权重 |
| `mmyolo` | MMYOLO | 公开 Model Zoo 文档爬取 | 仅链接 / 需转换 |
| `paddle` | PaddleDetection | GitHub 模型窗文档爬取 | `.pdparams`，需转换 |
| `onnx` | ONNX Model Zoo | README 爬取 | 仅链接 |
| `nvidia` | NVIDIA TAO | 基础目录 | 仅链接 / 需 NGC |

实现要点：

- 搜索词流程：当前 AI 接口通过 OpenAI 兼容的 `/chat/completions` 先把查询翻译成英文（`query_en`），再生成相关英文检索词；各来源用英文词并行检索；随后 AI 对候选按相关度重排，并依据页面标题 / description / classes / license / metrics / architecture 生成简短中文别名和 2–3 句中文简介。
- **标题与简介来源（v0.13.3）**：卡片标题不再统一套用查询词。`_make_item` 增加 `source_title` 作为来源网页原名；`title` 同步为原名，`original_title` 保存仓库完整名或原 `项目 / 模型` 组合。Hugging Face 在 API / README 之外抓取模型页，取 `div.model-card-content h1` 文本作为标题（原始页面示例：`lambari-fish-counting-yolo26s-640-v1`、`Yolo11n Fish Detector | Grayscale`）；Ultralytics Platform 在模型详情中读取 `dataset.{owner,dataset}`，进入 `https://platform.ultralytics.com/{owner}/datasets/{dataset}`，取页面任意 `h1` 作为标题、取 `p.leading-relaxed`（回退 `meta[name=description]`，排除平台通用文案）作为简介，并将卡片 `url` 指向该数据集页；没有关联数据集时进入 `/{owner}/{project}` 取项目 `h1`，简介继续使用模型详情中的 `baseModel` / epochs / metrics。其他来源使用自身网页 / 仓库 / 模型详情名称。前端 `h3` 优先显示 `source_title`；AI 生成的 `title_zh` 不再覆盖主标题，而是作为绿色副标题“AI 中文名 · …”显示；`original_title` 作为更小的原名 / 仓库名行。
- **AI 别名与中文简介**：AI 返回的中文名称仍写入 `title_zh`（清理 `中文：` 前缀），中文简介写入 `summary`，前端始终把 `summary` 放在 `p.model-summary`。未配置 AI Key 或 AI 失败时 `title_zh` 回退为 `source_title`（页面原名，不保证是中文），`_fallback_intro` 从页面 / 模型说明提取用途、场景、架构、训练信息（COCO 预训练权重、输入尺寸、训练轮数）、数据规模（视频帧、标注框、类别数）和指标生成中文介绍。`_domain_subject` 按页面文字识别鱼类、罗非鱼、船只、车辆、洪水、海洋塑料垃圾等主题，避免把搜索“鱼”返回的船只 / 塑料模型误写成鱼类检测；没有明确主题时只写中性的目标检测介绍。
- 架构识别：`_detect_architecture` 从模型名、tags、README/描述、权重文件名等识别规范化的 `YOLO26s`、`YOLO11n`、`YOLOv8n`、`YOLOX`、`YOLOE` 等；Platform 额外请求模型详情读取 `baseModel` / `metrics`，Hugging Face 抓取模型 README（`raw/main/README.md`）和模型页标题，ModelScope 抓取模型详情里的 `ReadMeContent` / `ChineseName` / `License`。来源没有标注版本时 `architecture` 返回空字符串，前端显示“YOLO 版本未标注”，不做猜测。
- 各 provider 并行查询；返回统一的模型卡片字段。公开页面来源使用 `requests` + `lxml` / Markdown 解析，不依赖后端启动浏览器。
- 非 Platform 来源要有显式关键词命中才进入结果；Platform 使用相关度接口返回，在最终结果中为每个有命中的来源至少保留一张卡片（`MAX_RESULTS = 36`），保证“全平台”不会因排序截断而丢掉整个来源。
- 搜索时 `_RESULT_CACHE` 保存结果约 30 分钟，下载接口按 `result_id` 取回缓存的服务端结果，避免前端伪造任意下载 URL。重启服务会使旧结果 ID 失效。
- 下载：
  - 目标路径可为空（默认目录）或后端电脑上的绝对路径；不存在时递归创建。文件名会清洗，重名自动加后缀，不覆盖已有文件。
  - 单文件最大 3 GB；下载先写同目录临时文件再 `os.replace`，失败清理临时文件。
  - Kaggle 包在临时目录下载，只用安全 tar 成员解压权重，跳过绝对/上跳路径、非普通文件；多个权重时放入单独目录并返回主权重路径。
  - Platform 签名 URL 每次下载时重新获取，避免过期。
  - 来源缺少 Key 或接口不支持权重下载时，返回明确原因；UI 上显示“不可直接下载”或“未配置 Key”。
  - **进度下载**：`start_download_task(result_id, target_dir)` 创建后台 daemon 线程，立即返回 `task_id`；`get_download_task` 返回 `status`（`queued` / `downloading` / `extracting` / `done` / `error`）、`downloaded`、`total`、`percent`、`message`、`result`、`error`。`_stream_to_file` 按块回调字节数，有 `Content-Length` 时计算真实百分比；无总大小时 UI 显示不确定进度。Kaggle 下载后进入 `extracting`。任务保存在进程内 `_DOWNLOAD_TASKS`，TTL 3600 秒并自动清理过期项；重启服务会丢失未完成任务状态。前端每约 350ms 轮询状态并只替换对应卡片，不重绘搜索输入框；按钮显示“下载中 X%”/“正在解压…”，进度条同步 `width` 与 `aria-valuenow`。同步 `/download` 仍保留给 Agent Skill CLI。
- **设置数据模型（v0.13.1）**：顶层仅保留默认 DeepSeek 的 `ai_base_url` / `ai_model` / `ai_api_key`，以及 `ai_active_id`、`ai_providers`（额外 OpenAI 兼容接口：id/name/base_url/model/api_key）、`platform_credentials`（type/api_key/username）。`_public_config` 只返回 `ai`、`ai_default`、`ai_providers`、`platform_credentials`、`providers` 等公开视图，任何 `api_key` 都不返回；不再返回顶层 `huggingface` / `roboflow` / `modelscope` / `github` / `kaggle` / `hf_endpoint`。旧 flat 配置在 `platform_credentials` 缺失时会迁移为平台凭据（不迁移 `hf_endpoint`，HF 端点固定）；显式空列表不再回填旧字段。
- **设置 UI**：固定只显示默认 DeepSeek 的 API 地址、模型名和 Key；其他 AI 接口与平台凭据初始为空，通过“＋ 添加 AI 接口”/“＋ 添加平台 API”手动添加，可删除、切换当前 AI。默认 AI 与额外 AI 均可设为当前；Key 输入不回显，已保存的 Key 留空表示保持不变。`update_config` 按 id/type 合并旧 Key；提交的 `ai_providers` / `platform_credentials` 列表是完整列表，省略的项即删除；`clear_keys: true` 清空默认 Key、额外 AI 和平台凭据（接口能力，UI 不默认暴露全量清除按钮）。新增项校验 API 地址必须以 `http://` 或 `https://` 开头，额外 AI 必须有地址、模型名和 Key；Kaggle 必须有用户名和 Key。
- **隐私**：前端只在本次设置窗口的 JS/内存中保留用户正在输入的 Key；生成 HTML 时不把 Key 写入 `value` 属性，重绘时通过 DOM `.value` 恢复。保存后密钥只存在于后端配置，浏览器只拿“是否配置”。
- **限制**：Roboflow 与真实 AI 提供方的在线调用未在真实 Key 下完整验证；AI 流程使用本地 mock OpenAI 接口测试。无 AI 时标题为规则名称，简介由模型说明中的结构化事实拼接生成（可读但不是逐句翻译）。不同平台接口 / 反爬策略可能变化，出错时 UI 显示来源 `error` 状态并保留其他来源结果。

要新增来源：在 `PROVIDER_META` 加元数据，在 `_PROVIDER_FUNCTIONS` 加 provider 函数，使用 `_make_item` 生成统一卡片；需要下载时在 `_resolve_download` / `download_result` 分支解析。不要在结果中直接信任前端传入的 URL。

## 6. 发布前验证建议

本次实现后已做：

- `node --check studio_web/app.js`
- `.\.venv\Scripts\python.exe -m py_compile studio\app.py studio\model_search.py`
- v0.13.1 隔离数据目录验证：复制正式 `studio_data` 到临时目录并在 8766 启动测试服务，没有修改正式项目数据；测试后临时目录与测试服务清理。
- **设置页**：浏览器验证初始窗口固定字段只有默认 DeepSeek 的 `ai-default-base-url` / `ai-default-model` / `ai-default-key`，没有旧的 HF 端点 / Roboflow / ModelScope / GitHub / Kaggle 固定字段；手动添加额外 AI、Hugging Face、Roboflow、Kaggle（用户名 + Key），测试添加后删除临时 AI 条目和临时 ModelScope 平台条目；保存后重新打开验证已保存的地址 / 模型 / 用户名可见、所有 Key 为空且不回显、保存后接口 JSON 不含任何测试 Key；测试切换当前 AI 到额外接口再切回 DeepSeek；在 1440×720 视口验证设置窗口内部滚动、保存按钮在视口内。
- **后端配置**：隔离目录运行 `update_config` / `get_public_config` CRUD：校验非法 URL、缺 Key、缺 Kaggle 用户名、默认 Key / 额外 AI / 平台凭据保存和空白 Key 保留、列表删除、`clear_keys`、旧顶层字段兼容迁移逻辑；架构识别与中文主题回退纯函数测试。
- **搜索 AI 流程**：本地 mock OpenAI 接口返回翻译 / 扩展 JSON 和中文标题简介；隔离 UI 中默认 DeepSeek 指向 mock，搜索“鱼”返回 23 个候选，元信息显示 `英文检索：fish`、`相关词：tilapia、fresh fish、seafood…`；首卡中文名为“新鲜罗非鱼检测”、`architecture = YOLO26n`、架构徽标“基于 YOLO26n”、AI 中文简介和原模型副标题；全部卡片均校验有中文标题和中文简介，22/23 张识别出架构（未标注的来源如实为空）。无 AI 时另行检查了真实公开搜索仍能返回中文标题 / 摘要。
- **下载进度**：浏览器真实点击首卡下载 Platform 权重（5,467,973 字节）：后端状态从 queued 到 downloading，捕获到真实中间进度 4% → 9% → 14% → 19% → … → 86% → 91% → 95% → 100%，按钮显示“下载中 4%”等，进度条 width / aria-valuenow 与百分比一致，字节进度显示“256 KB / 5.2 MB”等；完成后进度条消失、显示保存路径、按钮“已下载”、出现“载入预标”。这是本轮实际下载验证（此前大文件未跑完）。
- **同步兼容**：通过 `model_search_cli.py --base-url http://127.0.0.1:8766 status` 验证新配置状态输出；通过 CLI 同步下载 GitHub 6,258,595 字节 `.pt` 到隔离目标目录成功。
- **页面布局**：搜索“鱼”后检查 meta 与来源 chips / 卡片列表不重叠；修正 flex 子项收缩导致 meta 第二行被 chips 覆盖的问题。页面无 JS 异常。
- **v0.13.3 页面标题 / 简介来源**：隔离目录真实公开搜索“鱼”（无 AI）返回 27 张卡片，`source_title` 有 26 个不同值；Hugging Face 首卡标题为模型卡 H1 `lambari-fish-counting-yolo26s-640-v1`、另一个 HF 卡片标题为 README H1 `Yolo11n Fish Detector | Grayscale`；Ultralytics 罗非鱼卡片标题为数据集页 H1 `Freshness Detection of Nile Tilapia.v11 freshness detection of nile tilapia.yolo26`、`url` 指向 `/joe-mar-closa/datasets/freshness-detection-of-nile-tilapiav11-freshness-detection-of-nile-tilapiayolo26`；`tb-freshness` 卡片标题为 `Tilapia-Bangus Fresh`、来源指向其 `/datasets/tilapia-bangus-fresh`；`boat` 数据集卡片简介为“用于船只检测”，海洋塑料卡片为“用于海洋塑料垃圾检测”，不再把无关来源写成鱼类检测。实际搜索耗时约 8.1 秒（含 Platform 详情和页面抓取）。
- **v0.13.3 AI 别名与简介**：用本地 mock OpenAI 接口（当前测试 AI）在隔离 UI 搜索“鱼”返回 23 张卡片，22 个不同 `source_title`；所有 `h3` 与 `source_title` 一致，所有 `title_zh` 作为绿色“AI 中文名 · …”副标题显示，`original_title` 为小字原名，`p.model-summary` 与 `summary` 一致。Platform 卡片主标题为数据集页 H1，AI 别名为“新鲜罗非鱼检测”，来源链接指向数据集页；UI 中 `article:nth-child(9) > p` 也显示 AI 生成的中文简介而非旧模板。页面无 JS 异常。
- **v0.13.2 无 AI 简介补全**：正式服务当前未配置 AI Key，实测搜索“鱼”时首卡（Hugging Face `berkimren/lambari-fish-counting-yolo26s-640-v1`）的 `summary` 从“目标检测模型：基于 YOLO26s 架构 · 热度 · 许可 · 作者”升级为：“这是一款面向水产养殖场景的鱼类检测与计数模型，基于 YOLO26s 架构。训练信息：基于 COCO 预训练权重，输入尺寸为 640 像素，训练约 100 轮。模型说明中的训练数据包含 776 帧、5,649 个标注框。模型列出 1 个类别。说明中记录的指标为 mAP50 99.3%、mAP50-95 88.5%。可直接载入工具用于批量预标，也可作为后续微调的起点。” 同时验证 Platform 罗非鱼新鲜度模型的回退简介包含“罗非鱼检测与新鲜度识别”“YOLO26n”“4 个类别”“mAP50 99.0% / mAP50-95 75.0%”；单元测试确认已经由 AI 生成的 `summary` 不会被回退逻辑覆盖。正式项目数据未改动。
- **v0.14.0 多模型叠加**：隔离目录的 `store.save_stacked_prediction` 单元测试验证：只替换选中类别的 `source="model"` 旧框，其他类别模型框、手动修改框（无 source/score）和手动框保留；空结果只移除选中类别旧模型框；任务开始后被修改或已确认图片拒绝写入。隔离 UI 实测：在演示项目用第一个模型（车辆/行人）对 20 张图片生成草稿，再加载 80 类 `yolov8n` 作为第二个模型，选择“叠加到已有草稿”，只勾选 COCO 的 person / bicycle / car / motorcycle / bus / truck 六类后执行“叠加预标全部草稿”。界面显示目标 20 张（仅草稿）、类别复选框默认全选并可只勾选指定类、确认弹窗说明保留其他类别 / 手动框、最近任务显示“叠加预标完成 · 20 张草稿（20 张有框，0 张空结果）”；作业结果 `processed=20`、`stack_classes` 六类正确。作业前 20 张草稿共有 44 个框，作业新增 32 个框；逐框比对确认基线 44 个框全部保留，新增框只属于选中的六类，实际新增类别为 truck 18、person 10、bus 4；未勾选的 COCO 类别没有被写入。作业后项目仍为 20 草稿 / 25 已确认 / 3 无目标，已确认和无目标图片数量未变，任务前无备份（非 all 范围）。API 验证空类别、非本模型类别、未知 scope 都返回 HTTP 400；UI 80 类选项过多时网格内部滚动，左栏使用 `minmax(0,1fr)` 后不再覆盖右侧搜索面板。正式项目数据未改动。
- **v0.14.1 全量回归与 bug 修复**：在隔离副本上完成（1）静态检查 `node --check` 和 `py_compile`；（2）新建 QA 项目 API 回归 13/13 通过：创建项目、添加 3 个类别、上传 4 张图片、重复/非法上传、确认标注/手动草稿/无目标、非法类别/空确认/未知动作返回 400、手动草稿批量接受被跳过、YOLO TXT 标注导入、TXT/XML/JSON ZIP 与带草稿 ZIP、文件夹 subfolder/direct 导出、快速自动保存同步、自定义权重检查（YOLOv8n，80 类）、在线增强预览 6 项、离线增强预览 2 项、离线增强作业完成 2 原图 + 2 增强图、训练前检查、模型搜索 27 条结果（26 个不同来源标题）；（3）在隔离演示项目用 CPU 真实训练 YOLOv8n 1 轮 / 320px / augmentation off，约 10 秒成功，生成模型记录和 mAP；（4）Playwright 全页面回归：标注工作台、沉浸标注打开/退出、训练与模型、数据增强、批量预标、AI 设置弹窗、复查队列、导出数据集、已有标注项目→演示项目切换，全部无页面脚本错误和 console error。
- **v0.14.1 发现并修复的两个真实 bug**：① `store.save_stacked_prediction` 原来先判断手动框再判断低置信模型框，导致“手动框 + 低置信新模型框”被标为 `manual`，丢失低置信提醒。现在先判断非空模型分数是否低于 `review_threshold`，有则 `low_conf`；无低置信才判断 `manual`，再 `high`。单独回归验证：既有手动框又有 0.3 置信模型框时 `review_flag=low_conf`，随后空结果叠加移除该低置信模型框后变回 `manual`。② 视图加载期间点击其他导航会被 `showView` 的 `loadingView` 直接忽略。现在 `state.pendingView` 记住最后一次点击，当前视图加载完成后自动调用 `showView(pending)`；切项目时清空 pending，避免旧导航串到新项目。Playwright 回归：在 augment 加载中立即点击 predict，`pendingView=predict`，加载完成后最终 `view=predict`、`pendingView=null` 且叠加选项正常。正式项目数据未改动。
- 验证沉浸标注的等比滚轮缩放（例如 182% 时仍匹配 640×420 比例）、放大画框坐标、确认后保持缩放与滚动。

用 `python -m unittest discover -s tests -v` 运行文件选择器测试，无需桌面。后续改动至少重复上述语法检查；涉及任务队列、数据划分、导出、模型搜索时请增加隔离数据目录上的回归测试。可用 Playwright / Chrome 联调 UI；验证模型下载时不要把测试路径指向正式 `studio_data/`。

## 7. 已知限制与待办

1. **许可证已确定**：项目采用 AGPL-3.0-or-later（见 `LICENSE` 与 `THIRD_PARTY_NOTICES.md`）。Ultralytics YOLO 为 AGPL-3.0 / Enterprise 双许可，闭源商业产品、私有内部工具、SaaS 或嵌入式使用需另行取得 Ultralytics 商业许可；第三方模型 / 数据集许可仍需逐项确认。
2. **Roboflow**：需要真实 Key 才能测试搜索和下载；Cloudflare 会阻止普通页面爬取，所以使用官方 API / SDK 端点。
3. **AI 接口**：默认只固定展示 DeepSeek（默认地址 `https://api.deepseek.com/v1`、模型 `deepseek-chat`），其他接口手动添加，均支持 OpenAI 兼容 `/chat/completions`；真实提供方 / 不同模型对响应格式的兼容性需实际验证。没有 AI 时卡片主标题为来源网页原名（可能是英文），没有“AI 中文名”副标题，简介为中文结构化事实拼接，不等同于逐句翻译。
4. **格式兼容**：预标只接受 Ultralytics 兼容的目标检测 `.pt`。MMYOLO、PaddleDetection、ONNX、NVIDIA TAO 的卡片主要用于基础模型发现；分割 / 姿态 / OBB 等任务也只作为候选，不能直接预标。
5. **来源接口**：公开模型站点可能改版、限流或需要登录；参数错误、反爬或网络异常只影响该来源并显示为来源错误。Platform 的签名权重下载可能较慢。
6. **架构未标注**：部分社区模型和基础模型库没有说明基础 YOLO 版本，卡片会显示“YOLO 版本未标注”；只有元数据明确给出时才识别，不从无关文本猜测。
7. **下载总大小未知**：少数服务器不返回 `Content-Length` 时只能显示已下载字节和不确定进度条，无法给出百分比；下载任务状态在进程内存中，重启服务后旧任务不可查询（已保存的文件仍在）。
8. **仅 detector**：应用不提供分类、分割、姿态、OBB 或视频任务的训练 / 预标；官方权重列表以 `config.AVAILABLE_WEIGHTS` 为准。
9. **Windows-first**：`打开工具.bat` / `start_studio.bat` 是 Windows 启动脚本。其它平台手工运行 `run_studio.py`。Linux 用 Zenity，macOS 用 `osascript`，不可用时另起 Python 子进程，在主线程中调用 Tk。已在 Linux 虚拟桌面验证 Zenity 和 Tk 的文件、文件夹选择及取消。macOS 和 Windows 仅做分支模拟，仍需实机复核。
10. **安全**：模型搜索结果缓存 ID 和下载任务 ID 只在单进程内存内；若将来部署多 worker，需改为共享存储。不要暴露服务到不可信网络；当前没有用户认证。
11. **文档同步**：内置教程、`docs/OPERATION_GUIDE.md` 与 README 可能随迭代产生措辞差异；以界面内置教程为主要用户入口。
12. **网页标题 / 简介解析**：Hugging Face 与 Ultralytics 的标题依赖其模型页 / 数据集页 HTML 结构（`model-card-content h1`、页面 `h1`、`p.leading-relaxed` / meta description）。站点改版时解析可能回退到仓库名、项目名或模型详情事实；搜索会额外请求这些页面，耗时可能增加到约 8–10 秒。
13. **叠加范围边界**：当前“叠加到已有草稿”只处理 `draft` 图片，不会直接给已确认 / 无目标图片补框。叠加只替换选中类别中未被人工编辑的模型框；手动框或手动修改过的框会保留，因此同一类别可能同时出现手动框和新模型框，仍需在复查时检查。模型没有检出某个选中类别时只移除该类别旧的模型框，不会删除其他类别或手动框。

## 8. Git 与发布流程

- **v0.14.1 修复（2026-12-31）**：提交 `63f064a`（Fix stacked draft flags and rapid view navigation）已推送到公开仓库 `main`。本次更新 10 个文件：修复叠加预标草稿同时含手动框与低置信模型框时的复检标记优先级，以及视图加载期间快速点击导航被忽略的问题；同步 README / README.en / CHANGELOG / 操作教程 / Agent Skill 版本。仓库当前 62 个文件 / 约 5.47 MB，保留开源许可证、社区文档、CI 与演示素材；发布副本通过密钥 / 私有项目名 / 测试路径扫描。
- **v0.14.0 更新（2026-12-31）**：提交 `4f664fb`（Add additive multi-model pre-label stacking）已推送到 `main`。本次在原有 GitHub 干净历史上更新 11 个开源文件，仓库仍为 48 个文件 / 约 4.63 MB；未新增私有数据、权重或密钥。发布副本通过密钥 / 测试字符串 / 本机路径 / 内网项目名扫描，仓库保持私有测试状态。
- **v0.13.3 更新（2026-12-31）**：提交 `f3f465d`（Use source-page titles and dataset intros for model cards）已推送到 `main`。本次在原有 GitHub 干净历史上更新 10 个开源文件，仓库仍为 48 个文件 / 约 4.61 MB；未新增私有数据、权重或密钥。发布副本通过密钥 / 测试字符串 / 本机路径 / 内网项目名扫描，仓库保持私有测试状态。
- **v0.13.2 更新（2026-12-31）**：提交 `0b12320`（Generate readable Chinese model intros without AI）已推送到 `main`。本次在原有 GitHub 干净历史上更新 8 个开源文件，仓库仍为 48 个文件 / 约 4.60 MB；未新增私有数据、权重或密钥。发布副本通过密钥 / 测试字符串 / 本机路径 / 内网项目名扫描，仓库保持私有测试状态。
- **v0.13.1 更新（2026-12-31）**：提交 `68d7a8e`（Add manual API credentials, Chinese model cards and download progress）已推送到 `main`。本次在原有 GitHub 干净历史上更新 11 个开源文件，仓库仍为 48 个文件 / 约 4.59 MB；未新增私有数据、权重或密钥。进行了发布副本密钥 / 测试字符串 / 本机路径 / 内网项目名扫描，并保持仓库为私有测试状态。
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
- 仓库已于 2026-12-31 公开发布；后续发布前仍应完成许可证 / 第三方声明核对、隐私复核和一次干净的 `git status`。
- 修改文档或代码后务必确认没有把 `model_search_config.json`、导出的测试结果、浏览器测试截图或生成日志误加入暂存区。
- **开源材料（2026-12-31）**：已加入 `LICENSE`（AGPL-3.0-or-later 全文）、`THIRD_PARTY_NOTICES.md`、`CONTRIBUTING.md`、`SECURITY.md`、`CODE_OF_CONDUCT.md`、`CHANGELOG.md`，以及 `.github/` 下的 Issue / PR 模板和基础语法检查 CI，对应提交 `48550e1` 已推送到 `main`。README 与本文件已同步。公开发布前已完成跟踪文件与干净历史的密钥 / 个人路径 / 内部数据扫描、截图核对和语法检查；发布副本不包含私有数据、权重或密钥。
- **公开发布准备（2026-12-31）**：README 顶部已加入 9 秒演示 GIF、产品定位对比、适合 / 不适合说明与徽章；新增 `README.en.md`、`docs/screenshots/demo.gif`、`docs/assets/social-preview.png`。GitHub Description / Topics 已配置，社交预览已上传，仓库已 Pin 到维护者主页；已创建 5 个贡献者入口 Issue（2 个测试、2 个文档、1 个非 Windows 文件夹选择回退）。`v0.14.0` Release 草稿已准备，等待维护者点击 Publish。
- `docs/专利可行性初步检索.md` 是内部专利调研，不属于用户文档；发布干净副本时建议排除。

## 9. 下一步建议

1. ✅ 已选定 AGPL-3.0-or-later 并加入 `LICENSE` 与 `THIRD_PARTY_NOTICES.md`。如将来要做 AGPL 之外的商业双许可，需要另行处理贡献者授权和 Ultralytics 商业许可。
2. 为 `model_search`、导出和任务队列补一套轻量自动化测试（至少请求 mock 测试与核心纯函数测试）。
3. ✅ 已加入 `.github/workflows/ci.yml` 做 Python 编译 / JavaScript 语法检查；仍需补充第 2 项中的核心单元测试与回归测试。
4. 在获得 API Key 后实际验证 Roboflow 和真实 AI 接口，并记录示例配置。
5. 在获得真实 DeepSeek / 其他 OpenAI 兼容 Key 后验证中文标题、简介和重排效果；为更多领域补充离线中文词典回退。
6. 将用户可见的版本号和 `studio/__init__.py` 保持同步；升级前端静态资源时同时更新 `studio_web/index.html` 的 `?v=` 查询参数。
