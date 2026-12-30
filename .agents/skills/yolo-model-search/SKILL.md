---
name: yolo-model-search
description: "在本地 YOLO 标注工具中搜索、比较并下载公开 YOLO 预训练模型；支持多平台聚合、中译英检索词扩展、中文标题简介、架构识别、带进度的下载和手动添加 API 凭据。"
---

# YOLO 模型搜索

当用户想为某个目标类别、场景寻找相似的公开 YOLO 权重，或需要检查某个来源是否已接入时使用。

## 前置条件

- 本地标注工具需要 v0.14.0 或更高版本，默认地址 `http://127.0.0.1:8765`。
- 服务未运行时，可在项目根目录运行 `打开工具.bat`，或 `.\.venv\Scripts\python.exe run_studio.py --no-browser`。
- 不要把 API Key 写到聊天、日志或仓库里。让用户在“批量预标 → API / AI 设置”中填写；脚本只调用本机接口，不会回显密钥。

## 工作流

1. 明确用户想找的目标（例如“鱼”“安全帽”“反光衣”）以及必须是目标检测权重还是仅作候选。中文词直接传入：配置了当前 AI 接口时，后端先把目标翻译成英文、生成相关英文检索词，搜索后再生成中文名称、简介和相关度重排；未配置 AI 时使用内置词典与规则回退，并从模型说明的用途、训练信息、数据规模和指标中生成结构化中文简介，卡片仍为中文标题和摘要。
2. 先搜索并保留返回的 `id`：

   ```powershell
   .\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py search "鱼类" --limit 8
   ```

3. 检查输出中的来源状态：
   - `ok / warn` 表示有结果；`warn` 通常是未配置 GitHub Token、匿名限额较低。
   - `missing_key` 表示该来源已接入但缺 API 凭据（目前 Roboflow 需要 Key）。
   - `empty` 表示来源可达但本次没有匹配；`error` 表示网络或接口临时失败。
4. 向用户汇报候选时使用卡片化的简洁信息：来源网页原名（`source_title`，例如 Hugging Face 模型卡 H1 或 Ultralytics 数据集页 H1）、AI 中文别名（若有）、中文简介、来源、任务、基于哪个 YOLO 架构（如 YOLO26s / YOLOv8n，未标注时如实说明）、是否可直接载入、许可证、关键指标、来源链接和 `id`。标题按来源网页不同而不同，不要把候选全部改写成统一的查询词标题。让用户决定下载哪一个以及目标文件夹；不要替用户自动接受许可证或自动下载多个模型。
5. 下载到本机后，如果是目标检测 `.pt`，可在 UI 中点击卡片上的“载入预标”，或让用户通过“自定义模型”打开下载文件。UI 下载会显示后端任务的已下载字节、总大小和百分比；CLI 的 `download` 为同步调用，完成前不会输出中间进度。不要自动确认草稿。

   ```powershell
   .\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py download RESULT_ID --dir "D:\models"
   ```

   不传 `--dir` 时使用工具默认目录 `studio_data/downloaded_models`。搜索结果在服务端缓存约 30 分钟，过期后重新搜索。

## 来源与边界

- 直接可检到社区微调权重：Ultralytics Platform、Hugging Face（固定使用镜像与官方端点）、Roboflow Universe（需要手动添加 API Key）、ModelScope、Kaggle Models、GitHub。
- 基础模型库：MMYOLO、PaddleDetection、ONNX Model Zoo、NVIDIA TAO。它们多为 COCO 基础权重，格式通常不是可直接载入的 Ultralytics `.pt`；卡片会标明需转换或暂不可直接下载。
- 预标只适合目标检测且任务兼容的 `.pt`；实例分割、姿态、旋转框只能作为候选，不能直接交给 `custom_models` 的批量预标。
- 多模型叠加预标：先让模型 A 生成草稿，再选模型 B，在处理范围里选择“叠加到已有草稿”并只勾选模型 B 负责的类别。只处理草稿图片，已确认 / 无目标不动；选中类别的旧模型框会被替换，其他类别框和手动框保留。该功能在 UI 的“批量预标”里操作，不改变模型搜索或下载接口。
- 许可证随来源变化。官方 Ultralytics YOLO 权重通常为 AGPL-3.0；商用或闭源分发前按来源页面确认许可证。
- 设置窗口只固定展示默认 DeepSeek 的 API 地址、模型名和 Key。其他 AI 接口（OpenAI 兼容）和 Hugging Face / Roboflow / ModelScope / GitHub / Kaggle 平台凭据，都由用户点“添加”按钮手动添加，不会默认显示或预填。Key 仅保存在本机 `studio_data/model_search_config.json`，不会回显。
- 查询状态和当前手动添加的凭据：`model_search_cli.py status`。需要新增/修改 Key 时引导用户操作 UI 的设置窗口，而不是在对话中索要密钥。

## 常用命令

```powershell
# 查看来源与 Key 状态（不返回密钥）
.\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py status

# 机器可读结果
.\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py --json search "鱼类"

# 下载刚搜索出的候选
.\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py download RESULT_ID --dir "D:\models"
```

用户要求修改搜索来源、AI 配置或下载路径时，优先使用本机 UI 和 `studio/model_search.py` 的现有适配器，不要在回答中伪造模型数量、下载链接或来源。
