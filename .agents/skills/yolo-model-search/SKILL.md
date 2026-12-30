---
name: yolo-model-search
description: "在本地 YOLO 标注工具中搜索、比较并下载公开 YOLO 预训练模型，用于预标注或微调候选；支持多平台聚合、中文关键词扩展、AI 重排和 API Key 设置。"
---

# YOLO 模型搜索

当用户想为某个目标类别、场景寻找相似的公开 YOLO 权重，或需要检查某个来源是否已接入时使用。

## 前置条件

- 本地标注工具需要 v0.13.0 或更高版本，默认地址 `http://127.0.0.1:8765`。
- 服务未运行时，可在项目根目录运行 `打开工具.bat`，或 `.\.venv\Scripts\python.exe run_studio.py --no-browser`。
- 不要把 API Key 写到聊天、日志或仓库里。让用户在“批量预标 → API / AI 设置”中填写；脚本只调用本机接口，不会回显密钥。

## 工作流

1. 明确用户想找的目标（例如“鱼类”“安全帽”“反光衣”）以及必须是目标检测权重还是仅作候选。中文词直接传入，后端会使用内置词典和已配置的 AI Key 扩展成英文检索词。
2. 先搜索并保留返回的 `id`：

   ```powershell
   .\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py search "鱼类" --limit 8
   ```

3. 检查输出中的来源状态：
   - `ok / warn` 表示有结果；`warn` 通常是未配置 GitHub Token、匿名限额较低。
   - `missing_key` 表示该来源已接入但缺 API 凭据（目前 Roboflow 需要 Key）。
   - `empty` 表示来源可达但本次没有匹配；`error` 表示网络或接口临时失败。
4. 向用户汇报候选时使用卡片化的简洁信息：中文标题/原模型名、来源、任务、是否可直接载入、许可证、关键指标、来源链接和 `id`。让用户决定下载哪一个以及目标文件夹；不要替用户自动接受许可证或自动下载多个模型。
5. 下载到本机后，如果是目标检测 `.pt`，可在 UI 中点击卡片上的“载入预标”，或让用户通过“自定义模型”打开下载文件。不要自动确认草稿。

   ```powershell
   .\.venv\Scripts\python.exe .agents\skills\yolo-model-search\scripts\model_search_cli.py download RESULT_ID --dir "D:\models"
   ```

   不传 `--dir` 时使用工具默认目录 `studio_data/downloaded_models`。搜索结果在服务端缓存约 30 分钟，过期后重新搜索。

## 来源与边界

- 直接可检到社区微调权重：Ultralytics Platform、Hugging Face（默认使用 `hf-mirror.com`，可在设置改成官方端点）、Roboflow Universe（API Key）、ModelScope、Kaggle Models、GitHub。
- 基础模型库：MMYOLO、PaddleDetection、ONNX Model Zoo、NVIDIA TAO。它们多为 COCO 基础权重，格式通常不是可直接载入的 Ultralytics `.pt`；卡片会标明需转换或暂不可直接下载。
- 预标只适合目标检测且任务兼容的 `.pt`；实例分割、姿态、旋转框只能作为候选，不能直接交给 `custom_models` 的批量预标。
- 许可证随来源变化。官方 Ultralytics YOLO 权重通常为 AGPL-3.0；商用或闭源分发前按来源页面确认许可证。
- 查询状态和可用 Key：`model_search_cli.py status`。需要新增/修改 Key 时引导用户操作 UI 的设置窗口，而不是在对话中索要密钥。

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
