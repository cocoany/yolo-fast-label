# 贡献指南

感谢你愿意改进「标循环 / Label Loop」。参与本项目（提交 Issue、PR、文档、翻译或其他贡献）即表示你同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。

## 报告问题

- 使用 GitHub Issues 的模板；提交前先搜索是否已有相同问题。
- 请提供：项目版本（见 README / `studio/__init__.py`）、操作系统、Python 版本、浏览器、CPU 或 CUDA 环境、复现步骤、期望结果、实际结果，以及去除敏感信息后的日志或截图。
- **不要在公开 Issue 中上传或粘贴**：真实图片、真实标注、`studio_data/` 数据库、`model_search_config.json`、API Key / Token、个人路径、内网地址、客户或内部项目名称。请用合成图片、打码截图或不含数据的最小复现。
- 安全漏洞不要公开提交，请按 [SECURITY.md](SECURITY.md) 私下报告。

## 开发环境

环境要求见 [README.md](README.md) 的「快速启动」。

```powershell
# 在仓库根目录
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 启动本地服务
.\.venv\Scripts\python.exe run_studio.py
```

做 UI 或数据变更时，请用隔离的数据目录，不要用正式的 `studio_data/`：

```powershell
$env:STUDIO_DATA_DIR = "D:\temp\studio_ui_test"
.\.venv\Scripts\python.exe run_studio.py --no-browser --port 8766
```

## 提交前检查

在当前没有完整自动化测试套件的情况下，至少运行：

```powershell
node --check studio_web\app.js
.\.venv\Scripts\python.exe -m compileall -q studio
.\.venv\Scripts\python.exe -m py_compile run_studio.py launch_studio.py
```

CI 会在 Python 3.8 和 Node.js 20 上执行同类语法检查（见 `.github/workflows/ci.yml`）。行为性改动请在隔离数据目录手工验证受影响的流程；涉及模型搜索、导出、边标边存、数据划分、任务队列或数据库时，欢迎同时补充针对核心函数的轻量测试。

## 代码与产品约定

- 目标是最小支持 Python 3.8、以 Windows 10/11 为主要验证环境；前端保持原生 HTML / CSS / JavaScript，不引入 Node 构建步骤。
- 坚持本地优先与隐私边界：项目图片、标注、训练数据默认只保存在本机；只有模型搜索、模型下载和用户主动配置的 AI 接口会访问外部网络。不要新增默认上传用户数据的逻辑，不要在日志、API 响应或错误消息中暴露密钥。
- 不要把模型权重、数据集、`studio_data/`、训练输出、导出结果、日志、API Key、Token 或个人路径提交到仓库。`.gitignore` 是第一道防线，提交前仍要看 `git status`。
- 新增运行时依赖前，请确认其许可证与 AGPL-3.0-or-later 的兼容性、维护状态和必要性，并更新 `requirements.txt` 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 修改 SQLite 表结构或数据格式时，考虑已有项目的兼容与迁移，不要让旧数据库静默失效。
- 用户可见的行为或文案变化，请同步更新界面内置教程、[docs/OPERATION_GUIDE.md](docs/OPERATION_GUIDE.md)、[README.md](README.md) 或 [HANDOFF.md](HANDOFF.md) 中受影响的部分。
- 发版或改前端静态资源时，保持 README、`HANDOFF.md`、`studio/__init__.py` 和 `studio_web/index.html` 中的版本号 / `?v=` 查询参数一致。

## Pull Request

- 一个 PR 聚焦一个主题；说明要解决的问题、实现方式、影响范围和验证方式。
- 界面截图请使用合成演示数据；不要在截图中出现真实图片、客户名称、本机用户名或路径。
- 勾选 PR 模板中的检查项，并写出实际运行过的检查与结果。
- 维护者可能会要求补充测试、拆分改动或调整文档；较大的功能建议先开 Issue 对齐需求。

## 贡献的许可

除非维护者与你另有书面约定，你提交的贡献按 **AGPL-3.0-or-later** 提供，并随项目一起分发。请确认你有权作出该贡献（例如不是职务作品、没有母公司/客户/学校对它的限制）；如不确定，请先与相关方确认。

如果维护者将来希望以 AGPL 以外的许可证（例如商业许可）再分发包含你贡献的版本，需要与你另行协商并取得授权。

