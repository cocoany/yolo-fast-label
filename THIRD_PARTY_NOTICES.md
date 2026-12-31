# 第三方组件与许可声明

本文件说明「标循环 / Label Loop」分发版本中使用的主要第三方组件及其许可证。它是便利性说明，不构成法律意见，也不能替代各组件的许可证原文；如本文件与组件官方许可证不一致，以官方许可证为准。

许可证最后核对日期：2026-12-31。版本号来自当时的开发者环境；实际安装版本以 `requirements.txt` 的约束和 `pip` 解析结果为准，传递依赖请查看对应发行包的元数据。

## 运行时 Python 依赖

本项目自身按 **AGPL-3.0-or-later** 分发（见 [LICENSE](LICENSE)）。下面是 `requirements.txt` 中的直接依赖：

| 组件 | 用途 | 核对时的版本 | 许可证 | 上游 / 许可证文本 |
|---|---|---|---|---|
| FastAPI | Web API 框架 | 0.115.14 | MIT | <https://github.com/fastapi/fastapi/blob/master/LICENSE> |
| Uvicorn | ASGI 服务器 | 0.33.0 | BSD-3-Clause | <https://github.com/encode/uvicorn/blob/master/LICENSE.md> |
| python-multipart | 表单与文件上传解析 | 0.0.20 | Apache-2.0 | <https://github.com/Kludex/python-multipart/blob/master/LICENSE.txt> |
| Pillow | 图片读取、校验与 EXIF 处理 | 10.4.0 | HPND（Historical Permission Notice and Disclaimer） | <https://github.com/python-pillow/Pillow/blob/main/LICENSE> |
| PyYAML | `data.yaml` 读写 | 6.0.3 | MIT | <https://github.com/yaml/pyyaml/blob/main/LICENSE> |
| Ultralytics | YOLO 目标检测训练、推理与模型管理 | 8.4.53 | AGPL-3.0；另有 Ultralytics Enterprise 商业许可 | <https://github.com/ultralytics/ultralytics/blob/main/LICENSE> · <https://www.ultralytics.com/license> |
| requests | 公开模型平台与 AI 接口的 HTTP 请求 | 2.32.4 | Apache-2.0 | <https://github.com/psf/requests/blob/main/LICENSE> |
| lxml | 公开网页解析 | 6.1.1 | BSD-3-Clause | <https://github.com/lxml/lxml/blob/master/LICENSE.txt> |

主要传递依赖（由上述依赖及 Python 包管理器引入，同样适用各自许可证）：

| 组件 | 核对时的版本 | 许可证 |
|---|---|---|
| Starlette | 0.44.0 | BSD-3-Clause |
| Pydantic | 2.10.6 | MIT |
| PyTorch | 2.4.1 | BSD-3-Clause（BSD 风格） |
| NumPy | 1.24.4 | BSD-3-Clause |
| opencv-python | 4.13.0.92 | Apache-2.0 |
| SciPy | 1.10.1 | BSD-3-Clause |

这只是主要依赖的摘要，不是完整的传递依赖清单。安装全部依赖后，请以 `pip show <包名>`、`pip freeze` 及每个包自带的 `LICENSE` / `METADATA` 为准。

文件选择窗口可选用 Python 标准库的 [tkinter](https://docs.python.org/zh-cn/3/library/tkinter.html)（PSF License）及本机的 [Tcl/Tk](https://www.tcl-lang.org/software/tcltk/license.html)（BSD 风格许可）。本项目不随附 Tcl/Tk，也不要求通过 pip 安装它。

### 关于 Ultralytics YOLO

Ultralytics 的代码、默认模型及其训练流程按 AGPL-3.0 发布，并另行提供付费的商业许可（Enterprise License）。Ultralytics 官方说明：闭源商业产品、私有内部工具、SaaS 或嵌入式设备等使用场景，如不按 AGPL 开源整个项目，需要取得其商业许可；使用其预训练权重或训练流程得到的模型也默认受相应许可约束。请直接查看 Ultralytics 的官方说明：<https://www.ultralytics.com/zh/blog/is-yolo-free-for-commercial-use>。

本仓库 **不附带** Ultralytics 的代码副本、预训练权重、用户训练出的权重或数据集；`requirements.txt` 只声明用户自行通过 pip 安装的依赖。若你分发包含这些组件的安装包、可执行文件或容器镜像，请自行确认 AGPL-3.0 / Enterprise License 的合规要求，并提供相应的对应源代码。

## 前端与内嵌组件

- 当前的 `studio_web/`（`index.html`、`app.js`、`styles.css`、`favicon.svg`）是本项目自行编写的原生 HTML / CSS / JavaScript，不包含 npm 构建步骤，也不从 CDN 加载第三方脚本、样式、字体或图标库。
- 旧版参考文件 `yolo_label.html` 不属于当前 FastAPI Studio 的运行依赖，按 [HANDOFF.md](HANDOFF.md) 的发布规则应排除在干净的开源发布副本之外。该文件如果被再分发，内嵌了以下组件，请保留其许可声明：
  - **JSZip v3.10.1** — MIT 或 GPLv3 双许可（文件头部声明）；其中使用了 **pako**（MIT）。项目：<https://github.com/Stuk/jszip>。
  - **FileSaver.js** — MIT；项目：<https://github.com/eligrey/FileSaver.js>。

## 外部模型、数据集与在线服务

本项目的「公开模型搜索」只是提供检索、信息展示和下载入口，**不重新分发**第三方模型或数据集。搜索来源包括 Ultralytics Platform、Hugging Face、Roboflow Universe、ModelScope、Kaggle Models、GitHub、MMYOLO、PaddleDetection、ONNX Model Zoo、NVIDIA TAO 等；这些名称和链接仅用于标识来源。

- 每个模型、数据集和权重文件都有自己的许可证、使用条款和适用法律；请以对应来源页面为准。下载或使用即表示你自行遵守该来源的条款。
- 本仓库不包含 `*.pt`、`*.pth`、`*.onnx`、`studio_data/`、用户图片、标注、训练记录或 API Key。
- 「AI 接口」功能由用户自行配置 OpenAI 兼容的接口地址和密钥；本仓库不附带该服务的模型或 SDK。启用后，查询词、候选模型元数据等会发送到用户配置的接口，具体以该服务条款为准。
- 使用本项目生成的标注、训练数据、模型权重和导出数据集，其权利与许可证由用户、数据来源方和相关模型/平台决定；本项目许可证不自动改变这些输出的权利状态。

## 商标与隶属关系

Ultralytics、YOLO、YOLOv8、YOLO11、YOLO26、Hugging Face、Roboflow、ModelScope、Kaggle、GitHub、NVIDIA、ONNX 等名称、标识或商标归各自权利人所有。本项目仅为说明兼容性和信息来源而使用这些名称，与各权利人均无隶属、合作或背书关系，除非另有书面说明。

## 再分发提示

如果你再分发本项目的修改版或二进制包：

1. 保留 [LICENSE](LICENSE) 中的 AGPL-3.0 全文和版权/许可声明；
2. 随分发物保留本文件及第三方许可证文本，并更新你新增或替换的组件；
3. 按 AGPL-3.0（特别是第 6 条和第 13 条）向接收者 / 远程用户提供修改版及相组合作品的对应源代码；
4. 遵守 Ultralytics 及任何第三方模型、数据和服务的许可。需要闭源使用 Ultralytics 时，自行联系 Ultralytics 取得商业许可。

