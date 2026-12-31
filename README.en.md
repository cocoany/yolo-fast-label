# Label Loop · 标循环

[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Platform: Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11-lightgrey.svg)](#quick-start)
[![Syntax CI](https://github.com/cocoany/yolo-fast-label/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cocoany/yolo-fast-label/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/cocoany/yolo-fast-label?style=flat&logo=github)](https://github.com/cocoany/yolo-fast-label/stargazers)

**English** | [简体中文](README.md)

A local-first YOLO annotation and active-learning workbench: **manual labeling → data augmentation → training → batch pre-labeling → review → export → retrain**. The backend is FastAPI; the frontend is build-free HTML / CSS / JavaScript. It is designed for single-machine use on Windows, and your data stays local by default.

<img src="docs/screenshots/demo.gif" width="900" alt="Label Loop 9-second demo: label, train, pre-label, review, export">

Current version: **v0.14.1** · [GitHub](https://github.com/cocoany/yolo-fast-label) · [Maintainer handoff (Chinese)](HANDOFF.md) · [Operation guide (Chinese)](docs/OPERATION_GUIDE.md) · [Changelog](CHANGELOG.md)

License: **AGPL-3.0-or-later** · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

> The application interface and the detailed operation guide are currently in Chinese. This English README is provided for discoverability and for contributors; UI localization help is welcome.

## Why Label Loop

- **One local workbench from labeling to retraining**: no hopping among a labeling tool, training scripts, pre-label scripts and export scripts.
- **The model draws first; humans only judge**: every pre-label result is a draft. Only images confirmed by a human (including "no objects found") enter the training set.
- **High-confidence drafts can be batch-confirmed, but edited boxes cannot sneak in**: editing a box invalidates its old model confidence; a whole image can be batch-confirmed only when every box still has a model score and all scores reach the threshold. Empty drafts are never batch-confirmed.
- **Additive multi-model pre-labeling**: when one model cannot cover every class, a second model can be stacked on existing drafts, replacing only the selected classes' old model boxes while keeping other classes and all manually edited boxes.
- **Data, training and export stay local by default**: images and labels live in the local `studio_data/`; only public-model search, model downloads and any AI endpoint you configure contact the network.

## How it compares

| | Label Loop · 标循环 | Label Studio | CVAT | Roboflow | Supervisely |
|---|---|---|---|---|---|
| Form factor | Local single-machine web workbench with Windows launch scripts | General labeling platform, self-hostable | Self-hosted (Docker) | Mostly cloud | Platform / enterprise on-prem |
| Getting started | Unzip + Python venv; no account or Docker required | Needs deployment; extensions often use Docker / ML backend | Needs Docker and self-hosting setup | Cloud account | Account / enterprise deployment |
| Pre-labeling | Built in; project models or custom `.pt` | Via ML backend | Model-assisted annotation | Supported | Supported |
| In-app YOLO training | Yes: training, model lineage and snapshots | External training / enterprise workflow | External training or integration | Cloud training | In-platform training (depending on plan) |
| Shared augmentation scheme for training and export | Yes: 24 parameters, consistent training / offline export | Depends on backend | Not the primary workflow | Separate preprocessing / augmentation configuration | Depends on workflow |
| Data local by default | Yes | Yes when self-hosted | Yes when self-hosted | Cloud | Depends on deployment |
| Multi-user collaboration / roles | No, single-user | Yes | Yes | Yes | Yes |
| Task types | Object detection only (TXT / XML / JSON export) | Images, text, audio and more | Images, video, 3D and more | Detection, classification, segmentation and more | Multiple vision tasks |

> This table is a positioning summary, not a full feature review. Features, deployment options and licenses of other tools change; check their current documentation (comparison checked 2026-12-31).

**Best for**: individual developers, small teams, Windows desktops, and YOLO object-detection projects whose data must stay on local machines.  
**Not for**: teams needing multi-user roles / permissions / approval, or projects needing segmentation, pose, OBB or video tasks. Only object detection is supported; Linux and macOS require manual startup. See the local file picker notes below.

## Screenshots

![Annotation workspace](docs/screenshots/label.png)

## Features

- **Annotation workspace**: multiple projects, add / rename / delete classes, draw boxes, move and resize them, delete boxes, change a box's class, undo / redo, autosave, confirm labels and confirm "no objects". Images can be uploaded through the browser or imported from a local folder.
- **Import existing annotations**: YOLO TXT, Pascal VOC XML and COCO JSON. Classes are matched by name and missing classes can be created. By default only unlabeled images are filled; overwriting is optional.
- **Save as you label**: choose a local folder and TXT / XML / JSON format; switching images writes a per-image annotation file and keeps `classes.txt` and `autosave_manifest.json` up to date. Annotation files use the original image file stem, e.g. `road_001.jpg` → `road_001.txt`; collisions get a short image-id suffix.
- **Immersive annotation**: full-screen workspace with zoom and pan that preserve image aspect ratio and box hit-testing; a review queue is sorted with empty drafts and low-confidence drafts first.
- **Data augmentation**: 24 parameters, four built-in schemes and custom schemes. One scheme drives both training-time augmentation and offline export; validation and test splits are never augmented. Offline export can write original images plus augmented copies with matching labels.
- **Training and models**: official YOLO26, YOLO11 and YOLOv8 weights plus project-local continuation. Training creates per-round models and metrics, and automatically falls back to CPU without CUDA.
- **Batch pre-labeling**: project models or custom `.pt` weights; classes are mapped by name and missing classes are created as needed. Scopes include unlabeled images, unlabeled + drafts, all images (with a backup before overwriting) and "stack onto existing drafts"; a 20-image trial run is available.
- **Additive multi-model pre-labeling**: combine models covering different classes (for example helmet and reflective vest) on the same draft. The new model replaces only selected classes' model-generated boxes; other classes, manually edited boxes and manually drawn boxes are preserved. Confirmed and "no objects" images are never changed.
- **Public model search**: search for a target such as "fish", "helmet" or "vehicle" and search up to 10 public sources in parallel, with optional AI translation / keyword expansion / ranking. Cards retain the source title, show architecture, source, license and download progress, and compatible `.pt` weights can be loaded directly for pre-labeling.
- **Review queue**: empty and low-confidence drafts come first; reviewers can edit boxes, confirm labels, confirm "no objects" and batch-accept high-confidence drafts. Editing any box removes its model confidence, so an image with a manually edited box is skipped by batch acceptance.
- **Dataset export**: YOLO TXT, Pascal VOC XML or COCO JSON; write directly to a chosen folder (with overwrite confirmation) or into a new timestamped subfolder, or download a ZIP. Only confirmed labels and confirmed negatives are exported by default.
- **Agent Skill**: the bundled [`yolo-model-search`](.agents/skills/yolo-model-search/SKILL.md) lets coding agents search, compare and download public models through the local API.

## Quick start

Requires Python 3.8+ (Windows 10/11 is the primary tested environment). Inference and training default to CPU; a CUDA-enabled PyTorch installation enables the local GPU automatically.

```powershell
# From the repository root
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Start the local server and open the browser
.\.venv\Scripts\python.exe run_studio.py
```

Open <http://127.0.0.1:8765>. On Windows you can also double-click:

- **`打开工具.bat`**: starts the server in the background if it is not running, waits for readiness and opens the browser; if already running, it just opens the browser.
- **`start_studio.bat`**: starts in the foreground so logs stay visible.

**Local file and folder pickers on Linux and macOS.** Run `python run_studio.py` in a graphical desktop session. The dialog opens on the machine running the server. Label Loop tries Zenity on Linux or the system picker via `osascript` on macOS, then the optional Python `tkinter` module if the native tool is missing or fails to start. Cancelling the dialog never opens a second one.

Run `python -m tkinter` in the same environment to test Tk. On Debian or Ubuntu with system Python, the package is `python3-tk`. Without a graphical desktop, use browser uploads for images and download exports as ZIP files.

Useful options:

```powershell
.\.venv\Scripts\python.exe run_studio.py --port 8770
.\.venv\Scripts\python.exe run_studio.py --no-browser
```

## Public model search

Use **Batch pre-label → Find open YOLO models**. Sources include Ultralytics Platform, Hugging Face, Roboflow Universe (needs an API key), ModelScope, Kaggle Models, GitHub, MMYOLO, PaddleDetection, ONNX Model Zoo and NVIDIA TAO.

Search flow: query → optional AI translation / related keywords → parallel source search → source-page metadata → optional Chinese alias / summary and relevance ranking. Search and downloads go through a local background job with progress, and downloaded weights are not redistributed with this repository. Only Ultralytics-compatible detection `.pt` weights can be loaded directly for pre-labeling; some sources return links or models in other formats that need conversion.

API keys are stored only on the local machine in `studio_data/model_search_config.json` (ignored by Git and never returned to the browser). Public sources still work without any key; AI features require an OpenAI-compatible endpoint configured in the app.

## Data and privacy

- Projects, images, labels, models, augmentation outputs and training records are stored locally in `studio_data/` by default; set `STUDIO_DATA_DIR` to use another location.
- `.gitignore` covers `studio_data/`, `training/`, `exports/`, `output/`, `test/`, model weights (`*.pt` / `*.pth` / `*.onnx`), logs, local API keys and local tool configuration.
- The server listens on `127.0.0.1` and has no user authentication. Do not expose it directly to the public internet or an untrusted network; see [SECURITY.md](SECURITY.md).
- Load only trusted `.pt` weights: PyTorch model files are not plain data and loading untrusted weights can execute code. Evaluate unknown models in an isolated environment.
- Third-party models, datasets and platforms have their own licenses and terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Project layout

```text
run_studio.py                 Server entry point
launch_studio.py              Background start, readiness check and reuse detection
打开工具.bat / start_studio.bat Windows launch scripts
requirements.txt              Python dependencies
README.en.md                  English README
LICENSE                       Full AGPL-3.0-or-later license text
CONTRIBUTING.md               Contribution guide
SECURITY.md                   Security policy
CODE_OF_CONDUCT.md            Community code of conduct
THIRD_PARTY_NOTICES.md        Third-party components and licenses
CHANGELOG.md                  Changelog
.github/                      Issue / pull request templates and syntax CI

studio/                       FastAPI backend
  app.py                      Pages and API routes
  store.py                    SQLite projects, images, labels, models and tasks
  jobs.py                     Import / training / pre-label task queue
  model_search.py             Public model search, AI ranking, download
  custom_models.py            Custom .pt inspection and registration
  augment.py / offline_*.py   Augmentation engine, parameters and offline export
  exporter.py                 Dataset export and folder output
  quick_export.py             Save-as-you-label support
  label_importer.py           Existing annotation import
  system_dialogs.py           Native folder / file pickers
  demo.py                     Synthetic demo project

studio_web/                   Frontend
  index.html
  app.js                      Rendering, canvas editor, search and API calls
  styles.css

docs/                         Operation guide, screenshots and demo assets
docs/screenshots/demo.gif     9-second flow demo (synthetic data)
docs/assets/social-preview.png Social preview image (1280×640)
.agents/skills/               Agent Skill for public YOLO model search
```

## Development checks

```powershell
node --check studio_web\app.js
.\.venv\Scripts\python.exe -m compileall -q studio
.\.venv\Scripts\python.exe -m py_compile run_studio.py launch_studio.py
```

GitHub Actions runs the same syntax checks on Python 3.8 and Node.js 20 (`.github/workflows/ci.yml`). There is no complete automated test suite yet; verify behavior changes manually with an isolated data directory:

```powershell
$env:STUDIO_DATA_DIR = "D:\temp\studio_ui_test"
.\.venv\Scripts\python.exe run_studio.py --no-browser --port 8766
```

See [HANDOFF.md](HANDOFF.md) for architecture, release checks and known limitations. Contributions and bug reports are welcome; read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## License

This project is licensed under the **GNU Affero General Public License v3.0 or any later version** (SPDX: `AGPL-3.0-or-later`). See [LICENSE](LICENSE).

- You may use, modify, distribute and commercialize it for free, but modified versions you distribute must be licensed under AGPL and must include their corresponding source code.
- If you modify the project and make it available for remote interaction over a network, you must prominently offer those users the corresponding source code.
- The key dependency Ultralytics YOLO is available under AGPL-3.0 or an Ultralytics Enterprise License. Closed-source commercial products, private internal tools, SaaS or embedded devices using Ultralytics YOLO without AGPL compliance require an Ultralytics commercial license.
- Third-party models, weights and datasets are covered by their own licenses; this repository does not include model weights. Details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

By contributing you agree to license your contribution under AGPL-3.0-or-later; see [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

## Acknowledgements

Thanks to Ultralytics, FastAPI, OpenMMLab, PaddlePaddle, ONNX Model Zoo, Kaggle, Hugging Face, Roboflow, ModelScope and the public model community. Models and datasets remain the property of their respective authors.
