/* global window, document, localStorage, fetch, FormData, ResizeObserver, AbortController */

const $ = (id) => document.getElementById(id);
const API = "/api";
const PAGE_SIZE = 24;

const state = {
  meta: null,
  projects: [],
  projectId: null,
  project: null,
  classes: [],
  stats: {},
  models: [],
  externalModels: [],
  jobs: { active: null, recent: [], queued_count: 0 },
  view: "label",
  filter: "all",
  page: 1,
  imagesData: null,
  current: null,
  currentIndex: -1,
  editor: null,
  immersiveOpen: false,
  immersiveEditor: null,
  immersiveZoom: 1,
  immersiveImageId: null,
  immersiveBaseW: 0,
  immersiveBaseH: 0,
  immersivePan: null,
  activeClassKey: null,
  classDeleteMode: false,
  classDeleteSelected: new Set(),
  dirty: false,
  saving: null,
  saveTimer: null,
  saveSeq: 0,
  jobSeen: {},
  pollTimer: null,
  polling: false,
  viewToken: 0,
  preview: { key: null, items: null, error: null, loading: false },
  previewSeq: 0,
  preflight: null,
  trainForm: { epochs: 12, imgsz: 640, batch: 8, base_model: "yolo26n.pt", model_name: "" },
  predictModelId: null,
  loadingView: false,
  pendingView: null,
  preset: localStorage.getItem("studio.preset") || "standard",
  augmentParams: {},
  augmentSaveTimer: null,
  augmentPreviewTimer: null,
  augmentSaving: false,
  augmentSaved: true,
  exportFormat: "txt",
  exportIncludeDrafts: false,
  exportDirect: localStorage.getItem("studio.exportDirect") !== "false",
  exportPath: localStorage.getItem("studio.exportPath") || "",
  exportResult: null,
  exporting: false,
  modelSearch: {
    query: "",
    results: [],
    loading: false,
    error: "",
    searched: false,
    meta: null,
    providers: [],
    downloadPath: localStorage.getItem("studio.modelDownloadPath") || "",
    defaultDownloadPath: "",
    settings: null,
    settingsLoaded: false,
    downloads: {},
    seq: 0,
  },
  offlineAugment: { path: "", copies: 1, copies_mode: "fixed", preset: "standard", params: {}, seed: 20261230, label: "", customized: false },
  augmentSchemes: [],
  offlinePreview: { key: null, items: null, error: null, loading: false },
  offlinePreviewSeq: 0,
  offlineSaveTimer: null,
  offlinePreviewTimer: null,
  offlineSaveSeq: 0,
  offlineJSONDirty: false,
  offlineProbDrag: null,
  offlineResult: null,
  quickExport: { path: "", format: "txt", enabled: false, last: null, lastError: null },
  pickingFolder: false,
};

const FILTERS = [
  { id: "all", label: "全部" },
  { id: "unlabeled", label: "未标注" },
  { id: "draft", label: "草稿" },
  { id: "confirmed", label: "已确认" },
  { id: "negative", label: "无目标" },
];

const NAV_ITEMS = [
  { id: "label", label: "标注工作台", icon: "box" },
  { id: "train", label: "训练与模型", icon: "chart" },
  { id: "augment", label: "数据增强", icon: "spark" },
  { id: "predict", label: "批量预标", icon: "target" },
  { id: "review", label: "复查队列", icon: "eye" },
  { id: "export", label: "导出数据集", icon: "download" },
];

const VIEW_HEAD = {
  label: { eyebrow: "STEP 01 · LABEL", title: "标注工作台" },
  train: { eyebrow: "STEP 02 · TRAIN", title: "训练与模型" },
  augment: { eyebrow: "AUGMENTATION", title: "数据增强方案" },
  predict: { eyebrow: "STEP 03 · PRE-LABEL", title: "批量预标" },
  review: { eyebrow: "STEP 04 · REVIEW", title: "复查队列" },
  export: { eyebrow: "STEP 05 · EXPORT", title: "导出数据集" },
};

const PARAM_LABELS = {
  fliplr: "水平翻转",
  flipud: "垂直翻转",
  degrees: "旋转角度",
  translate: "随机平移",
  scale: "随机缩放",
  hsv_h: "色相变化",
  hsv_s: "饱和度变化",
  hsv_v: "亮度变化",
  mosaic: "Mosaic 拼图",
  mixup: "MixUp 混图",
  erasing: "随机擦除",
};

const OFFLINE_PROB_ITEMS = [
  { key: "fliplr", label: "水平翻转", color: "#2f8f6f" },
  { key: "flipud", label: "垂直翻转", color: "#3e8ac7" },
  { key: "rotate90", label: "旋转", color: "#d59a3a" },
  { key: "scale", label: "缩放", color: "#6f9c3a" },
  { key: "adjust", label: "调节", color: "#8a6bd0" },
  { key: "crop", label: "裁剪", color: "#b2689f" },
  { key: "mosaic", label: "Mosaic", color: "#4a98a7" },
  { key: "erasing", label: "随机擦除", color: "#d65c4a" },
];
const OFFLINE_PROB_KEYS = new Set(OFFLINE_PROB_ITEMS.map((item) => item.key));

const COPY = {
  all: "全部图片",
  unlabeled: "未标注",
  draft: "模型草稿",
  draft_high: "高置信草稿",
  draft_low: "低置信草稿",
  draft_empty: "空结果草稿",
  draft_manual: "手动草稿",
  confirmed: "已确认",
  negative: "已确认无目标",
};

const JOB_KIND = { train: "训练", predict: "预标", import: "导入", augment: "增强" };
const JOB_STATUS = { queued: "排队中", running: "执行中", succeeded: "已完成", failed: "失败", cancelled: "已取消" };

// ---------------------------------------------------------------------------
// Basic helpers
// ---------------------------------------------------------------------------

function esc(value) {
  return String(value == null ? "" : value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function fmtMetric(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(3) : "—";
}

function fmtPercent(value) {
  return typeof value === "number" && Number.isFinite(value) ? Math.round(value * 100) + "%" : "—";
}

function fmtTime(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function fmtClock(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

function cleanBox(box) {
  const result = {
    class_id: box.class_id,
    x: Number(box.x),
    y: Number(box.y),
    w: Number(box.w),
    h: Number(box.h),
  };
  if (typeof box.score === "number" && Number.isFinite(box.score)) result.score = box.score;
  return result;
}

function classByKey(key) {
  return state.classes.find((item) => item.key === key) || null;
}

function className(key) {
  return classByKey(key)?.name || "未知类别";
}

function classColor(key) {
  return classByKey(key)?.color || "#9ca39c";
}

function statusText(item) {
  if (!item) return "";
  if (item.status === "unlabeled") return "未标注";
  if (item.status === "draft") {
    if (item.review_flag === "empty") return "草稿 · 空结果";
    if (item.review_flag === "manual") return `手动草稿 · ${item.box_count || 0} 框`;
    return `模型草稿 · ${item.box_count || 0} 框`;
  }
  if (item.status === "negative") return "已确认无目标";
  if (item.status === "confirmed") {
    if (item.source === "model_accepted") return `批量接受 · ${item.box_count} 框`;
    if (item.source === "model_reviewed") return `复查确认 · ${item.box_count} 框`;
    if (item.source === "imported") return `导入标注 · ${item.box_count} 框`;
    return `已确认 · ${item.box_count} 框`;
  }
  return item.status;
}

function statusTag(item) {
  if (!item) return "";
  if (item.status === "confirmed") {
    const prefix = item.source === "model_accepted" ? "机器接受" : "已确认";
    return `<span class="tag green"><i class="mini-dot"></i>${prefix}</span>`;
  }
  if (item.status === "negative") return `<span class="tag green"><i class="mini-dot"></i>无目标</span>`;
  if (item.status === "draft") {
    if (item.review_flag === "empty") return `<span class="tag red">空结果草稿</span>`;
    if (item.review_flag === "low_conf") return `<span class="tag amber">低置信草稿</span>`;
    if (item.review_flag === "manual") return `<span class="tag blue">手动草稿</span>`;
    return `<span class="tag amber">高置信草稿</span>`;
  }
  return `<span class="tag gray">未标注</span>`;
}

function statusDescription(item) {
  if (!item) return "";
  if (item.status === "unlabeled") return "还没有任何标注。拖拽画框后点击“确认标注”；若确实没有目标，使用“确认无目标”。";
  if (item.status === "draft") {
    if (item.review_flag === "empty") return "模型没有找到目标，但空结果不等于没有目标。请检查图片后再确认无目标或补框。";
    if (item.review_flag === "manual") return "这是手动草稿，尚未进入训练集。确认后才会参与训练。";
    if (item.review_flag === "low_conf") return "这是模型草稿，且包含低于复查阈值的框。请逐框检查、修改或删除后确认。";
    return "这是模型给出的高置信草稿，仍未被人工确认。检查后确认、改框或删除。";
  }
  if (item.status === "negative") return "已确认此图没有目标，会作为负样本参与训练。若要重新标注，直接在图上画框即可。";
  if (item.source === "model_accepted") return "由模型草稿在批量接受操作中确认，已进入训练集；来源仍保留为机器接受。";
  if (item.source === "model_reviewed") return "模型草稿经人工复查后确认，已进入训练集。";
  if (item.source === "imported") return "通过“导入标注”写入的外部标注，已视为已确认并进入训练集。修改会自动保存。";
  if (item.source === "demo") return "演示种子标注。确认状态可编辑，修改会自动保存。";
  return "已人工确认，可参与训练。修改会自动保存，不会退回草稿。";
}

function icon(name) {
  const paths = {
    box: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 8h4v4H7zM14 6v4M10 15h7"/>',
    chart: '<path d="M4 19V5M4 19h16M8 15l3-4 3 2 4-6"/><circle cx="8" cy="15" r="1.2"/><circle cx="11" cy="11" r="1.2"/><circle cx="18" cy="7" r="1.2"/>',
    spark: '<path d="M12 3l1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7zM19 15l.7 2.3L22 18l-2.3.7L19 21l-.7-2.3L16 18l2.3-.7z"/>',
    target: '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2.4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
    eye: '<path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6z"/><circle cx="12" cy="12" r="2.6"/>',
    download: '<path d="M12 3v12M7.5 10.5L12 15l4.5-4.5M4 20h16"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    folderOpen: '<path d="M3 8V6a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v1"/><path d="M3.5 10h18l-2.3 8.2a2 2 0 0 1-1.9 1.3H5.6a2 2 0 0 1-1.9-1.4z"/>',
  };
  return `<svg viewBox="0 0 24 24" aria-hidden="true">${paths[name] || ""}</svg>`;
}

function debounceTimer(fn, delay) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

let toastTimer = null;
function showToast(message, tone = "") {
  const el = $("toast");
  el.textContent = String(message || "");
  el.className = `toast show ${tone || ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.className = "toast";
  }, 3600);
}

async function rawApi(path, options = {}) {
  const opts = { ...options, headers: { ...(options.headers || {}) } };
  if (opts.body && !(opts.body instanceof FormData) && typeof opts.body !== "string") {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.body);
  }
  let response;
  try {
    response = await fetch(API + path, opts);
  } catch (error) {
    throw new Error("无法连接本地服务，请确认 Python 后端仍在运行");
  }
  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }
  if (!response.ok) {
    let detail = data && (data.detail || data.message);
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join("；");
    throw new Error(detail || `请求失败（${response.status}）`);
  }
  return data;
}

function pj(path, options = {}) {
  return rawApi(`/projects/${state.projectId}${path}`, options);
}

function imageFileUrl(id) {
  return `${API}/projects/${state.projectId}/images/${id}/file`;
}

// ---------------------------------------------------------------------------
// Modal / confirmation
// ---------------------------------------------------------------------------

function openModal({ title, description = "", fields = [], submitLabel = "确定", cancelLabel = "取消", tone = "primary", className = "" }) {
  return new Promise((resolve) => {
    const root = $("modalRoot");
    const fieldsHtml = fields
      .map((field) => {
        const value = esc(field.value == null ? "" : field.value);
        if (field.type === "textarea") {
          return `<div class="field"><label for="modal_${esc(field.name)}">${esc(field.label)}</label><textarea class="input" id="modal_${esc(field.name)}" name="${esc(field.name)}" rows="3" placeholder="${esc(field.placeholder || "")}">${value}</textarea>${field.hint ? `<small>${esc(field.hint)}</small>` : ""}</div>`;
        }
        return `<div class="field"><label for="modal_${esc(field.name)}">${esc(field.label)}</label><input class="input" id="modal_${esc(field.name)}" name="${esc(field.name)}" type="${esc(field.type || "text")}" value="${value}" placeholder="${esc(field.placeholder || "")}" autocomplete="off">${field.hint ? `<small>${esc(field.hint)}</small>` : ""}</div>`;
      })
      .join("");
    root.innerHTML = `
      <div class="modal-backdrop" data-modal-backdrop>
        <form class="modal-card ${esc(className)}" id="modalForm" novalidate>
          <button type="button" class="modal-close" data-modal-cancel aria-label="关闭">×</button>
          <h3>${esc(title)}</h3>
          ${description ? `<p class="modal-desc">${esc(description).replace(/\n/g, "<br>")}</p>` : ""}
          ${fieldsHtml ? `<div class="modal-fields">${fieldsHtml}</div>` : ""}
          <div class="modal-actions">
            <button type="button" class="btn btn-ghost" data-modal-cancel>${esc(cancelLabel)}</button>
            <button type="submit" class="btn ${tone === "danger" ? "btn-danger" : "btn-primary"}">${esc(submitLabel)}</button>
          </div>
        </form>
      </div>`;
    const close = (value) => {
      root.innerHTML = "";
      document.removeEventListener("keydown", onKey);
      resolve(value);
    };
    const onKey = (event) => {
      if (event.key === "Escape") close(null);
    };
    document.addEventListener("keydown", onKey);
    root.querySelectorAll("[data-modal-cancel]").forEach((button) => button.addEventListener("click", () => close(null)));
    root.querySelector("[data-modal-backdrop]").addEventListener("mousedown", (event) => {
      if (event.target === event.currentTarget) close(null);
    });
    const form = $("modalForm");
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const values = {};
      fields.forEach((field) => {
        values[field.name] = form.elements[field.name].value.trim();
      });
      close(values);
    });
    const first = form.querySelector("input, textarea");
    if (first) setTimeout(() => first.focus(), 30);
  });
}

async function confirmDialog({ title, text, okLabel = "确定", tone = "primary" }) {
  const result = await openModal({ title, description: text, submitLabel: okLabel, tone });
  return result !== null;
}

function showNoticeModal(title, description) {
  return new Promise((resolve) => {
    const root = $("modalRoot");
    root.innerHTML = `<div class="modal-backdrop" data-notice-backdrop>
      <div class="modal-card" role="dialog" aria-modal="true">
        <h3>${esc(title)}</h3>
        <p class="modal-desc">${esc(description).replace(/\n/g, "<br>")}</p>
        <div class="modal-actions"><button type="button" class="btn btn-primary" data-notice-ok>知道了</button></div>
      </div>
    </div>`;
    const close = () => {
      root.innerHTML = "";
      document.removeEventListener("keydown", onKey);
      resolve();
    };
    const onKey = (event) => {
      if (event.key === "Escape" || event.key === "Enter") close();
    };
    document.addEventListener("keydown", onKey);
    root.querySelector("[data-notice-ok]").addEventListener("click", close);
    root.querySelector("[data-notice-backdrop]").addEventListener("mousedown", (event) => {
      if (event.target === event.currentTarget) close();
    });
  });
}

// ---------------------------------------------------------------------------
// Shell, boot, polling
// ---------------------------------------------------------------------------

function setOnboardingVisible(visible) {
  $("onboarding").classList.toggle("hidden", !visible);
  $("app").classList.toggle("hidden", visible);
  if (visible) stopPolling();
}

function showOnboarding() {
  state.projectId = null;
  state.project = null;
  setOnboardingVisible(true);
  if (state.meta) {
    const device = state.meta.device;
    $("metaDevice").textContent = device.cuda ? `GPU 已就绪 · ${device.gpu}` : "CPU 模式 · 训练会慢一些";
  }
}

function renderSidebar() {
  const select = $("projectSelect");
  select.innerHTML = state.projects
    .map((project) => `<option value="${esc(project.id)}" ${project.id === state.projectId ? "selected" : ""}>${esc(project.name)}</option>`)
    .join("");
  $("sideNav").innerHTML = NAV_ITEMS.map(
    (item) => `<button class="nav-btn" data-nav="${item.id}" title="${esc(item.label)}">
      <span class="nav-glyph">${icon(item.icon)}</span><span class="nav-text">${esc(item.label)}</span>
      <span class="nav-badge hidden" id="navBadge_${item.id}"></span>
    </button>`
  ).join("");
  const device = state.meta?.device;
  $("sideDevice").textContent = device?.cuda ? `GPU · ${device.gpu}` : "CPU 模式";
}

function navBadgeCount(id) {
  if (id === "label") return state.stats.total || 0;
  if (id === "train") return state.models.length || 0;
  if (id === "predict") return state.stats.unlabeled || 0;
  if (id === "review") return state.stats.draft || 0;
  return 0;
}

function updateNavUI() {
  document.querySelectorAll("[data-nav]").forEach((button) => {
    button.classList.toggle("active", button.dataset.nav === state.view);
  });
  NAV_ITEMS.forEach((item) => {
    const badge = $(`navBadge_${item.id}`);
    if (!badge) return;
    const count = navBadgeCount(item.id);
    badge.textContent = count > 999 ? "999+" : String(count);
    badge.classList.toggle("hidden", !count);
  });
  const stats = state.stats;
  const steps = [
    { text: "确认至少 5 张种子图片", done: (stats.confirmed || 0) + (stats.negative || 0) >= 5 },
    { text: "训练第一轮模型", done: state.models.length > 0 },
    { text: "用模型预标剩余图片", done: state.models.length > 0 && ((stats.draft || 0) > 0 || stats.unlabeled === 0) },
    { text: "复查并导出结果", done: (stats.total || 0) > 0 && stats.unlabeled === 0 && stats.draft === 0 },
  ];
  const currentStep =
    state.view === "label" ? (steps[0].done ? 1 : 0) : state.view === "train" ? 1 : state.view === "augment" ? 1 : state.view === "predict" ? 2 : state.view === "review" ? 3 : 3;
  $("flowList").innerHTML = steps
    .map((step, index) => `<div class="flow-step ${step.done ? "done" : ""} ${index === currentStep ? "current" : ""}"><span class="flow-dot"></span><span>${esc(step.text)}</span></div>`)
    .join("");
}

function renderTopbar() {
  const head = VIEW_HEAD[state.view] || VIEW_HEAD.label;
  $("viewEyebrow").textContent = head.eyebrow;
  $("viewTitle").textContent = head.title;
  updateHeaderStats();
}

function updateHeaderStats() {
  const stats = state.stats || {};
  const metrics = [
    { label: "图片", value: stats.total || 0 },
    { label: "已确认", value: stats.confirmed || 0, cls: "accent" },
    { label: "草稿", value: stats.draft || 0 },
    { label: "未标注", value: stats.unlabeled || 0 },
  ];
  $("topbarMetrics").innerHTML = metrics
    .map((m) => `<div class="metric-chip ${m.cls || ""}"><b>${m.value}</b><span>${m.label}</span></div>`)
    .join("");
  updateNavUI();
  updateImmersiveProgressUI();
}

function jobBarHtml(job) {
  const percent = Math.round(clamp(Number(job.progress || 0), 0, 1) * 100);
  return `<span class="job-pulse"></span>
    <div class="job-main">
      <div class="job-line"><strong>${JOB_KIND[job.kind] || job.kind} · ${JOB_STATUS[job.status] || job.status}</strong>
      <span class="job-message">${esc(job.message || "")}</span><span class="job-percent">${percent}%</span></div>
      <div class="job-progress"><i style="width:${Math.max(3, percent)}%"></i></div>
    </div>
    <button class="job-cancel" data-cancel-job="${esc(job.id)}">取消</button>`;
}

function renderJobBar() {
  const bar = $("jobBar");
  const job = state.jobs?.active;
  if (!job) {
    bar.classList.add("hidden");
    bar.innerHTML = "";
    return;
  }
  bar.classList.remove("hidden");
  bar.innerHTML = jobBarHtml(job);
}

function stopPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = null;
}

function startPolling() {
  stopPolling();
  state.pollTimer = setInterval(pollOnce, 1500);
}

function nudgePoll(delay = 350) {
  setTimeout(() => pollOnce(), delay);
}

async function pollOnce() {
  if (state.polling || !state.projectId || !state.project) return;
  const projectId = state.projectId;
  state.polling = true;
  try {
    const [overview, jobsRes] = await Promise.all([
      rawApi(`/projects/${projectId}`),
      rawApi(`/projects/${projectId}/jobs?limit=10`),
    ]);
    if (projectId !== state.projectId) return;
    const previousActive = state.jobs?.active;
    state.stats = overview.stats;
    state.classes = overview.classes;
    state.project = overview.project;
    state.jobs = jobsRes;
    updateHeaderStats();
    renderJobBar();
    handleJobTransitions(jobsRes);
  } catch (error) {
    // Keep the current UI usable if a poll races with a backend restart.
  } finally {
    state.polling = false;
  }
}

function handleJobTransitions(jobsRes) {
  const all = [jobsRes.active, ...(jobsRes.recent || [])].filter(Boolean);
  const unique = [];
  const seen = new Set();
  for (const job of all) {
    if (!seen.has(job.id)) {
      seen.add(job.id);
      unique.push(job);
    }
  }
  for (const job of unique) {
    const previous = state.jobSeen[job.id];
    state.jobSeen[job.id] = job.status;
    if (previous && ["queued", "running"].includes(previous) && ["succeeded", "failed", "cancelled"].includes(job.status)) {
      onJobFinished(job);
    }
  }
}

async function onJobFinished(job) {
  if (!job || job.project_id !== state.projectId) return;
  if (job.status === "succeeded") showToast(job.message || "任务完成", "success");
  else if (job.status === "failed") showToast(job.message || "任务失败", "error");
  else showToast(job.message || "任务已取消");
  await refreshProjectState();
  if (job.kind === "train" && job.status === "succeeded" && job.result?.model_id) {
    state.predictModelId = job.result.model_id;
  }
  if (job.kind === "augment" && job.status === "succeeded" && job.result) {
    state.offlineResult = job.result;
  }
  await rerenderAfterBackgroundChange(job);
}

async function refreshProjectState() {
  if (!state.projectId) return;
  const projectId = state.projectId;
  const [overview, modelsRes, jobsRes] = await Promise.all([
    rawApi(`/projects/${projectId}`),
    rawApi(`/projects/${projectId}/models`),
    rawApi(`/projects/${projectId}/jobs?limit=10`),
  ]);
  if (projectId !== state.projectId) return;
  state.project = overview.project;
  state.stats = overview.stats;
  state.classes = overview.classes;
  state.models = modelsRes.models;
  state.externalModels = modelsRes.external_models || [];
  state.jobs = jobsRes;
  state.augmentSchemes = overview.augment_schemes || [];
  if (state.view !== "augment" || state.offlineSaved) applyOfflineAugmentConfig(overview.offline_augment);
  applyQuickExportConfig(overview.quick_export);
  updateHeaderStats();
  renderJobBar();
}

async function rerenderAfterBackgroundChange(job) {
  if (state.view === "label" || state.view === "review") {
    if (job.kind === "train" && state.dirty) return; // do not interrupt an in-progress edit
    try {
      if (state.dirty) await flushDraft();
    } catch (error) {
      return;
    }
    const keepId = state.current?.id || null;
    const fallback = state.currentIndex;
    await loadLabelListAndSelect({ keepId, fallbackIndex: fallback });
  } else if (state.view === "train") {
    await openTrainView({ preserveForm: true });
  } else if (state.view === "augment") {
    renderAugmentView();
    await loadOfflineAugmentPreview();
  } else if (state.view === "predict") {
    await openPredictView();
  } else if (state.view === "export") {
    renderExportView();
  }
}

async function enterProject(projectId) {
  state.pendingView = null;
  if (state.immersiveOpen) closeImmersive({ restoreLabel: false });
  if (state.projectId && state.projectId !== projectId) {
    if (state.view === "augment" && !state.augmentSaved) {
      await flushAugmentConfig();
    }
    if (state.view === "augment" && !state.offlineSaved) {
      await persistOfflineAugmentConfig();
    }
    try {
      await leaveCurrentImage();
    } catch (error) {
      showToast(error.message, "error");
      return;
    }
  }
  if (state.editor) state.editor.dispose();
  state.editor = null;
  state.current = null;
  state.imagesData = null;
  state.classDeleteMode = false;
  state.classDeleteSelected = new Set();
  state.dirty = false;
  state.saving = null;
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  clearTimeout(state.augmentPreviewTimer);
  state.augmentPreviewTimer = null;
  clearTimeout(state.augmentSaveTimer);
  state.augmentSaveTimer = null;
  clearTimeout(state.offlinePreviewTimer);
  state.offlinePreviewTimer = null;
  clearTimeout(state.offlineSaveTimer);
  state.offlineSaveTimer = null;
  state.projectId = projectId;
  localStorage.setItem("studio.project", projectId);
  const loaded = await loadProjectData(projectId);
  if (!loaded) {
    showOnboarding();
    return;
  }
  setOnboardingVisible(false);
  const defaultBase = defaultWeightId();
  state.trainForm = state.project?.is_demo
    ? { epochs: 24, imgsz: 416, batch: 8, base_model: defaultBase, model_name: "" }
    : { epochs: 12, imgsz: 640, batch: 8, base_model: defaultBase, model_name: "" };
  state.exportResult = null;
  state.exporting = false;
  state.offlineResult = null;
  state.offlinePreview = { key: null, items: null, error: null, loading: false };
  state.offlinePreviewSeq += 1;
  state.offlineSaving = false;
  state.offlineSaved = true;
  state.offlineJSONDirty = false;
  state.exportIncludeDrafts = false;
  state.exportFormat = "txt";
  state.modelSearch.query = "";
  state.modelSearch.results = [];
  state.modelSearch.loading = false;
  state.modelSearch.error = "";
  state.modelSearch.searched = false;
  state.modelSearch.meta = null;
  state.modelSearch.providers = [];
  state.modelSearch.downloads = {};
  state.modelSearch.seq += 1;
  renderSidebar();
  state.activeClassKey = state.classes[0]?.key || null;
  state.view = "label";
  state.filter = "all";
  state.page = 1;
  state.viewToken += 1;
  renderTopbar();
  renderJobBar();
  startPolling();
  await loadLabelListAndSelect({ fallbackIndex: 0 });
  // Seed job tracking with currently active/recent jobs without firing old toasts.
  const all = [state.jobs.active, ...(state.jobs.recent || [])].filter(Boolean);
  all.forEach((job) => {
    if (!state.jobSeen[job.id]) state.jobSeen[job.id] = job.status;
  });
}

async function loadProjectData(projectId) {
  try {
    const [overview, modelsRes, jobsRes] = await Promise.all([
      rawApi(`/projects/${projectId}`),
      rawApi(`/projects/${projectId}/models`),
      rawApi(`/projects/${projectId}/jobs?limit=10`),
    ]);
    if (projectId !== state.projectId) return false;
    state.project = overview.project;
    state.stats = overview.stats;
    state.classes = overview.classes;
    state.models = modelsRes.models;
    state.externalModels = modelsRes.external_models || [];
    state.jobs = jobsRes;
    state.augmentSchemes = overview.augment_schemes || [];
    applyQuickExportConfig(overview.quick_export);
    applyOfflineAugmentConfig(overview.offline_augment);
    return true;
  } catch (error) {
    showToast(error.message, "error");
    return false;
  }
}

async function refreshProjectsList() {
  const data = await rawApi("/projects");
  state.projects = data.projects || [];
}

async function createProjectFlow() {
  const values = await openModal({
    title: "新建标注项目",
    description: "项目会拥有独立的类别、图片、模型和训练记录。",
    fields: [{ name: "name", label: "项目名称", placeholder: "例如：路口车辆与行人", value: "" }],
    submitLabel: "创建项目",
  });
  if (!values) return;
  if (!values.name.trim()) {
    showToast("请填写项目名称", "error");
    return;
  }
  try {
    const overview = await rawApi("/projects", { method: "POST", body: { name: values.name } });
    await refreshProjectsList();
    await enterProject(overview.project.id);
    showToast("项目已创建。先添加类别，再导入图片。", "success");
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function createDemoFlow() {
  const button = $("onboardDemoBtn");
  if (button) {
    button.disabled = true;
    button.innerHTML = '<span class="spin">◌</span> 正在生成演示场景…';
  }
  try {
    const overview = await rawApi("/projects/demo", { method: "POST" });
    await refreshProjectsList();
    if (button) button.innerHTML = "载入演示数据 <span>先看效果</span>";
    if (button) button.disabled = false;
    await enterProject(overview.project.id);
    showToast("已载入 48 张合成演示图片，31 张正样本、3 张负样本已确认。", "success");
  } catch (error) {
    if (button) {
      button.disabled = false;
      button.innerHTML = "载入演示数据 <span>先看效果</span>";
    }
    showToast(error.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Box editor
// ---------------------------------------------------------------------------

class BoxEditor {
  constructor({ img, canvas, boxes, classes, activeClassKey, onChange, onSelect, onMessage, onReady, onError }) {
    this.img = img;
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.boxes = boxes;
    this.classes = classes;
    this.classMap = new Map(classes.map((c) => [c.key, c]));
    this.activeClassKey = activeClassKey;
    this.onChange = onChange;
    this.onSelect = onSelect;
    this.onMessage = onMessage;
    this.onReady = onReady;
    this.onError = onError;
    this.ready = false;
    this.cssW = 0;
    this.cssH = 0;
    this.dpr = 1;
    this.selectedIndex = -1;
    this.mode = null;
    this.start = null;
    this.orig = null;
    this.handle = null;
    this.previewBox = null;
    this.modifiedInDrag = false;
    this.undoStack = [];
    this.redoStack = [];
    this.undoCaptured = false;
    this.abort = new AbortController();
    this.resizeObserver = null;
    this.onImageLoad = () => this.imageReady();
    this.onImageError = () => this.imageError();
    this.img.addEventListener("load", this.onImageLoad, { signal: this.abort.signal });
    this.img.addEventListener("error", this.onImageError, { signal: this.abort.signal });
    this.canvas.addEventListener("pointerdown", (event) => this.pointerDown(event), { signal: this.abort.signal });
    this.canvas.addEventListener("pointermove", (event) => this.pointerMove(event), { signal: this.abort.signal });
    this.canvas.addEventListener("pointerup", (event) => this.pointerUp(event), { signal: this.abort.signal });
    this.canvas.addEventListener("pointercancel", (event) => this.pointerUp(event), { signal: this.abort.signal });
    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => this.syncCanvas());
      this.resizeObserver.observe(this.img);
    }
    if (this.img.complete && this.img.naturalWidth) {
      queueMicrotask(() => this.imageReady());
    }
  }

  dispose() {
    this.abort.abort();
    if (this.resizeObserver) this.resizeObserver.disconnect();
    this.resizeObserver = null;
    this.ready = false;
  }

  imageReady() {
    this.ready = true;
    const stage = this.img.closest(".canvas-stage, .immersive-stage");
    if (stage) stage.classList.add("ready");
    this.syncCanvas();
    if (this.onReady) this.onReady();
    this.draw();
  }

  imageError() {
    this.ready = false;
    const stage = this.img.closest(".canvas-stage, .immersive-stage");
    const empty = stage?.querySelector(".canvas-empty, .immersive-empty") || document.querySelector("#canvasStage .canvas-empty");
    if (empty) empty.innerHTML = "<strong>图片未能加载</strong><span>文件可能已被移动，或格式不受浏览器支持。</span>";
    if (this.onError) this.onError("图片未能加载");
  }

  syncCanvas() {
    if (!this.ready) return;
    const width = Math.max(1, Math.round(this.img.clientWidth));
    const height = Math.max(1, Math.round(this.img.clientHeight));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.cssW = width;
    this.cssH = height;
    this.dpr = dpr;
    const pixelW = Math.round(width * dpr);
    const pixelH = Math.round(height * dpr);
    if (this.canvas.width !== pixelW) this.canvas.width = pixelW;
    if (this.canvas.height !== pixelH) this.canvas.height = pixelH;
    this.canvas.style.width = width + "px";
    this.canvas.style.height = height + "px";
    this.draw();
  }

  setActiveClass(key) {
    this.activeClassKey = key;
  }

  select(index) {
    this.selectedIndex = index;
    this.draw();
    if (this.onSelect) this.onSelect(index);
  }

  snapshot() {
    return { boxes: clone(this.boxes), selectedIndex: this.selectedIndex };
  }

  captureUndo() {
    this.undoStack.push(this.snapshot());
    if (this.undoStack.length > 60) this.undoStack.shift();
    this.redoStack = [];
  }

  applySnapshot(snapshot) {
    this.boxes.splice(0, this.boxes.length, ...clone(snapshot.boxes));
    this.selectedIndex =
      snapshot.selectedIndex >= 0 && snapshot.selectedIndex < this.boxes.length
        ? snapshot.selectedIndex
        : -1;
    this.mode = null;
    this.previewBox = null;
    this.draw();
    if (this.onSelect) this.onSelect(this.selectedIndex);
    if (this.onChange) this.onChange(this.boxes);
  }

  undo() {
    if (!this.undoStack.length) return false;
    this.redoStack.push(this.snapshot());
    const previous = this.undoStack.pop();
    this.applySnapshot(previous);
    return true;
  }

  redo() {
    if (!this.redoStack.length) return false;
    this.undoStack.push(this.snapshot());
    const next = this.redoStack.pop();
    this.applySnapshot(next);
    return true;
  }

  changeSelectedClass(key) {
    if (this.selectedIndex < 0 || !this.boxes[this.selectedIndex]) return;
    const box = this.boxes[this.selectedIndex];
    if (box.class_id === key) return;
    this.captureUndo();
    box.class_id = key;
    delete box.score;
    delete box.source;
    this.draw();
    if (this.onChange) this.onChange(this.boxes);
  }

  removeBox(index) {
    if (index < 0 || index >= this.boxes.length) return;
    this.captureUndo();
    this.boxes.splice(index, 1);
    this.selectedIndex = -1;
    this.draw();
    if (this.onSelect) this.onSelect(-1);
    if (this.onChange) this.onChange(this.boxes);
  }

  removeSelected() {
    if (this.selectedIndex < 0) {
      if (this.onMessage) this.onMessage("先点选一个标注框");
      return;
    }
    this.removeBox(this.selectedIndex);
  }

  pointerPos(event) {
    const rect = this.img.getBoundingClientRect();
    return {
      x: clamp((event.clientX - rect.left) / rect.width, 0, 1),
      y: clamp((event.clientY - rect.top) / rect.height, 0, 1),
      px: event.clientX - rect.left,
      py: event.clientY - rect.top,
    };
  }

  boxPx(box) {
    return {
      x1: (box.x - box.w / 2) * this.cssW,
      y1: (box.y - box.h / 2) * this.cssH,
      x2: (box.x + box.w / 2) * this.cssW,
      y2: (box.y + box.h / 2) * this.cssH,
    };
  }

  hitTest(px, py) {
    const tolerance = 8;
    if (this.selectedIndex >= 0 && this.boxes[this.selectedIndex]) {
      const rect = this.boxPx(this.boxes[this.selectedIndex]);
      const handles = {
        nw: [rect.x1, rect.y1],
        ne: [rect.x2, rect.y1],
        sw: [rect.x1, rect.y2],
        se: [rect.x2, rect.y2],
      };
      for (const [name, point] of Object.entries(handles)) {
        if (Math.abs(px - point[0]) <= tolerance && Math.abs(py - point[1]) <= tolerance) {
          return { index: this.selectedIndex, mode: "resize", handle: name };
        }
      }
    }
    for (let i = this.boxes.length - 1; i >= 0; i -= 1) {
      const rect = this.boxPx(this.boxes[i]);
      if (px >= rect.x1 - 3 && px <= rect.x2 + 3 && py >= rect.y1 - 3 && py <= rect.y2 + 3) {
        return { index: i, mode: "move", handle: null };
      }
    }
    return null;
  }

  pointerDown(event) {
    if (event.button != null && event.button !== 0) return;
    if (!this.ready) return;
    event.preventDefault();
    const pos = this.pointerPos(event);
    const hit = this.hitTest(pos.px, pos.py);
    if (hit) {
      this.select(hit.index);
      this.mode = hit.mode;
      this.handle = hit.handle;
      this.start = pos;
      this.orig = clone(this.boxes[hit.index]);
      this.modifiedInDrag = false;
      this.undoCaptured = false;
      try {
        this.canvas.setPointerCapture(event.pointerId);
      } catch (error) {
        // ignore
      }
      return;
    }
    if (!this.activeClassKey) {
      if (this.onMessage) this.onMessage("先添加或选择一个类别，再在图片上画框");
      return;
    }
    this.select(-1);
    this.mode = "draw";
    this.start = pos;
    this.orig = null;
    this.previewBox = { x: pos.x, y: pos.y, w: 0, h: 0 };
    this.undoCaptured = false;
    try {
      this.canvas.setPointerCapture(event.pointerId);
    } catch (error) {
      // ignore
    }
  }

  pointerMove(event) {
    if (!this.mode || !this.ready) return;
    const pos = this.pointerPos(event);
    if (this.mode === "draw") {
      const x1 = Math.min(this.start.x, pos.x);
      const x2 = Math.max(this.start.x, pos.x);
      const y1 = Math.min(this.start.y, pos.y);
      const y2 = Math.max(this.start.y, pos.y);
      this.previewBox = { x: (x1 + x2) / 2, y: (y1 + y2) / 2, w: x2 - x1, h: y2 - y1 };
      this.draw();
      return;
    }
    if (this.mode === "move" && this.orig) {
      const box = this.boxes[this.selectedIndex];
      const dx = pos.x - this.start.x;
      const dy = pos.y - this.start.y;
      const nx = clamp(this.orig.x + dx, this.orig.w / 2, 1 - this.orig.w / 2);
      const ny = clamp(this.orig.y + dy, this.orig.h / 2, 1 - this.orig.h / 2);
      if (Math.abs(nx - this.orig.x) > 0.0001 || Math.abs(ny - this.orig.y) > 0.0001) {
        if (!this.undoCaptured) {
          this.captureUndo();
          this.undoCaptured = true;
        }
        box.x = nx;
        box.y = ny;
        delete box.score;
        delete box.source;
        this.modifiedInDrag = true;
      }
      this.draw();
      return;
    }
    if (this.mode === "resize" && this.orig) {
      const box = this.boxes[this.selectedIndex];
      const rect = this.boxPx(this.orig);
      const movingLeft = this.handle.includes("w");
      const movingTop = this.handle.includes("n");
      const px = clamp(pos.x * this.cssW, 0, this.cssW);
      const py = clamp(pos.y * this.cssH, 0, this.cssH);
      const x1 = movingLeft ? px : rect.x1;
      const x2 = movingLeft ? rect.x2 : px;
      const y1 = movingTop ? py : rect.y1;
      const y2 = movingTop ? rect.y2 : py;
      const left = Math.min(x1, x2);
      const right = Math.max(x1, x2);
      const top = Math.min(y1, y2);
      const bottom = Math.max(y1, y2);
      if (right - left >= 6 && bottom - top >= 6) {
        if (!this.undoCaptured) {
          this.captureUndo();
          this.undoCaptured = true;
        }
        const next = {
          class_id: this.orig.class_id,
          x: ((left + right) / 2) / this.cssW,
          y: ((top + bottom) / 2) / this.cssH,
          w: (right - left) / this.cssW,
          h: (bottom - top) / this.cssH,
        };
        box.x = next.x;
        box.y = next.y;
        box.w = next.w;
        box.h = next.h;
        delete box.score;
        delete box.source;
        this.modifiedInDrag = true;
      }
      this.draw();
    }
  }

  pointerUp(event) {
    if (!this.mode) return;
    try {
      this.canvas.releasePointerCapture(event.pointerId);
    } catch (error) {
      // ignore
    }
    if (this.mode === "draw" && this.previewBox) {
      const minW = 6 / Math.max(1, this.cssW);
      const minH = 6 / Math.max(1, this.cssH);
      if (this.previewBox.w >= minW && this.previewBox.h >= minH) {
        if (!this.undoCaptured) {
          this.captureUndo();
          this.undoCaptured = true;
        }
        this.boxes.push({
          class_id: this.activeClassKey,
          x: this.previewBox.x,
          y: this.previewBox.y,
          w: this.previewBox.w,
          h: this.previewBox.h,
        });
        this.selectedIndex = this.boxes.length - 1;
        if (this.onSelect) this.onSelect(this.selectedIndex);
        if (this.onChange) this.onChange(this.boxes);
      }
    } else if (this.modifiedInDrag && this.onChange) {
      this.onChange(this.boxes);
    }
    this.mode = null;
    this.previewBox = null;
    this.start = null;
    this.orig = null;
    this.handle = null;
    this.modifiedInDrag = false;
    this.undoCaptured = false;
    this.draw();
  }

  draw() {
    if (!this.ctx) return;
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    if (!this.ready || !this.cssW || !this.cssH) return;
    this.boxes.forEach((box, index) => this.drawBox(ctx, box, index === this.selectedIndex));
    if (this.previewBox && this.previewBox.w > 0 && this.previewBox.h > 0) {
      const r = this.boxPx(this.previewBox);
      ctx.save();
      ctx.strokeStyle = "#ffb18f";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
      ctx.restore();
    }
  }

  drawBox(ctx, box, selected) {
    const rect = this.boxPx(box);
    const color = classColor(box.class_id);
    const x1 = Math.max(0, rect.x1);
    const y1 = Math.max(0, rect.y1);
    const x2 = Math.min(this.cssW, rect.x2);
    const y2 = Math.min(this.cssH, rect.y2);
    ctx.save();
    ctx.lineJoin = "round";
    if (selected) {
      ctx.fillStyle = color + "22";
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 4;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = "#ff6b35";
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    const label = `${className(box.class_id)}${typeof box.score === "number" ? " " + box.score.toFixed(2) : ""}`;
    ctx.font = '600 12px "Segoe UI", "Microsoft YaHei", sans-serif';
    const metrics = ctx.measureText(label);
    const labelW = metrics.width + 12;
    const labelH = 20;
    let labelX = clamp(x1, 0, Math.max(0, this.cssW - labelW));
    let labelY = y1 - labelH - 2;
    if (labelY < 2) labelY = Math.min(this.cssH - labelH - 2, y1 + 2);
    ctx.fillStyle = selected ? "#18211c" : color;
    ctx.fillRect(labelX, labelY, labelW, labelH);
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.fillText(label, labelX + 6, labelY + labelH / 2 + 0.5);
    if (selected) {
      const points = [
        [x1, y1],
        [x2, y1],
        [x1, y2],
        [x2, y2],
      ];
      for (const [hx, hy] of points) {
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = "#ff6b35";
        ctx.lineWidth = 2;
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
        ctx.strokeRect(hx - 4, hy - 4, 8, 8);
      }
    }
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------
// Label workspace
// ---------------------------------------------------------------------------

function filterCount(id) {
  const s = state.stats || {};
  if (id === "all") return s.total || 0;
  return s[id] || 0;
}

function filterChipsHtml() {
  return FILTERS.map(
    (item) => `<button class="filter-chip ${state.filter === item.id ? "active" : ""}" data-label-filter="${item.id}">${item.label}<b>${filterCount(item.id)}</b></button>`
  ).join("");
}

function imageListHtml() {
  const data = state.imagesData || { items: [], total: 0, page: 1, pages: 1 };
  if (!data.items.length) {
    return `<div class="mini-empty">这个筛选下暂时没有图片。</div>`;
  }
  return data.items
    .map((item) => {
      const isActive = state.current && state.current.id === item.id;
      return `<button type="button" class="image-item ${isActive ? "active" : ""}" data-image-id="${esc(item.id)}" id="imageItem_${esc(item.id)}">
        <span class="thumb"><img loading="lazy" src="${imageFileUrl(item.id)}" alt=""><i class="thumb-status ${esc(item.status)}"></i></span>
        <span class="image-meta"><strong>${esc(item.filename)}</strong><span id="itemMeta_${esc(item.id)}">${esc(statusText(item))}</span></span>
      </button>`;
    })
    .join("");
}

function pagerHtml() {
  const data = state.imagesData || { total: 0, page: 1, pages: 1 };
  return `<div class="pager">
    <button type="button" data-page="prev" ${data.page <= 1 ? "disabled" : ""}>← 上一页</button>
    <span>${data.page} / ${data.pages || 1} 页 · ${data.total} 张</span>
    <button type="button" data-page="next" ${data.page >= data.pages ? "disabled" : ""}>下一页 →</button>
  </div>`;
}

function classRowHtml() {
  const deleting = state.classDeleteMode;
  const chips = state.classes
    .map((cls) => {
      if (deleting) {
        const selected = state.classDeleteSelected.has(cls.key);
        return `<button type="button" class="class-chip class-deleting ${selected ? "delete-selected" : ""}" data-action="toggle-class-delete" data-class-key="${esc(cls.key)}" title="点击选择 / 取消选择要删除的类别"><span class="class-check">${selected ? "✓" : ""}</span>${esc(cls.name)}</button>`;
      }
      return `<button type="button" class="class-chip ${cls.key === state.activeClassKey ? "active" : ""}" data-action="select-class" data-class-key="${esc(cls.key)}" title="单击选择；双击重命名"><i style="background:${esc(cls.color)}"></i>${esc(cls.name)}</button>`;
    })
    .join("");
  const selectedCount = state.classDeleteSelected.size;
  const controls = deleting
    ? `<button type="button" class="class-chip class-delete-confirm" data-action="confirm-class-delete">删除所选${selectedCount ? `（${selectedCount}）` : ""}</button>
       <button type="button" class="class-chip class-delete-cancel" data-action="cancel-class-delete">取消</button>
       <span class="class-hint">批量删除：点击类别多选；被删类别的框会从所有图片移除</span>`
    : `<button type="button" class="class-chip class-add" data-action="add-class">＋ 类别</button>
       <button type="button" class="class-chip class-delete-entry" data-action="start-class-delete" title="批量选择并删除类别">批量删除</button>
       <span class="class-hint">${state.classes.length ? "选中某个框后点击类别可改类 · 双击改名" : "先添加类别，再画框"}</span>`;
  return `<div class="class-row" id="classRow">
    ${chips}
    ${controls}
  </div>`;
}

function boxScoreLine(item) {
  if (!item || item.status !== "draft" || item.min_score == null) return "";
  return `<div class="score-line">最低框分 <b>${Number(item.min_score).toFixed(2)}</b> · 批量接受要求所有框都达到阈值</div>`;
}

function boxListHtml(item) {
  if (!item) return "";
  if (!item.boxes?.length) return `<div class="mini-empty">暂无标注框。${item.status === "negative" ? "若需重新标注，在图片上直接画框。" : "在图片上拖拽即可画框。"}</div>`;
  return item.boxes
    .map((box, index) => {
      const selected = state.editor && state.editor.selectedIndex === index;
      const options = state.classes
        .map((cls) => `<option value="${esc(cls.key)}" ${cls.key === box.class_id ? "selected" : ""}>${esc(cls.name)}</option>`)
        .join("");
      return `<div class="box-row ${selected ? "active" : ""}" data-box-index="${index}">
        <span class="box-dot" style="background:${esc(classColor(box.class_id))}"></span>
        <select data-box-class="${index}" aria-label="标注框类别">${options}</select>
        ${typeof box.score === "number" ? `<span class="box-score">${box.score.toFixed(2)}</span>` : ""}
        <button type="button" class="box-remove" data-action="remove-box" data-box-index="${index}" title="删除此框" aria-label="删除此框">×</button>
      </div>`;
    })
    .join("");
}

function inspectorHtml() {
  const item = state.current;
  if (!item) {
    return `<div class="inspector-head"><h3>图片检查</h3><span class="tag gray">未选择</span></div>
      <div class="empty-state" style="min-height:220px"><div class="empty-symbol">◎</div><h3>从左侧选择图片</h3><p>然后画框、确认，或查看模型草稿。</p></div>`;
  }
  const hasBoxes = (item.boxes || []).length > 0;
  const canConfirm = hasBoxes && state.classes.length > 0;
  const isNegative = item.status === "negative";
  return `<div class="inspector-head"><h3>图片检查</h3>${statusTag(item)}</div>
    <div class="status-block">
      <div class="status-top"><strong>当前状态</strong><span class="muted" style="font-size:10px">${esc(item.filename)}</span></div>
      <p>${esc(statusDescription(item))}</p>
      ${boxScoreLine(item)}
    </div>
    <div class="inspector-actions">
      <button type="button" class="btn btn-primary confirm" data-action="confirm" ${canConfirm ? "" : "disabled"}>${item.status === "confirmed" ? "更新确认" : "确认标注"}</button>
      <button type="button" class="btn" data-action="negative" ${isNegative ? "disabled" : ""}>${isNegative ? "已确认无目标" : "确认无目标"}</button>
    </div>
    <div class="section-head" style="margin-bottom:2px"><h2>标注框 <span class="muted" style="font-family:var(--mono);font-weight:500">${(item.boxes || []).length}</span></h2><span class="side-note">按绘制顺序</span></div>
    <div class="box-list" id="boxList">${boxListHtml(item)}</div>
    <div class="inspector-tip"><strong>操作提示</strong><br>在图片空白处拖拽画新框。点选框后拖拽内部移动、拖拽四角缩放；按 <kbd>Space</kbd> 删除选中框，<kbd>Ctrl</kbd>+<kbd>Z</kbd> 撤回上一步框编辑。改框或改类别后，该框的模型置信度会被移除。</div>`;
}

function reviewStripHtml() {
  const draft = state.stats.draft || 0;
  const manual = state.stats.draft_manual || 0;
  return `<div class="review-strip">
    <div><strong>复查队列 · ${draft} 张草稿</strong><p>${draft ? `空结果优先，其后是低置信草稿。${manual ? `其中有 ${manual} 张手动草稿。` : ""}` : "现在没有待复查的模型草稿。"}</p></div>
    <div class="review-accept">
      批量接受所有框置信度 ≥
      <input class="threshold-input" id="acceptThreshold" type="number" min="0.1" max="0.99" step="0.05" value="0.7" aria-label="批量接受阈值">
      <button type="button" class="btn btn-sm btn-dark" data-action="accept-drafts" ${draft ? "" : "disabled"}>批量接受</button>
    </div>
  </div>`;
}

function labelViewHtml() {
  const current = state.current;
  const data = state.imagesData || { items: [], total: 0, page: 1, pages: 1 };
  const stage = current
    ? `<img id="editorImage" alt="${esc(current.filename)}"><div class="canvas-empty" id="canvasEmpty"><div class="empty-symbol">◌</div><span>正在载入图片…</span></div><canvas id="editorCanvas" aria-label="标注画布"></canvas>`
    : `<div class="canvas-empty" id="canvasEmpty"><div class="empty-symbol">＋</div><strong>${data.items.length ? "选择一张图片开始" : "这个筛选下没有图片"}</strong><span>${data.items.length ? "从左侧图片库选择，或直接上传更多图片。" : "切换筛选条件，或继续导入图片。"}</span></div>`;
  return `<div class="label-layout">
    <section class="card image-panel">
      <div class="panel-head"><strong>图片库</strong><span>第 ${data.page} / ${data.pages || 1} 页</span></div>
      <div class="filter-chips">${filterChipsHtml()}</div>
      <div class="image-list" id="imageList">${imageListHtml()}</div>
      ${pagerHtml()}
    </section>
    <section class="card editor-panel">
      <div class="editor-head">
        <div class="editor-file">
          <strong>${current ? esc(current.filename) : "未选择图片"}</strong>
          <span>${current ? `${current.width} × ${current.height} · <span id="editorStatusBadge">${statusTag(current)}</span> · CUDA/CPU 本地推理` : "从左侧选择图片开始标注"}</span>
        </div>
        <div class="editor-actions">
          <button type="button" class="btn btn-sm btn-immersive" data-action="enter-immersive" title="沉浸标注：放大画布、滚轮等比缩放、右侧显示标注进度" aria-label="进入沉浸标注">⛶ 沉浸标注</button>
          <button type="button" class="btn btn-sm" data-action="undo" title="撤回上一步标注操作（Ctrl+Z）" aria-label="撤回上一步">↶</button>
          <button type="button" class="btn btn-sm" data-action="prev-image" title="上一张（A）" aria-label="上一张">‹</button>
          <button type="button" class="btn btn-sm" data-action="next-image" title="下一张（D）" aria-label="下一张">›</button>
          <button type="button" class="btn btn-sm" data-action="upload">＋ 图片</button>
          <button type="button" class="btn btn-sm" data-action="import-path" title="打开文件夹选择窗口，导入本机图片文件夹">${icon("folder")} 图片文件夹</button>
          <button type="button" class="btn btn-sm" data-action="import-annotations" title="导入 YOLO TXT / Pascal VOC XML / COCO JSON 标注">导入标注</button>
        </div>
      </div>
      ${classRowHtml()}
      <div class="quick-export-bar" id="quickExportBar">${quickExportBarInnerHtml()}</div>
      ${state.view === "review" ? reviewStripHtml() : ""}
      <div class="canvas-wrap">
        <div class="canvas-stage" id="canvasStage">${stage}</div>
      </div>
      <div class="editor-statusbar">
        <span class="save-state"><i class="save-dot saved" id="saveDot"></i><span id="saveStateText">${current ? "已载入 · 自动保存" : "等待图片"}</span></span>
        <span class="kbd-hint"><kbd>A</kbd>/<kbd>D</kbd> 切图 · <kbd>Q</kbd>/<kbd>E</kbd> 切类 · <kbd>Space</kbd> 删除框</span>
      </div>
    </section>
    <aside class="card inspector" id="inspector">${inspectorHtml()}</aside>
  </div>`;
}

function projectEmptyHtml() {
  const classNameList = state.classes.length
    ? state.classes.map((c) => `<span class="class-chip" style="cursor:default"><i style="background:${esc(c.color)}"></i>${esc(c.name)}</span>`).join("")
    : "";
  return `<div class="stack">
    <section class="card card-pad">
      <div class="empty-state" style="min-height:300px">
        <div class="empty-symbol">＋</div>
        <h3>${state.classes.length ? "项目已经准备好，导入第一批图片" : "先定义类别，再导入图片"}</h3>
        <p>${state.classes.length ? "先人工完整标注一小批种子图片。包含目标、尺寸和场景的变化，比单纯凑够数量更重要。" : "类别是标注的基础。建议先用 1–3 个明确的目标类别启动，之后添加类别需要谨慎处理旧模型。"}</p>
        <div class="inline-form" style="justify-content:center;margin-top:6px">
          ${state.classes.length ? "" : `<button type="button" class="btn btn-primary" data-action="add-class">＋ 添加第一个类别</button>`}
          <button type="button" class="btn ${state.classes.length ? "btn-primary" : ""}" data-action="upload">上传图片</button>
          <button type="button" class="btn" data-action="import-path">从本机文件夹导入</button>
        </div>
        ${classNameList ? `<div class="inline-form" style="justify-content:center;margin-top:4px">${classNameList}</div>` : ""}
      </div>
    </section>
    <div class="three-col">
      <div class="card card-pad"><p class="eyebrow">01 / SEED</p><h2 style="font-size:16px;margin-top:6px">先确认 5–30 张</h2><p class="muted" style="font-size:12px;margin-top:5px">每类都要有标注框，并包含不同的尺度与背景。确认无目标的图片也是有效的负样本。</p></div>
      <div class="card card-pad"><p class="eyebrow">02 / AUGMENT + TRAIN</p><h2 style="font-size:16px;margin-top:6px">增强后训练第一轮</h2><p class="muted" style="font-size:12px;margin-top:5px">验证集和测试集保持原样，首次训练会自动固定划分。CPU 也能跑，GPU 会明显更快。</p></div>
      <div class="card card-pad"><p class="eyebrow">03 / PRE-LABEL + REVIEW</p><h2 style="font-size:16px;margin-top:6px">让模型先画，人只判断</h2><p class="muted" style="font-size:12px;margin-top:5px">预标结果全部是草稿。高置信的可以批量接受，空结果和低置信的回到人工复查。</p></div>
    </div>
  </div>`;
}

async function loadLabelListAndSelect({ keepId = null, fallbackIndex = 0 } = {}) {
  const view = state.view;
  const token = ++state.viewToken;
  const filter = state.filter;
  let data;
  try {
    data = await pj(`/images?filter=${encodeURIComponent(filter)}&page=${state.page}&page_size=${PAGE_SIZE}`);
  } catch (error) {
    showToast(error.message, "error");
    return;
  }
  if (token !== state.viewToken || view !== state.view) return;
  if (data.page > data.pages) {
    state.page = data.pages;
    return loadLabelListAndSelect({ keepId, fallbackIndex });
  }
  state.imagesData = data;
  let index = keepId ? data.items.findIndex((item) => item.id === keepId) : -1;
  if (index < 0 && data.items.length) {
    index = clamp(Number(fallbackIndex) || 0, 0, data.items.length - 1);
  }
  if (index >= 0) {
    let detail;
    try {
      detail = await pj(`/images/${data.items[index].id}`);
    } catch (error) {
      detail = null;
    }
    if (token !== state.viewToken || view !== state.view) return;
    state.current = detail;
    if (!detail) index = -1;
  } else {
    state.current = null;
  }
  if (token !== state.viewToken || view !== state.view) return;
  state.currentIndex = index;
  state.dirty = false;
  state.saving = null;
  state.saveTimer = null;
  renderCurrentLabelView();
}

function renderCurrentLabelView() {
  disposeEditor();
  if ((state.stats.total || 0) === 0) {
    if (state.immersiveOpen) dismissImmersiveDom();
    $("main").innerHTML = projectEmptyHtml();
    return;
  }
  $("main").innerHTML = labelViewHtml();
  if (state.immersiveOpen) {
    if (state.current) {
      renderImmersiveOverlay();
    } else {
      dismissImmersiveDom();
      showToast("当前筛选下没有更多图片，已退出沉浸标注");
    }
  } else {
    mountEditor();
  }
  setSaveState(state.current ? "saved" : "");
}

function disposeEditor() {
  const editors = new Set([state.editor, state.immersiveEditor].filter(Boolean));
  editors.forEach((editor) => editor.dispose());
  state.editor = null;
  state.immersiveEditor = null;
}

function mountEditor() {
  disposeEditor();
  const image = $("editorImage");
  const canvas = $("editorCanvas");
  if (!image || !canvas || !state.current) return;
  state.editor = new BoxEditor({
    img: image,
    canvas,
    boxes: state.current.boxes || [],
    classes: state.classes,
    activeClassKey: state.activeClassKey,
    onChange: (boxes) => {
      if (!state.current) return;
      state.current.boxes = boxes;
      state.current.box_count = boxes.length;
      refreshInspectorAndMeta();
      markDirty();
    },
    onSelect: () => {
      refreshInspectorAndMeta();
    },
    onMessage: (message) => showToast(message),
    onError: () => {
      const saveText = $("saveStateText");
      if (saveText) saveText.textContent = "图片加载失败";
    },
  });
  image.src = imageFileUrl(state.current.id);
  canvas.style.pointerEvents = state.classDeleteMode ? "none" : "";
}

// ---------------------------------------------------------------------------
// Immersive label mode
// ---------------------------------------------------------------------------

function immersiveProgressInfo() {
  const stats = state.stats || {};
  const total = Number(stats.total) || 0;
  const annotated = (Number(stats.confirmed) || 0) + (Number(stats.negative) || 0);
  const data = state.imagesData || { items: [], total: 0, page: 1, pages: 1 };
  const items = data.items || [];
  const page = Math.max(1, Number(data.page) || 1);
  const pages = Math.max(1, Number(data.pages) || 1);
  const currentNo = state.current && state.currentIndex >= 0 ? (page - 1) * PAGE_SIZE + state.currentIndex + 1 : 0;
  const filter = FILTERS.find((row) => row.id === state.filter) || FILTERS[0];
  return {
    stats,
    total,
    annotated,
    pct: total ? Math.min(100, annotated / total * 100) : 0,
    data,
    items,
    page,
    pages,
    filterTotal: Number(data.total) || 0,
    currentNo,
    filterLabel: filter.label,
    canPrev: state.currentIndex > 0 || page > 1,
    canNext: state.currentIndex >= 0 && (state.currentIndex < items.length - 1 || page < pages),
  };
}

function immersiveSideHtml() {
  const current = state.current;
  if (!current) return "";
  const p = immersiveProgressInfo();
  const stats = p.stats;
  const hasBoxes = (current.boxes || []).length > 0;
  const canConfirm = hasBoxes && state.classes.length > 0;
  const isNegative = current.status === "negative";
  const chips = state.classes.length
    ? state.classes
      .map((cls) => `<button type="button" class="imm-class-chip ${cls.key === state.activeClassKey ? "active" : ""}" data-immersive-class="${esc(cls.key)}" title="单击选择绘制类别"><i style="background:${esc(cls.color || "#c9f27b")}"></i>${esc(cls.name)}</button>`)
      .join("")
    : `<span class="imm-muted">还没有类别</span>`;
  return `<div class="imm-side-head">
      <p class="eyebrow">IMMERSIVE ANNOTATION</p>
      <h2>沉浸标注</h2>
    </div>
    <section class="imm-card imm-progress-card" aria-label="标注进度">
      <div class="imm-card-title">已标注（已确认 + 无目标）</div>
      <div class="imm-progress-big"><strong id="immAnnotated" aria-live="polite">${p.annotated}</strong><span>/ <span id="immTotal">${p.total}</span> 张</span></div>
      <div class="imm-progress-bar" aria-hidden="true"><i id="immProgressFill" style="width:${p.pct.toFixed(2)}%"></i></div>
      <div class="imm-breakdown">
        <span>已确认 <b id="immConfirmed">${Number(stats.confirmed) || 0}</b></span>
        <span>无目标 <b id="immNegative">${Number(stats.negative) || 0}</b></span>
        <span>草稿 <b id="immDraft">${Number(stats.draft) || 0}</b></span>
        <span>未标注 <b id="immUnlabeled">${Number(stats.unlabeled) || 0}</b></span>
      </div>
      <div class="imm-current-position">
        <span>当前筛选 · ${esc(p.filterLabel)}</span>
        <p>当前第 <b id="immCurrentNo">${p.currentNo || "—"}</b> 张 / 共 <span id="immFilterTotal">${p.filterTotal}</span> 张 · 第 <span id="immPageNo">${p.page}</span> / <span id="immPageTotal">${p.pages}</span> 页</p>
      </div>
    </section>
    <section class="imm-card">
      <div class="imm-card-row"><span class="imm-card-title">当前图片</span><span id="immersiveStatusSlot">${statusTag(current)}</span></div>
      <strong class="imm-filename" title="${esc(current.filename)}">${esc(current.filename)}</strong>
      <div class="imm-meta-grid">
        <span>图片尺寸</span><b>${current.width} × ${current.height}</b>
        <span>标注框</span><b id="immBoxCount">${(current.boxes || []).length} 个</b>
      </div>
    </section>
    <section class="imm-card">
      <div class="imm-card-row"><span class="imm-card-title">当前绘制类别</span><span class="imm-kbd">Q / E 切换</span></div>
      <div class="imm-class-list" id="immersiveClassChips">${chips}</div>
    </section>
    <section class="imm-actions">
      <div class="imm-actions-row">
        <button type="button" class="imm-btn" data-immersive-action="undo">↶ 撤回</button>
        <button type="button" class="imm-btn" id="immersivePrevBtn" data-immersive-action="prev" ${p.canPrev ? "" : "disabled"}>‹ 上一张</button>
        <button type="button" class="imm-btn" id="immersiveNextBtn" data-immersive-action="next" ${p.canNext ? "" : "disabled"}>下一张 ›</button>
      </div>
      <button type="button" class="imm-btn imm-btn-primary" id="immersiveConfirmBtn" data-immersive-action="confirm" ${canConfirm ? "" : "disabled"}>${current.status === "confirmed" ? "更新确认" : "确认标注"}</button>
      <button type="button" class="imm-btn" id="immersiveNegativeBtn" data-immersive-action="negative" ${isNegative ? "disabled" : ""}>${isNegative ? "已确认无目标" : "确认无目标"}</button>
    </section>
    <p class="imm-tip">滚轮：放大 / 缩小（等比，不变形）；中键拖动或滚动条：平移；双击画布或“适应窗口”：还原大小。放大后可以直接画框、移动和调整四角，保存的仍是图片原始坐标。</p>`;
}

function immersiveOverlayHtml() {
  const current = state.current;
  return `<div class="immersive-main">
    <header class="immersive-topbar">
      <div class="immersive-heading">
        <p class="eyebrow">IMMERSIVE ANNOTATION</p>
        <strong title="${esc(current?.filename || "")}">${esc(current?.filename || "")}</strong>
      </div>
      <div class="immersive-zoom-tools" role="group" aria-label="画布缩放">
        <button type="button" data-immersive-action="zoom-out" title="缩小" aria-label="缩小">−</button>
        <span id="immersiveZoomLabel" aria-live="polite">100%</span>
        <button type="button" data-immersive-action="zoom-in" title="放大" aria-label="放大">＋</button>
        <button type="button" data-immersive-action="zoom-fit" title="适应窗口并还原缩放">适应窗口</button>
      </div>
      <div class="immersive-top-actions">
        <button type="button" class="imm-btn" id="immersiveFullscreenBtn" data-immersive-action="fullscreen" title="切换浏览器全屏">⛶ 全屏</button>
        <button type="button" class="imm-btn immersive-exit" data-immersive-action="close" title="退出沉浸标注（Esc）">退出沉浸</button>
      </div>
    </header>
    <div class="immersive-stage-wrap" id="immersiveStageWrap" tabindex="-1">
      <div class="immersive-stage" id="immersiveStage">
        <img id="immersiveImage" alt="${esc(current?.filename || "")}" draggable="false">
        <div class="immersive-empty" id="immersiveEmpty"><strong>正在载入图片…</strong></div>
        <canvas id="immersiveCanvas" aria-label="沉浸标注画布"></canvas>
      </div>
    </div>
    <footer class="immersive-footer">
      <span>滚轮：等比缩放 · 中键拖动：平移 · 双击：适应窗口</span>
      <span>在图片上拖拽画框，点选框后拖动或调整四角 · 快捷键 A / D 切图，Q / E 切类</span>
    </footer>
  </div>
  <aside class="immersive-side" id="immersiveSide" aria-label="标注进度">${immersiveSideHtml()}</aside>`;
}

function computeImmersiveFit() {
  const wrap = $("immersiveStageWrap");
  const img = $("immersiveImage");
  const current = state.current;
  if (!wrap || !current) return { w: 1, h: 1 };
  let naturalW = Number(current.width) || 0;
  let naturalH = Number(current.height) || 0;
  if (img && img.naturalWidth && img.naturalHeight) {
    naturalW = img.naturalWidth;
    naturalH = img.naturalHeight;
  }
  if (!naturalW || !naturalH) {
    naturalW = 1600;
    naturalH = 900;
  }
  const availableW = Math.max(120, wrap.clientWidth - 56);
  const availableH = Math.max(120, wrap.clientHeight - 56);
  const scale = Math.min(availableW / naturalW, availableH / naturalH);
  return {
    w: Math.max(1, Math.round(naturalW * scale * 100) / 100),
    h: Math.max(1, Math.round(naturalH * scale * 100) / 100),
  };
}

function fitImmersiveStage({ resetZoom = false } = {}) {
  if (!state.immersiveOpen || !state.current) return;
  const fit = computeImmersiveFit();
  state.immersiveBaseW = fit.w;
  state.immersiveBaseH = fit.h;
  if (resetZoom) state.immersiveZoom = 1;
  state.immersiveZoom = clamp(Number(state.immersiveZoom) || 1, 1, 8);
  applyImmersiveZoom();
}

function applyImmersiveZoom() {
  const stage = $("immersiveStage");
  if (!stage || !state.immersiveBaseW || !state.immersiveBaseH) return;
  const zoom = clamp(Number(state.immersiveZoom) || 1, 1, 8);
  state.immersiveZoom = zoom;
  stage.style.width = `${Math.max(1, state.immersiveBaseW * zoom)}px`;
  stage.style.height = `${Math.max(1, state.immersiveBaseH * zoom)}px`;
  const label = $("immersiveZoomLabel");
  if (label) label.textContent = `${Math.round(zoom * 100)}%`;
  const editor = state.immersiveEditor || state.editor;
  if (editor) editor.syncCanvas();
}

function setImmersiveZoom(nextZoom, clientX = null, clientY = null) {
  if (!state.immersiveOpen) return;
  const stage = $("immersiveStage");
  const wrap = $("immersiveStageWrap");
  if (!stage || !wrap || !state.immersiveBaseW || !state.immersiveBaseH) return;
  const next = clamp(Number(nextZoom) || 1, 1, 8);
  if (Math.abs(next - state.immersiveZoom) < 0.0001) return;
  let focusX = 0.5;
  let focusY = 0.5;
  const oldRect = stage.getBoundingClientRect();
  const hasPointer = Number.isFinite(clientX) && Number.isFinite(clientY);
  if (hasPointer) {
    focusX = clamp((clientX - oldRect.left) / Math.max(1, oldRect.width), 0, 1);
    focusY = clamp((clientY - oldRect.top) / Math.max(1, oldRect.height), 0, 1);
  }
  state.immersiveZoom = next;
  applyImmersiveZoom();
  const newRect = stage.getBoundingClientRect();
  const wrapRect = wrap.getBoundingClientRect();
  const anchorX = hasPointer ? clientX : wrapRect.left + wrapRect.width / 2;
  const anchorY = hasPointer ? clientY : wrapRect.top + wrapRect.height / 2;
  wrap.scrollLeft += newRect.left + focusX * newRect.width - anchorX;
  wrap.scrollTop += newRect.top + focusY * newRect.height - anchorY;
}

function updateImmersiveProgressUI() {
  if (!state.immersiveOpen) return;
  const p = immersiveProgressInfo();
  const set = (id, value) => {
    const el = $(id);
    if (el) el.textContent = String(value);
  };
  set("immAnnotated", p.annotated);
  set("immTotal", p.total);
  set("immConfirmed", Number(p.stats.confirmed) || 0);
  set("immNegative", Number(p.stats.negative) || 0);
  set("immDraft", Number(p.stats.draft) || 0);
  set("immUnlabeled", Number(p.stats.unlabeled) || 0);
  set("immCurrentNo", p.currentNo || "—");
  set("immFilterTotal", p.filterTotal);
  set("immPageNo", p.page);
  set("immPageTotal", p.pages);
  const fill = $("immProgressFill");
  if (fill) fill.style.width = `${p.pct.toFixed(2)}%`;
}

function updateImmersiveMetaUI() {
  if (!state.immersiveOpen || !state.current) return;
  const current = state.current;
  const p = immersiveProgressInfo();
  updateImmersiveProgressUI();
  const boxCount = $("immBoxCount");
  if (boxCount) boxCount.textContent = `${(current.boxes || []).length} 个`;
  const statusSlot = $("immersiveStatusSlot");
  if (statusSlot) statusSlot.innerHTML = statusTag(current);
  const confirmBtn = $("immersiveConfirmBtn");
  if (confirmBtn) {
    const canConfirm = (current.boxes || []).length > 0 && state.classes.length > 0;
    confirmBtn.disabled = !canConfirm;
    confirmBtn.textContent = current.status === "confirmed" ? "更新确认" : "确认标注";
  }
  const negativeBtn = $("immersiveNegativeBtn");
  if (negativeBtn) {
    const isNegative = current.status === "negative";
    negativeBtn.disabled = isNegative;
    negativeBtn.textContent = isNegative ? "已确认无目标" : "确认无目标";
  }
  const prevBtn = $("immersivePrevBtn");
  if (prevBtn) prevBtn.disabled = !p.canPrev;
  const nextBtn = $("immersiveNextBtn");
  if (nextBtn) nextBtn.disabled = !p.canNext;
}

function refreshImmersiveSide() {
  if (!state.immersiveOpen || !state.current) return;
  const side = $("immersiveSide");
  if (!side) return;
  side.innerHTML = immersiveSideHtml();
  updateImmersiveMetaUI();
}

function updateImmersiveFullscreenButton() {
  const button = $("immersiveFullscreenBtn");
  if (!button) return;
  const isFullscreen = Boolean(document.fullscreenElement);
  button.textContent = isFullscreen ? "⤡ 退出全屏" : "⛶ 全屏";
  button.title = isFullscreen ? "退出浏览器全屏" : "切换浏览器全屏";
}

async function toggleImmersiveFullscreen() {
  if (!state.immersiveOpen) return;
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else if (document.documentElement.requestFullscreen) {
      await document.documentElement.requestFullscreen();
    } else {
      showToast("当前浏览器不支持全屏显示");
    }
  } catch (error) {
    showToast("全屏切换失败：" + error.message, "error");
  }
}

async function immersiveStep(delta) {
  if (!state.immersiveOpen) return;
  const data = state.imagesData;
  if (!data?.items?.length || state.currentIndex < 0) return;
  const next = state.currentIndex + delta;
  if (next >= 0 && next < data.items.length) {
    await navigateImage(delta);
    return;
  }
  const page = Math.max(1, Number(data.page) || 1);
  const pages = Math.max(1, Number(data.pages) || 1);
  if (delta > 0 && page < pages) {
    try {
      await leaveCurrentImage();
    } catch (error) {
      return;
    }
    state.page = page + 1;
    await loadLabelListAndSelect({ fallbackIndex: 0 });
  } else if (delta < 0 && page > 1) {
    try {
      await leaveCurrentImage();
    } catch (error) {
      return;
    }
    state.page = page - 1;
    await loadLabelListAndSelect({ fallbackIndex: PAGE_SIZE - 1 });
  } else {
    showToast(delta > 0 ? "已经是最后一张" : "已经是第一张");
  }
}

async function immersiveClick(event) {
  if (!state.immersiveOpen) return;
  const classButton = event.target?.closest?.("[data-immersive-class]");
  if (classButton) {
    selectClassChip(classButton.dataset.immersiveClass);
    return;
  }
  const button = event.target?.closest?.("[data-immersive-action]");
  if (!button) return;
  const action = button.dataset.immersiveAction;
  if (action === "close") {
    closeImmersive();
  } else if (action === "fullscreen") {
    await toggleImmersiveFullscreen();
  } else if (action === "zoom-in") {
    setImmersiveZoom(state.immersiveZoom * 1.25);
  } else if (action === "zoom-out") {
    setImmersiveZoom(state.immersiveZoom / 1.25);
  } else if (action === "zoom-fit") {
    fitImmersiveStage({ resetZoom: true });
    const wrap = $("immersiveStageWrap");
    if (wrap) {
      wrap.scrollLeft = 0;
      wrap.scrollTop = 0;
    }
  } else if (action === "prev") {
    await immersiveStep(-1);
  } else if (action === "next") {
    await immersiveStep(1);
  } else if (action === "confirm") {
    await commitCurrent("confirm");
  } else if (action === "negative") {
    await commitCurrent("negative");
  } else if (action === "undo") {
    if (!state.editor || !state.editor.undo()) showToast("当前图片没有可撤回的操作");
  }
}

function immersiveWheel(event) {
  if (!state.immersiveOpen) return;
  const wrap = event.target?.closest?.("#immersiveStageWrap");
  if (!wrap) return;
  event.preventDefault();
  const factor = Math.exp(-event.deltaY * 0.0015);
  setImmersiveZoom(state.immersiveZoom * factor, event.clientX, event.clientY);
}

function immersiveDblClick(event) {
  if (!state.immersiveOpen) return;
  if (!event.target?.closest?.("#immersiveStageWrap")) return;
  event.preventDefault();
  fitImmersiveStage({ resetZoom: true });
  const wrap = $("immersiveStageWrap");
  if (wrap) {
    wrap.scrollLeft = 0;
    wrap.scrollTop = 0;
  }
}

function immersivePanStart(event) {
  if (!state.immersiveOpen || event.button !== 1) return;
  const wrap = event.target?.closest?.("#immersiveStageWrap");
  if (!wrap) return;
  event.preventDefault();
  state.immersivePan = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, left: wrap.scrollLeft, top: wrap.scrollTop };
  wrap.classList.add("panning");
  try {
    wrap.setPointerCapture(event.pointerId);
  } catch (error) {
    // Pointer capture is optional; dragging still works while the pointer stays over the wrap.
  }
}

function immersivePanMove(event) {
  const pan = state.immersivePan;
  if (!pan || event.pointerId !== pan.pointerId) return;
  const wrap = $("immersiveStageWrap");
  if (!wrap) return;
  wrap.scrollLeft = pan.left - (event.clientX - pan.x);
  wrap.scrollTop = pan.top - (event.clientY - pan.y);
}

function immersivePanEnd(event) {
  const pan = state.immersivePan;
  if (!pan || event.pointerId !== pan.pointerId) return;
  state.immersivePan = null;
  const wrap = $("immersiveStageWrap");
  if (wrap) {
    wrap.classList.remove("panning");
    try {
      if (wrap.hasPointerCapture(event.pointerId)) wrap.releasePointerCapture(event.pointerId);
    } catch (error) {
      // The browser may have released the capture already.
    }
  }
}

function ensureImmersiveRoot() {
  let root = $("immersiveRoot");
  if (root) return root;
  root = document.createElement("div");
  root.id = "immersiveRoot";
  root.className = "immersive-root";
  root.setAttribute("role", "dialog");
  root.setAttribute("aria-label", "沉浸标注");
  root.tabIndex = -1;
  document.body.appendChild(root);
  root.addEventListener("click", (event) => {
    immersiveClick(event).catch((error) => showToast(error.message, "error"));
  });
  root.addEventListener("wheel", immersiveWheel, { passive: false });
  root.addEventListener("dblclick", immersiveDblClick);
  root.addEventListener("pointerdown", immersivePanStart);
  root.addEventListener("pointermove", immersivePanMove);
  root.addEventListener("pointerup", immersivePanEnd);
  root.addEventListener("pointercancel", immersivePanEnd);
  root.addEventListener("auxclick", (event) => {
    if (event.button === 1) event.preventDefault();
  });
  return root;
}

function mountImmersiveEditor() {
  const image = $("immersiveImage");
  const canvas = $("immersiveCanvas");
  if (!image || !canvas || !state.current) return;
  const editor = new BoxEditor({
    img: image,
    canvas,
    boxes: state.current.boxes || [],
    classes: state.classes,
    activeClassKey: state.activeClassKey,
    onChange: (boxes) => {
      if (!state.current) return;
      state.current.boxes = boxes;
      state.current.box_count = boxes.length;
      refreshInspectorAndMeta();
      markDirty();
    },
    onSelect: () => {
      refreshInspectorAndMeta();
    },
    onMessage: (message) => showToast(message),
    onError: () => {
      const wrap = $("immersiveStageWrap");
      if (wrap) wrap.classList.remove("ready");
    },
    onReady: () => {
      if (!state.immersiveOpen || !state.current) return;
      const img = $("immersiveImage");
      const { width, height } = state.current;
      if (img?.naturalWidth && img?.naturalHeight && width && height) {
        const expected = width / height;
        const actual = img.naturalWidth / img.naturalHeight;
        if (Math.abs(expected - actual) > 0.002) fitImmersiveStage();
      }
    },
  });
  state.immersiveEditor = editor;
  state.editor = editor;
  image.src = imageFileUrl(state.current.id);
  canvas.style.pointerEvents = state.classDeleteMode ? "none" : "";
}

function renderImmersiveOverlay() {
  if (!state.immersiveOpen || !state.current) return;
  const root = ensureImmersiveRoot();
  const current = state.current;
  const sameImage = state.immersiveImageId === current.id;
  let savedScroll = null;
  if (sameImage) {
    const oldWrap = $("immersiveStageWrap");
    if (oldWrap) savedScroll = { left: oldWrap.scrollLeft, top: oldWrap.scrollTop };
  } else {
    state.immersiveZoom = 1;
  }
  state.immersiveImageId = current.id;
  root.innerHTML = immersiveOverlayHtml();
  const fit = computeImmersiveFit();
  state.immersiveBaseW = fit.w;
  state.immersiveBaseH = fit.h;
  applyImmersiveZoom();
  mountImmersiveEditor();
  updateImmersiveFullscreenButton();
  updateImmersiveProgressUI();
  if (sameImage && savedScroll) {
    requestAnimationFrame(() => {
      const wrap = $("immersiveStageWrap");
      if (wrap && state.immersiveOpen && state.immersiveImageId === current.id) {
        wrap.scrollLeft = savedScroll.left;
        wrap.scrollTop = savedScroll.top;
      }
    });
  }
}

function dismissImmersiveDom() {
  const root = $("immersiveRoot");
  if (root) root.remove();
  document.body.classList.remove("immersive-active");
  state.immersiveOpen = false;
  state.immersiveImageId = null;
  state.immersiveZoom = 1;
  state.immersiveBaseW = 0;
  state.immersiveBaseH = 0;
  state.immersivePan = null;
}

function openImmersive() {
  if (!state.current) {
    showToast("请先选择一张图片");
    return;
  }
  if (state.immersiveOpen) return;
  if (state.classDeleteMode) {
    state.classDeleteMode = false;
    state.classDeleteSelected = new Set();
  }
  state.immersiveOpen = true;
  state.immersiveImageId = null;
  state.immersiveZoom = 1;
  state.immersiveBaseW = 0;
  state.immersiveBaseH = 0;
  state.immersivePan = null;
  document.body.classList.add("immersive-active");
  ensureImmersiveRoot();
  renderCurrentLabelView();
  requestAnimationFrame(() => {
    if (!state.immersiveOpen) return;
    const root = $("immersiveRoot");
    if (root) root.focus({ preventScroll: true });
  });
}

function closeImmersive({ restoreLabel = true } = {}) {
  if (!state.immersiveOpen) return;
  if (document.fullscreenElement === document.documentElement) {
    document.exitFullscreen().catch(() => {});
  }
  dismissImmersiveDom();
  disposeEditor();
  state.editor = null;
  if (restoreLabel && (state.view === "label" || state.view === "review")) renderCurrentLabelView();
}

function refreshInspectorAndMeta() {
  const current = state.current;
  if (!current) return;
  const inspector = $("inspector");
  if (inspector) inspector.innerHTML = inspectorHtml();
  const badge = $("editorStatusBadge");
  if (badge) badge.innerHTML = statusTag(current);
  const item = state.imagesData?.items?.find((row) => row.id === current.id);
  if (item) {
    item.status = current.status;
    item.source = current.source;
    item.review_flag = current.review_flag;
    item.box_count = current.box_count;
    item.min_score = current.min_score;
    item.model_id = current.model_id;
    const btn = $(`imageItem_${current.id}`);
    if (btn) {
      const dot = btn.querySelector(".thumb-status");
      if (dot) dot.className = `thumb-status ${current.status}`;
      const meta = btn.querySelector(".image-meta span");
      if (meta) meta.textContent = statusText(current);
    }
  }
  updateImmersiveMetaUI();
}

function setSaveState(saveState) {
  const dot = $("saveDot");
  const text = $("saveStateText");
  if (!dot || !text) return;
  const map = {
    saved: ["saved", "已保存 · 自动保存已开启"],
    dirty: ["dirty", "有未保存修改…"],
    saving: ["saving", "保存中…"],
    error: ["dirty", "保存失败，请重试"],
    "": ["saved", "等待图片"],
  };
  const [cls, label] = map[saveState] || map.saved;
  dot.className = `save-dot ${cls}`;
  text.textContent = label;
}

function markDirty() {
  state.dirty = true;
  setSaveState("dirty");
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => {
    state.saveTimer = null;
    flushDraft().catch(() => {});
  }, 700);
}

async function flushDraft() {
  if (state.saving) {
    try {
      await state.saving;
    } catch (error) {
      // The draft remains dirty below.
    }
  }
  if (!state.dirty || !state.current) return;
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  const imageId = state.current.id;
  const boxes = clone((state.editor ? state.editor.boxes : state.current.boxes) || []).map(cleanBox);
  state.dirty = false;
  setSaveState("saving");
  const promise = pj(`/images/${imageId}/labels`, { method: "PUT", body: { boxes, action: "save" } });
  state.saving = promise;
  try {
    const res = await promise;
    if (state.current && state.current.id === imageId) {
      Object.assign(state.current, {
        status: res.image.status,
        source: res.image.source,
        review_flag: res.image.review_flag,
        model_id: res.image.model_id,
        updated_at: res.image.updated_at,
        min_score: res.image.min_score,
        box_count: res.image.box_count,
      });
      state.stats = res.stats;
      updateHeaderStats();
      if (state.current) {
        const item = state.imagesData?.items?.find((row) => row.id === imageId);
        if (item) {
          item.status = state.current.status;
          item.review_flag = state.current.review_flag;
          item.box_count = state.current.box_count;
          item.source = state.current.source;
          item.min_score = state.current.min_score;
        }
      }
      refreshInspectorAndMeta();
    }
    if (!state.dirty) setSaveState("saved");
  } catch (error) {
    if (state.current && state.current.id === imageId) {
      state.dirty = true;
      setSaveState("error");
    }
    showToast("保存失败：" + error.message, "error");
    throw error;
  } finally {
    if (state.saving === promise) state.saving = null;
  }
}

async function selectImage(imageId) {
  if (!state.current || state.current.id !== imageId) {
    try {
      await leaveCurrentImage();
    } catch (error) {
      return;
    }
    try {
      const detail = await pj(`/images/${imageId}`);
      state.current = detail;
      const index = state.imagesData?.items?.findIndex((item) => item.id === imageId) ?? -1;
      state.currentIndex = index;
      state.dirty = false;
      state.saveTimer = null;
      renderCurrentLabelView();
    } catch (error) {
      showToast(error.message, "error");
    }
  }
}

async function navigateImage(delta) {
  if (!state.imagesData?.items?.length || state.currentIndex < 0) return;
  const next = state.currentIndex + delta;
  if (next < 0 || next >= state.imagesData.items.length) {
    showToast(delta > 0 ? "这已经是当前页最后一张" : "这已经是当前页第一张");
    return;
  }
  await selectImage(state.imagesData.items[next].id);
}

async function changeLabelFilter(filter) {
  if (state.filter === filter && state.page === 1) return;
  try {
    await leaveCurrentImage();
  } catch (error) {
    return;
  }
  state.filter = filter;
  state.page = 1;
  await loadLabelListAndSelect({ fallbackIndex: 0 });
}

async function changePage(direction) {
  const data = state.imagesData;
  if (!data) return;
  const next = data.page + direction;
  if (next < 1 || next > data.pages) return;
  try {
    await leaveCurrentImage();
  } catch (error) {
    return;
  }
  state.page = next;
  await loadLabelListAndSelect({ fallbackIndex: 0 });
}

async function commitCurrent(action) {
  if (!state.current) return;
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  const current = state.current;
  const boxes = clone((state.editor ? state.editor.boxes : current.boxes) || []).map(cleanBox);
  if (action === "confirm" && !boxes.length) {
    showToast("还没有标注框。请画框后确认，或使用“确认无目标”。", "error");
    return;
  }
  if (state.saving) {
    try {
      await state.saving;
    } catch (error) {
      // Continue: the explicit action sends the current boxes again.
    }
  }
  try {
    const res = await pj(`/images/${current.id}/labels`, {
      method: "PUT",
      body: { boxes: action === "negative" ? [] : boxes, action },
    });
    state.stats = res.stats;
    state.dirty = false;
    state.saving = null;
    updateHeaderStats();
    await syncQuickExportForCurrent();
    const fallback = state.currentIndex;
    await loadLabelListAndSelect({ keepId: current.id, fallbackIndex: fallback });
    showToast(action === "confirm" ? "已确认，这张图片会进入训练集" : "已确认无目标，作为负样本参与训练", "success");
  } catch (error) {
    showToast(error.message, "error");
  }
}

function selectClassChip(key, rename = false) {
  const cls = classByKey(key);
  if (!cls) return;
  if (rename) {
    renameClassFlow(cls);
    return;
  }
  state.activeClassKey = key;
  if (state.editor) {
    state.editor.setActiveClass(key);
    state.editor.changeSelectedClass(key);
  }
  document.querySelectorAll("#classRow .class-chip[data-class-key]").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.classKey === key);
  });
  refreshImmersiveSide();
}

async function addClassFlow() {
  const values = await openModal({
    title: "添加类别",
    description: state.classes.length ? "新增类别在后续训练时生效。已有模型不会自动认识它。" : "从一个明确的目标类别开始，之后可以继续添加。",
    fields: [{ name: "name", label: "类别名称", placeholder: "例如：车辆", value: "" }],
    submitLabel: "添加类别",
  });
  if (!values) return;
  if (!values.name.trim()) {
    showToast("类别名称不能为空", "error");
    return;
  }
  try {
    const res = await pj("/classes", { method: "POST", body: { name: values.name } });
    state.classes = res.classes;
    const added = res.class || state.classes[state.classes.length - 1];
    state.activeClassKey = added.key;
    renderCurrentViewPreservingData();
    showToast(`已添加类别“${added.name}”`, "success");
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function renameClassFlow(cls) {
  const values = await openModal({
    title: "重命名类别",
    description: "只改变显示名称，不改变类别标识或已有模型。",
    fields: [{ name: "name", label: "类别名称", value: cls.name }],
    submitLabel: "保存名称",
  });
  if (!values) return;
  if (!values.name.trim()) {
    showToast("类别名称不能为空", "error");
    return;
  }
  try {
    const res = await pj(`/classes/${cls.key}`, { method: "PATCH", body: { name: values.name } });
    state.classes = res.classes;
    renderCurrentViewPreservingData();
    showToast("类别名称已更新", "success");
  } catch (error) {
    showToast(error.message, "error");
  }
}

function refreshClassRow() {
  const row = $("classRow");
  if (row) row.innerHTML = classRowHtml();
  const canvas = $("editorCanvas");
  if (canvas) canvas.style.pointerEvents = state.classDeleteMode ? "none" : "";
}

function startClassDeleteMode() {
  if (state.classes.length <= 1) {
    showToast("至少需要保留一个类别；当前只有一个类别，不能批量删除", "error");
    return;
  }
  state.classDeleteMode = true;
  state.classDeleteSelected = new Set();
  refreshClassRow();
  showToast("已进入批量删除模式：点击类别可多选，选好后点“删除所选”");
}

function toggleClassDelete(key) {
  if (!state.classDeleteMode) return;
  if (state.classDeleteSelected.has(key)) state.classDeleteSelected.delete(key);
  else state.classDeleteSelected.add(key);
  refreshClassRow();
}

function cancelClassDeleteMode() {
  state.classDeleteMode = false;
  state.classDeleteSelected = new Set();
  refreshClassRow();
}

async function confirmClassDelete() {
  const keys = Array.from(state.classDeleteSelected || []);
  if (!keys.length) {
    showToast("请先点击选择要删除的类别", "error");
    return;
  }
  if (keys.length >= state.classes.length) {
    showToast("至少需要保留一个类别，请取消选择一个类别", "error");
    return;
  }
  const names = state.classes.filter((cls) => keys.includes(cls.key)).map((cls) => cls.name);
  const ok = await confirmDialog({
    title: `删除 ${keys.length} 个类别及所有相关标注框？`,
    text: `将被删除的类别：${names.join("、")}。\n\n所有图片中属于这些类别的标注框都会被移除；如果某张已确认或草稿图片因此不再有任何框，它会被改回“未标注”。剩余类别保持原顺序并重新连续编号。\n\n删除前会自动把当前类别和全部标注备份到项目 backups 目录。此操作不能用 Ctrl+Z 撤回。`,
    okLabel: "删除所选类别",
    tone: "danger",
  });
  if (!ok) return;
  try {
    const keepId = state.current?.id || null;
    const fallback = state.currentIndex;
    const res = await pj("/classes/batch-delete", { method: "POST", body: { keys } });
    state.classDeleteMode = false;
    state.classDeleteSelected = new Set();
    await refreshProjectState();
    if (!state.activeClassKey || !state.classes.some((cls) => cls.key === state.activeClassKey)) {
      state.activeClassKey = state.classes[0]?.key || null;
    }
    if (state.view === "label" || state.view === "review") {
      await loadLabelListAndSelect({ keepId, fallbackIndex: fallback });
    } else {
      updateHeaderStats();
    }
    const extra = res.images_unlabeled ? `，${res.images_unlabeled} 张图片回到未标注` : "";
    showToast(`已删除 ${res.deleted_classes.length} 个类别，移除 ${res.boxes_removed} 个框${extra}；原数据已备份`, "success");
  } catch (error) {
    showToast(error.message, "error");
  }
}

function renderCurrentViewPreservingData() {
  if (state.view === "label" || state.view === "review") {
    if ((state.stats.total || 0) === 0) {
      $("main").innerHTML = projectEmptyHtml();
      return;
    }
    state.current = state.current ? clone(state.current) : null;
    renderCurrentLabelView();
  } else if (state.view === "export") {
    renderExportView();
  }
}

async function batchAcceptDrafts() {
  const input = $("acceptThreshold");
  const threshold = parseFloat(input?.value);
  if (!Number.isFinite(threshold) || threshold < 0.1 || threshold > 0.99) {
    showToast("请输入 0.1 到 0.99 之间的阈值", "error");
    return;
  }
  const ok = await confirmDialog({
    title: `批量接受置信度 ≥ ${threshold.toFixed(2)} 的草稿？`,
    text: "只会接受所有框都达到阈值的草稿。包含空结果、人工修改过或任一低置信框的图片不会被接受；已确认图片不会受影响。\n\n接受记录会标记为“机器接受”，之后仍可在图片中修改。",
    okLabel: "批量接受",
  });
  if (!ok) return;
  try {
    const res = await pj("/accept", { method: "POST", body: { min_score: threshold } });
    state.stats = res.stats;
    updateHeaderStats();
    showToast(`已接受 ${res.accepted} 张，跳过 ${res.skipped} 张`, "success");
    await loadLabelListAndSelect({ fallbackIndex: 0 });
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const batchSize = 8;
  let imported = 0;
  let duplicate = 0;
  let invalid = 0;
  showToast(`正在导入 ${files.length} 张图片…`);
  for (let i = 0; i < files.length; i += batchSize) {
    const batch = files.slice(i, i + batchSize);
    const form = new FormData();
    batch.forEach((file) => form.append("files", file));
    try {
      const res = await pj("/images/upload", { method: "POST", body: form });
      imported += res.imported || 0;
      duplicate += res.duplicate || 0;
      invalid += res.invalid || 0;
      showToast(`正在导入 ${Math.min(i + batch.length, files.length)} / ${files.length} 张…`);
    } catch (error) {
      showToast(`导入中断：${error.message}。已导入 ${imported} 张。`, "error");
      break;
    }
  }
  $("uploadInput").value = "";
  await refreshProjectState();
  if (imported || duplicate || invalid) showToast(`导入完成：新增 ${imported}，重复跳过 ${duplicate}，无效 ${invalid}`, imported ? "success" : "");
  if (state.view === "label" || state.view === "review") {
    const keepId = state.current?.id || null;
    await loadLabelListAndSelect({ keepId, fallbackIndex: 0 });
  } else if (state.view === "export") {
    renderExportView();
  }
}

async function importImagesFromFolderFlow() {
  const initial = localStorage.getItem("studio.importPath") || "";
  const path = await pickFolderPath("选择要导入的图片文件夹", initial);
  if (!path) return;
  localStorage.setItem("studio.importPath", path);
  try {
    const res = await pj("/import-path", { method: "POST", body: { path } });
    state.jobSeen[res.job_id] = "queued";
    showToast("已选择图片文件夹，导入任务已加入队列");
    nudgePoll();
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function importLocalPathFlow() {
  const values = await openModal({
    title: "从本机文件夹导入",
    description: "填写运行后端的这台电脑上的文件夹路径（或单张图片路径）。后端会复制图片到项目目录，并按内容去重；不会上传到网络。",
    fields: [{ name: "path", label: "文件夹或图片路径", placeholder: "例如 D:\\datasets\\road_images", value: "" }],
    submitLabel: "加入导入队列",
  });
  if (!values) return;
  if (!values.path.trim()) {
    showToast("请填写本机路径", "error");
    return;
  }
  try {
    const res = await pj("/import-path", { method: "POST", body: { path: values.path } });
    state.jobSeen[res.job_id] = "queued";
    showToast("导入任务已加入队列，可在顶部任务条查看进度");
    nudgePoll();
  } catch (error) {
    showToast(error.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Training view
// ---------------------------------------------------------------------------

function loadingViewHtml(text) {
  return `<div class="card card-pad"><div class="empty-state"><div class="empty-symbol spin">◌</div><h3>${esc(text)}</h3></div></div>`;
}

function currentPreset() {
  return (state.meta?.augment_presets || []).find((preset) => preset.id === state.preset) || state.meta?.augment_presets?.[0] || null;
}

function defaultWeightId() {
  return state.meta?.weights?.[0]?.id || "yolo26n.pt";
}

function presetById(presetId) {
  return (state.meta?.augment_presets || []).find((preset) => preset.id === presetId) || null;
}

function defaultAugmentParams(presetId) {
  const preset = presetById(presetId) || currentPreset();
  const result = {};
  (state.meta?.augment_params || []).forEach((spec) => {
    result[spec.key] = Number(preset?.train?.[spec.key] ?? 0);
  });
  return result;
}

function applyAugmentConfig(config) {
  if (!config || !presetById(config.preset)) {
    state.preset = currentPreset()?.id || state.meta?.augment_presets?.[0]?.id || "standard";
    state.augmentParams = defaultAugmentParams(state.preset);
  } else {
    state.preset = config.preset;
    state.augmentParams = { ...defaultAugmentParams(state.preset), ...(config.params || {}) };
  }
  state.augmentSaved = true;
  state.augmentSaving = false;
}

function augmentParamsEqual(a, b) {
  return Object.keys(a || {}).every((key) => Math.abs(Number(a[key]) - Number(b?.[key] ?? NaN)) < 1e-9);
}

function augmentIsCustomized() {
  const preset = currentPreset();
  return Boolean(preset && !augmentParamsEqual(state.augmentParams, preset.train));
}

function augmentLabel() {
  const preset = currentPreset();
  if (!preset) return "标准增强";
  return augmentIsCustomized() ? `自定义 · ${preset.label}` : preset.label;
}

function augmentPayload() {
  return { preset: state.preset, params: { ...state.augmentParams } };
}

function applyQuickExportConfig(config) {
  const cfg = config || {};
  const path = cfg.path || "";
  const format = cfg.format || "txt";
  const same = state.quickExport && state.quickExport.path === path && state.quickExport.format === format;
  state.quickExport = {
    path,
    format,
    enabled: Boolean(path),
    last: same ? state.quickExport.last : null,
    lastError: null,
  };
}

function applyOfflineAugmentConfig(config) {
  const cfg = config || {};
  const presets = state.meta?.offline_augment_presets || [];
  const preset = presets.find((item) => item.id === cfg.preset) || presets[0] || { id: "standard", label: "标准增强", params: {} };
  const copies = clamp(parseInt(cfg.copies, 10) || 1, 1, Number(state.meta?.offline_augment_limits?.max_copies) || 10);
  const defaults = offlineDefaultParams(preset.id);
  state.offlineAugment = {
    path: cfg.path || "",
    copies,
    copies_mode: cfg.copies_mode === "active_categories" ? "active_categories" : "fixed",
    preset: preset.id,
    params: { ...defaults, ...(cfg.params || {}) },
    seed: Number.isFinite(Number(cfg.seed)) ? Number(cfg.seed) : 20261230,
    label: cfg.label || preset.label,
    customized: Boolean(cfg.customized),
    custom_id: cfg.custom_id || null,
    custom_name: cfg.custom_name || "",
    scheme_id: cfg.scheme_id || ((cfg.custom_id ? "custom:" : "builtin:") + (cfg.custom_id || preset.id)),
  };
  state.offlineSaving = false;
  state.offlineSaved = true;
  state.offlineJSONDirty = false;
}

function offlinePresetById(presetId) {
  return (state.meta?.offline_augment_presets || []).find((preset) => preset.id === presetId) || null;
}

function offlineDefaultParams(presetId) {
  const preset = offlinePresetById(presetId);
  const result = {};
  (state.meta?.offline_augment_params || []).forEach((spec) => {
    result[spec.key] = preset?.params?.[spec.key] ?? spec.default ?? 0;
  });
  return result;
}

function offlineParamsEqual(a, b) {
  return (state.meta?.offline_augment_params || []).every((spec) => {
    if (spec.type === "float") return Math.abs(Number(a?.[spec.key]) - Number(b?.[spec.key] ?? NaN)) < 1e-9;
    return a?.[spec.key] === b?.[spec.key];
  });
}

function offlineIsCustomized() {
  const preset = offlinePresetById(state.offlineAugment.preset);
  return Boolean(preset && !offlineParamsEqual(state.offlineAugment.params, preset.params));
}

function offlineLabel() {
  if (state.offlineAugment.custom_id) {
    const scheme = (state.augmentSchemes || []).find((item) => item.id === state.offlineAugment.custom_id);
    return scheme?.name || state.offlineAugment.custom_name || "自定义方案";
  }
  const preset = offlinePresetById(state.offlineAugment.preset);
  if (!preset) return "标准增强";
  return offlineIsCustomized() ? `自定义 · ${preset.label}` : preset.label;
}

function offlineActiveSchemeId() {
  return state.offlineAugment.custom_id ? `custom:${state.offlineAugment.custom_id}` : `builtin:${state.offlineAugment.preset}`;
}

function offlineSchemeSummary(presetId, params) {
  const preset = offlinePresetById(presetId);
  const values = params || {};
  const active = OFFLINE_PROB_ITEMS.filter((item) => Number(values[item.key]) > 1e-9);
  const names = active.length ? active.map((item) => item.label).join(" / ") : "无";
  return `基于 ${preset?.label || "标准增强"} · 非零 ${active.length} 项：${names}`;
}

function offlinePayload() {
  return {
    preset: state.offlineAugment.preset,
    params: { ...(state.offlineAugment.params || {}) },
    copies: Number(state.offlineAugment.copies) || 1,
    copies_mode: state.offlineAugment.copies_mode === "active_categories" ? "active_categories" : "fixed",
    seed: Number(state.offlineAugment.seed) || 20261230,
  };
}

function offlineConfigObject() {
  const payload = offlinePayload();
  return {
    name: offlineLabel(),
    preset: payload.preset,
    copies: payload.copies,
    copies_mode: payload.copies_mode,
    seed: payload.seed,
    params: payload.params,
  };
}

function offlineConfigJson() {
  return JSON.stringify(offlineConfigObject(), null, 2);
}

function syncLocalCustomScheme(cfg) {
  if (!cfg?.custom_id) return;
  const scheme = (state.augmentSchemes || []).find((item) => item.id === cfg.custom_id);
  if (!scheme) return;
  scheme.preset = cfg.preset;
  scheme.params = { ...(cfg.params || {}) };
  if (cfg.custom_name) scheme.name = cfg.custom_name;
}

function syncOfflineJsonFromState() {
  const area = $("offlineCustomJson");
  if (area && !state.offlineJSONDirty) area.value = offlineConfigJson();
}

function formatOfflineValue(spec, value) {
  if (spec.type === "bool") return value ? "开启" : "关闭";
  if (spec.type === "choice") return String(value ?? "");
  if (spec.type === "int") return String(value);
  const decimals = Number(spec.step) >= 1 ? 0 : Number(spec.step) >= 0.05 ? 2 : 3;
  return Number(value).toFixed(decimals) + (spec.suffix || "");
}

function offlineControlHtml(spec) {
  const value = state.offlineAugment.params?.[spec.key] ?? spec.default ?? 0;
  const inputId = `offParam_${spec.key}`;
  if (spec.type === "bool") {
    return `<div class="param-control param-toggle-control">
      <div class="param-head"><label for="${esc(inputId)}">${esc(spec.label)}</label><label class="offline-switch"><input id="${esc(inputId)}" type="checkbox" data-offline-param="${esc(spec.key)}" ${value ? "checked" : ""}><span>${value ? "开启" : "关闭"}</span></label></div>
      <div class="param-foot"><span class="param-help">${esc(spec.help || "")}</span></div>
    </div>`;
  }
  if (spec.type === "choice") {
    return `<div class="param-control">
      <div class="param-head"><label for="${esc(inputId)}">${esc(spec.label)}</label></div>
      <select class="input offline-choice" id="${esc(inputId)}" data-offline-param="${esc(spec.key)}">${(spec.options || []).map((option) => `<option value="${esc(option.value)}" ${option.value === value ? "selected" : ""}>${esc(option.label)}</option>`).join("")}</select>
      <div class="param-foot"><span class="param-help">${esc(spec.help || "")}</span></div>
    </div>`;
  }
  return `<div class="param-control">
    <div class="param-head">
      <label for="${esc(inputId)}">${esc(spec.label)}</label>
      <output id="offVal_${esc(spec.key)}">${esc(formatOfflineValue(spec, value))}</output>
    </div>
    <input class="param-range" id="${esc(inputId)}" data-offline-param="${esc(spec.key)}" type="range" min="${esc(spec.min)}" max="${esc(spec.max)}" step="${esc(spec.step)}" value="${esc(value)}" aria-label="${esc(spec.label)}">
    <div class="param-foot"><span>${esc(spec.min)}</span><span class="param-help">${esc(spec.help || "")}</span><span>${esc(spec.max)}</span></div>
  </div>`;
}

function offlineControlsHtml(group) {
  const specs = (state.meta?.offline_augment_params || []).filter((spec) => spec.group === group && !OFFLINE_PROB_KEYS.has(spec.key));
  return `<div class="param-grid">${specs.map(offlineControlHtml).join("")}</div>`;
}

function offlineProbabilityBudget() {
  const params = state.offlineAugment.params || {};
  const items = OFFLINE_PROB_ITEMS.map((item) => ({
    ...item,
    value: clamp(Number(params[item.key]) || 0, 0, 1),
  }));
  const allocated = items.reduce((sum, item) => sum + item.value, 0);
  return { items, allocated };
}

function offlineActiveCategories() {
  const params = state.offlineAugment.params || {};
  return OFFLINE_PROB_ITEMS.filter((item) => Number(params[item.key]) > 1e-9);
}

function offlineEffectiveCopies() {
  if (state.offlineAugment.copies_mode === "active_categories") return offlineActiveCategories().length;
  return Math.max(1, Number(state.offlineAugment.copies) || 1);
}

function offlineProbMinPx(width) {
  return Math.max(30, Math.min(46, width * 0.032));
}

function renderOfflineProbabilityBar() {
  const bar = $("offlineProbBar");
  if (!bar) return;
  const budget = offlineProbabilityBudget();
  const items = budget.items;
  const width = Math.max(260, bar.clientWidth || 1000);
  const minPx = offlineProbMinPx(width);
  let x = 0;
  const segments = [];
  const handles = [];
  let cumulative = 0;
  if (budget.allocated <= 1e-9) {
    bar.classList.add("empty");
    bar.innerHTML = '<div class="offline-prob-empty">当前没有启用占比类增强</div>';
    const legendEmpty = $("offlineProbLegend");
    if (legendEmpty) {
      legendEmpty.innerHTML = items.map((item) => `<span class="offline-prob-legend-item"><i style="background:${esc(item.color)}"></i>${esc(item.label)}<b>0%</b></span>`).join("");
    }
    const summaryEmpty = $("offlineProbSummary");
    if (summaryEmpty) summaryEmpty.textContent = "未启用（8 项合计 0%）";
    return;
  }
  bar.classList.remove("empty");
  const free = Math.max(0, width - items.length * minPx);
  items.forEach((item, index) => {
    const segmentWidth = minPx + item.value * free;
    const left = x;
    x += segmentWidth;
    cumulative += item.value;
    const percent = Math.round(item.value * 100);
    segments.push(
      `<div class="offline-prob-seg" data-prob-key="${esc(item.key)}" style="left:${left.toFixed(2)}px;width:${segmentWidth.toFixed(2)}px;background:${esc(item.color)}" title="${esc(item.label)} ${percent}%"><b>${percent}%</b></div>`
    );
    if (index < items.length - 1) {
      const next = items[index + 1];
      handles.push(
        `<button type="button" class="offline-prob-handle" data-offline-prob-handle="${index}" style="left:${x.toFixed(2)}px" role="slider" aria-orientation="horizontal" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(cumulative * 100)}" aria-label="调整${esc(item.label)}与${esc(next.label)}的占比" title="拖动调整${esc(item.label)} ↔ ${esc(next.label)}；方向键每次 1%"><i></i></button>`
      );
    }
  });
  bar.innerHTML = segments.join("") + handles.join("");
  const legend = $("offlineProbLegend");
  if (legend) {
    legend.innerHTML = items
      .map(
        (item) =>
          `<span class="offline-prob-legend-item"><i style="background:${esc(item.color)}"></i>${esc(item.label)}<b>${Math.round(item.value * 100)}%</b></span>`
      )
      .join("");
  }
  const summary = $("offlineProbSummary");
  if (summary) {
    summary.textContent = `合计 ${Math.round(budget.allocated * 100)}%`;
  }
}

function offlineApplyProbabilityBoundary(handleIndex, targetCumulative, snap = true) {
  const index = Number(handleIndex);
  if (!Number.isInteger(index) || index < 0 || index >= OFFLINE_PROB_ITEMS.length - 1) return false;
  const params = state.offlineAugment.params || {};
  const leftKey = OFFLINE_PROB_ITEMS[index].key;
  const rightKey = OFFLINE_PROB_ITEMS[index + 1].key;
  const before = OFFLINE_PROB_ITEMS.slice(0, index).reduce((sum, item) => sum + (Number(params[item.key]) || 0), 0);
  const left = Number(params[leftKey]) || 0;
  const right = Number(params[rightKey]) || 0;
  if (offlineProbabilityBudget().allocated <= 1e-9) return false;
  const pairSum = left + right;
  let newLeft = clamp(Number(targetCumulative) - before, 0, pairSum);
  if (snap) newLeft = Math.min(pairSum, Math.max(0, Math.round(newLeft * 100) / 100));
  newLeft = Math.round(newLeft * 1e6) / 1e6;
  const newRight = Math.round(Math.max(0, pairSum - newLeft) * 1e6) / 1e6;
  if (Math.abs(newLeft - left) < 1e-9 && Math.abs(newRight - right) < 1e-9) return false;
  params[leftKey] = newLeft;
  params[rightKey] = newRight;
  state.offlineAugment.params = params;
  return true;
}

function offlineProbabilityPointerMove(event) {
  const drag = state.offlineProbDrag;
  if (!drag || event.pointerId !== drag.pointerId) return;
  const rect = drag.bar.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const minPx = offlineProbMinPx(width);
  const free = width - OFFLINE_PROB_ITEMS.length * minPx;
  if (free <= 0) return;
  const x = clamp(event.clientX - rect.left, 0, width);
  const targetCumulative = (x - (drag.index + 1) * minPx) / free;
  if (offlineApplyProbabilityBoundary(drag.index, targetCumulative, true)) {
    state.offlineSaved = false;
    state.offlineJSONDirty = false;
    syncOfflineJsonFromState();
    updateOfflineDerivedUI();
  }
  event.preventDefault();
}

function offlineProbabilityPointerEnd(event) {
  const drag = state.offlineProbDrag;
  if (!drag) return;
  if (event.pointerId !== undefined && event.pointerId !== drag.pointerId) return;
  window.removeEventListener("pointermove", offlineProbabilityPointerMove);
  window.removeEventListener("pointerup", offlineProbabilityPointerEnd);
  window.removeEventListener("pointercancel", offlineProbabilityPointerEnd);
  try {
    drag.bar.releasePointerCapture(drag.pointerId);
  } catch (error) {
    /* pointer capture may already be released */
  }
  drag.bar.classList.remove("dragging");
  state.offlineProbDrag = null;
  scheduleOfflineChange();
}

function offlineProbabilityPointerDown(event) {
  if (event.pointerType === "mouse" && event.button !== 0) return;
  const handle = event.target.closest?.("[data-offline-prob-handle]");
  if (!handle) return;
  const bar = handle.closest("#offlineProbBar");
  if (!bar) return;
  const rect = bar.getBoundingClientRect();
  const minPx = offlineProbMinPx(rect.width);
  const free = rect.width - OFFLINE_PROB_ITEMS.length * minPx;
  if (free <= 0) return;
  event.preventDefault();
  handle.focus({ preventScroll: true });
  state.offlineProbDrag = { bar, index: Number(handle.dataset.offlineProbHandle), pointerId: event.pointerId };
  try {
    bar.setPointerCapture(event.pointerId);
  } catch (error) {
    /* window listeners still work without pointer capture */
  }
  bar.classList.add("dragging");
  window.addEventListener("pointermove", offlineProbabilityPointerMove);
  window.addEventListener("pointerup", offlineProbabilityPointerEnd);
  window.addEventListener("pointercancel", offlineProbabilityPointerEnd);
}

function offlineProbabilityHandleKeydown(event) {
  const handle = event.target.closest?.("[data-offline-prob-handle]");
  if (!handle) return;
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  const index = Number(handle.dataset.offlineProbHandle);
  const { items } = offlineProbabilityBudget();
  const currentCumulative = items.slice(0, index + 1).reduce((sum, item) => sum + item.value, 0);
  let target = currentCumulative;
  if (event.key === "ArrowLeft") target -= 0.01;
  else if (event.key === "ArrowRight") target += 0.01;
  else if (event.key === "Home") target = 0;
  else if (event.key === "End") target = 1;
  if (offlineApplyProbabilityBoundary(index, target, true)) {
    state.offlineSaved = false;
    state.offlineJSONDirty = false;
    syncOfflineJsonFromState();
    updateOfflineDerivedUI();
    scheduleOfflineChange();
  }
  event.preventDefault();
  event.stopPropagation();
}

function offlineSaveStateText() {
  if (state.offlineSaving) return "保存中…";
  if (!state.offlineSaved) return "有未保存修改";
  return state.offlineAugment.custom_id ? "已自动保存到自定义方案" : "已自动保存到项目";
}

function updateOfflineDerivedUI() {
  const badge = $("offlineLabelBadge");
  if (badge) badge.textContent = offlineLabel();
  const save = $("offlineSaveState");
  if (save) {
    save.textContent = offlineSaveStateText();
    save.className = "augment-save-state " + (state.offlineSaving ? "saving" : state.offlineSaved ? "saved" : "dirty");
  }
  (state.meta?.offline_augment_params || []).forEach((spec) => {
    const value = state.offlineAugment.params?.[spec.key] ?? spec.default ?? 0;
    const output = $(`offVal_${spec.key}`);
    if (output) output.textContent = formatOfflineValue(spec, value);
    if (spec.type === "bool") {
      const input = $(`offParam_${spec.key}`);
      if (input) {
        input.checked = Boolean(value);
        const text = input.closest(".offline-switch")?.querySelector("span");
        if (text) text.textContent = input.checked ? "开启" : "关闭";
      }
    }
  });
  renderOfflineProbabilityBar();
}

async function persistOfflineAugmentConfig() {
  if (!state.projectId) return false;
  const pathValue = ($("offlineAugmentPath")?.value || state.offlineAugment.path || "").trim();
  const maxCopies = Number(state.meta?.offline_augment_limits?.max_copies) || 10;
  const copies = clamp(parseInt($("offlineAugmentCopies")?.value || state.offlineAugment.copies || 1, 10) || 1, 1, maxCopies);
  const seedValue = parseInt($("offlineSeed")?.value || state.offlineAugment.seed || 20261230, 10);
  state.offlineAugment.path = pathValue;
  state.offlineAugment.copies = copies;
  state.offlineAugment.seed = Number.isFinite(seedValue) ? seedValue : 20261230;
  if (!pathValue) {
    showToast("请先填写增强后保存路径", "error");
    return false;
  }
  clearTimeout(state.offlineSaveTimer);
  state.offlineSaveTimer = null;
  const seq = (state.offlineSaveSeq || 0) + 1;
  state.offlineSaveSeq = seq;
  state.offlineSaving = true;
  state.offlineSaved = false;
  updateOfflineDerivedUI();
  try {
    const res = await pj("/offline-augment", {
      method: "PUT",
      body: {
        path: pathValue,
        copies: state.offlineAugment.copies,
        copies_mode: state.offlineAugment.copies_mode,
        preset: state.offlineAugment.preset,
        params: { ...state.offlineAugment.params },
        seed: state.offlineAugment.seed,
      },
    });
    if (seq !== state.offlineSaveSeq) return false;
    applyOfflineAugmentConfig(res.offline_augment);
    syncLocalCustomScheme(res.offline_augment);
    syncOfflineJsonFromState();
    updateOfflineDerivedUI();
    return true;
  } catch (error) {
    if (seq === state.offlineSaveSeq) {
      state.offlineSaving = false;
      state.offlineSaved = false;
      updateOfflineDerivedUI();
    }
    showToast("增强方案保存失败：" + error.message, "error");
    return false;
  }
}

function scheduleOfflineChange() {
  state.offlineSaved = false;
  state.offlineJSONDirty = false;
  syncOfflineJsonFromState();
  updateOfflineDerivedUI();
  clearTimeout(state.offlineSaveTimer);
  state.offlineSaveTimer = setTimeout(() => persistOfflineAugmentConfig(), 500);
  clearTimeout(state.offlinePreviewTimer);
  state.offlinePreviewTimer = setTimeout(() => {
    state.offlinePreviewTimer = null;
    loadOfflineAugmentPreview();
  }, 650);
}

function setOfflineParamFromControl(target) {
  const key = target.dataset.offlineParam;
  const spec = (state.meta?.offline_augment_params || []).find((item) => item.key === key);
  if (!spec) return false;
  let value;
  if (spec.type === "bool") value = Boolean(target.checked);
  else if (spec.type === "choice") value = String(target.value);
  else if (spec.type === "int") value = parseInt(target.value, 10);
  else value = Number(target.value);
  state.offlineAugment.params = { ...(state.offlineAugment.params || {}), [key]: value };
  return true;
}

async function selectOfflinePreset(presetId) {
  const preset = offlinePresetById(presetId);
  if (!preset) return;
  state.offlineAugment.preset = preset.id;
  state.offlineAugment.params = offlineDefaultParams(preset.id);
  state.offlineJSONDirty = false;
  updateOfflineDerivedUI();
  const ok = await persistOfflineAugmentConfig();
  if (ok) {
    renderAugmentView();
    await loadOfflineAugmentPreview();
  }
}

async function resetOfflinePreset() {
  await selectOfflinePreset(state.offlineAugment.preset);
    showToast("已恢复当前预设的默认参数", "success");
}

function offlineUniqueSchemeName(baseName) {
  const names = new Set((state.augmentSchemes || []).map((scheme) => scheme.name));
  const base = String(baseName || "我的方案").trim().slice(0, 24) || "我的方案";
  if (!names.has(base)) return base;
  for (let index = 2; index < 100; index++) {
    const candidate = `${base} ${index}`;
    if (!names.has(candidate)) return candidate;
  }
  return base.slice(0, 22);
}

async function selectAugmentScheme(schemeId) {
  if (!state.projectId || !schemeId) return;
  clearTimeout(state.offlineSaveTimer);
  state.offlineSaveTimer = null;
  clearTimeout(state.offlinePreviewTimer);
  state.offlinePreviewTimer = null;
  if (!state.offlineSaved) {
    const saved = await persistOfflineAugmentConfig();
    if (!saved) return;
  }
  if (schemeId === offlineActiveSchemeId()) return;
  try {
    const res = await pj("/augment-schemes/select", { method: "POST", body: { scheme_id: schemeId } });
    state.augmentSchemes = res.augment_schemes || [];
    applyOfflineAugmentConfig(res.offline_augment);
    renderAugmentView();
    await loadOfflineAugmentPreview();
    showToast(`已切换到方案：${offlineLabel()}`, "success");
  } catch (error) {
    showToast("切换增强方案失败：" + error.message, "error");
  }
}

async function saveCustomSchemeFlow() {
  if (!state.projectId) return;
  if (!state.offlineSaved) {
    const saved = await persistOfflineAugmentConfig();
    if (!saved) return;
  }
  const suggestion = offlineUniqueSchemeName(
    state.offlineAugment.custom_id ? offlineLabel() + " 副本" : "我的方案"
  );
  const values = await openModal({
    title: "保存为自定义增强方案",
    description: "会把当前选中的 24 项参数保存成一张方案卡片。之后训练和导出都可以直接点这张卡片使用它。",
    fields: [
      {
        name: "name",
        label: "方案名称",
        value: suggestion,
        placeholder: "例如：SOP_强旋转_左右翻转",
        hint: "最多 30 个字符；同一项目内名称不能重复。",
      },
    ],
    submitLabel: "保存方案",
  });
  if (!values) return;
  const name = String(values.name || "").trim();
  if (!name) {
    showToast("请给自定义方案命名", "error");
    return;
  }
  try {
    const res = await pj("/augment-schemes", {
      method: "POST",
      body: {
        name,
        preset: state.offlineAugment.preset,
        params: { ...state.offlineAugment.params },
        copies: state.offlineAugment.copies,
        seed: state.offlineAugment.seed,
      },
    });
    state.augmentSchemes = res.augment_schemes || [];
    applyOfflineAugmentConfig(res.offline_augment);
    renderAugmentView();
    await loadOfflineAugmentPreview();
    showToast(`已保存自定义方案：${name}`, "success");
  } catch (error) {
    showToast("保存自定义方案失败：" + error.message, "error");
  }
}

async function renameCustomSchemeFlow() {
  if (!state.offlineAugment.custom_id) return;
  const values = await openModal({
    title: "重命名自定义增强方案",
    fields: [{ name: "name", label: "方案名称", value: offlineLabel(), hint: "最多 30 个字符；不会修改参数。" }],
    submitLabel: "重命名",
  });
  if (!values) return;
  const name = String(values.name || "").trim();
  if (!name) {
    showToast("请填写方案名称", "error");
    return;
  }
  try {
    const res = await pj(`/augment-schemes/${encodeURIComponent(state.offlineAugment.custom_id)}`, {
      method: "PUT",
      body: { name },
    });
    state.augmentSchemes = res.augment_schemes || [];
    applyOfflineAugmentConfig(res.offline_augment);
    renderAugmentView();
    await loadOfflineAugmentPreview();
    showToast(`方案已重命名为：${name}`, "success");
  } catch (error) {
    showToast("重命名失败：" + error.message, "error");
  }
}

async function deleteCustomSchemeFlow() {
  if (!state.offlineAugment.custom_id) return;
  const name = offlineLabel();
  const ok = await confirmDialog({
    title: `删除自定义方案“${name}”？`,
    text: "只会删除这张自定义方案卡片，不会删除项目图片、标注、已保存的其他方案，也不会删除已经导出的增强文件。当前会切回基础预设的默认参数。",
    okLabel: "删除方案",
    tone: "danger",
  });
  if (!ok) return;
  try {
    const res = await pj(`/augment-schemes/${encodeURIComponent(state.offlineAugment.custom_id)}`, { method: "DELETE" });
    state.augmentSchemes = res.augment_schemes || [];
    applyOfflineAugmentConfig(res.offline_augment);
    renderAugmentView();
    await loadOfflineAugmentPreview();
    showToast(`已删除自定义方案：${name}`, "success");
  } catch (error) {
    showToast("删除方案失败：" + error.message, "error");
  }
}

async function applyOfflineCustomParameters() {
  const area = $("offlineCustomJson");
  if (!area) return;
  let data;
  try {
    data = JSON.parse(area.value);
  } catch (error) {
    showToast("自定义参数 JSON 格式错误：" + error.message, "error");
    return;
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    showToast("自定义参数需是一个 JSON 对象", "error");
    return;
  }
  let preset = state.offlineAugment.preset;
  let copies = state.offlineAugment.copies;
  let copiesMode = state.offlineAugment.copies_mode;
  let seed = state.offlineAugment.seed;
  let overrides = data;
  if (["params", "preset", "copies", "copies_mode", "seed"].some((key) => Object.prototype.hasOwnProperty.call(data, key))) {
    if (data.preset !== undefined) preset = String(data.preset);
    if (data.copies !== undefined) copies = data.copies;
    if (data.copies_mode !== undefined) copiesMode = String(data.copies_mode);
    if (data.seed !== undefined) seed = data.seed;
    overrides = data.params ?? {};
    if (!overrides || typeof overrides !== "object" || Array.isArray(overrides)) {
      showToast("params 需是一个 JSON 对象", "error");
      return;
    }
  }
  const known = new Set((state.meta?.offline_augment_params || []).map((spec) => spec.key));
  const unknown = Object.keys(overrides).filter((key) => !known.has(key));
  if (unknown.length) {
    showToast(`未知的增强参数：${unknown.join("、")}`, "error");
    return;
  }
  const pathValue = ($("offlineAugmentPath")?.value || state.offlineAugment.path || "").trim();
  if (!pathValue) {
    showToast("请先填写增强后保存路径", "error");
    return;
  }
  clearTimeout(state.offlineSaveTimer);
  state.offlineSaveTimer = null;
  clearTimeout(state.offlinePreviewTimer);
  state.offlinePreviewTimer = null;
  state.offlineSaveSeq = (state.offlineSaveSeq || 0) + 1;
  state.offlineSaving = true;
  state.offlineSaved = false;
  updateOfflineDerivedUI();
  try {
    const res = await pj("/offline-augment", {
      method: "PUT",
      body: { path: pathValue, preset, copies, copies_mode: copiesMode, seed, params: overrides },
    });
    applyOfflineAugmentConfig(res.offline_augment);
    syncLocalCustomScheme(res.offline_augment);
    state.offlineJSONDirty = false;
    renderAugmentView();
    await loadOfflineAugmentPreview();
    showToast("已应用自定义增强参数并保存到项目", "success");
  } catch (error) {
    state.offlineSaving = false;
    updateOfflineDerivedUI();
    showToast("自定义参数应用失败：" + error.message, "error");
  }
}

async function copyOfflineParametersJson() {
  const area = $("offlineCustomJson");
  const text = (area?.value || offlineConfigJson()).trim();
  try {
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object") throw new Error("不是 JSON 对象");
    await navigator.clipboard.writeText(text);
    showToast("自定义参数 JSON 已复制，可以直接发给我", "success");
  } catch (error) {
    showToast("请先修正自定义参数 JSON 格式，再复制", "error");
  }
}

async function pickOfflineAugmentFolder() {
  const path = await pickFolderPath("选择增强数据集保存文件夹", state.offlineAugment.path);
  if (!path) return;
  const input = $("offlineAugmentPath");
  if (input) input.value = path;
  state.offlineAugment.path = path;
  if (await persistOfflineAugmentConfig()) showToast("增强后保存路径已更新", "success");
}

async function openOfflineAugmentFolder() {
  const pathValue = ($("offlineAugmentPath")?.value || state.offlineAugment.path || "").trim();
  if (!pathValue) {
    showToast("请先填写增强后保存路径", "error");
    return;
  }
  await openFolderPath(pathValue);
}

async function startOfflineAugmentFlow() {
  if (!(await persistOfflineAugmentConfig())) return;
  const button = document.querySelector('[data-action="start-offline-augment"]');
  if (button) button.disabled = true;
  try {
    const res = await pj("/offline-augment/run", {
      method: "POST",
      body: offlinePayload(),
    });
    state.offlineResult = null;
    state.jobSeen[res.job_id] = "queued";
    const copies = Number(res.effective_copies ?? res.copies) || 0;
    const total = Number(res.source_images) * (copies + 1);
    showToast(`已加入增强导出：${res.source_images} 张原图，每张增强 ${copies} 份，预计输出 ${total} 张图片和标签`, "success");
    nudgePoll();
  } catch (error) {
    showToast(error.message, "error");
    if (button) button.disabled = false;
  }
}

async function copyOfflineResultPath() {
  const value = state.offlineResult?.output_dir;
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    showToast("增强输出路径已复制", "success");
  } catch (error) {
    showToast("浏览器不允许自动复制，请手动选中路径复制", "error");
  }
}

function quickExportBarInnerHtml() {
  const q = state.quickExport || { path: "", format: "txt", last: null, lastError: null };
  const formats = state.meta?.export_formats || [
    { id: "txt", label: "TXT · YOLO" },
    { id: "xml", label: "XML · Pascal VOC" },
    { id: "json", label: "JSON · COCO" },
  ];
  let statusClass = "";
  let status = "未选择文件夹";
  if (q.path) {
    if (q.lastError) {
      statusClass = "error";
      status = "写入失败：" + q.lastError;
    } else if (q.last?.written) {
      statusClass = "saved";
      status = `已写入 ${q.last.filename} · ${fmtClock(q.last.updated_at)}`;
    } else if (q.last?.skipped) {
      status = "当前图片未标注，已跳过写入";
    } else {
      status = "已开启 · 切换图片时自动保存";
    }
  }
  return `<span class="quick-export-label">${icon("folder")} 自动保存</span>
    <input class="quick-path" id="quickExportPath" readonly value="${esc(q.path)}" placeholder="选择导出文件夹，标注下一张时自动保存" title="${esc(q.path)}" aria-label="自动保存文件夹">
    <button type="button" class="icon-btn" data-action="pick-quick-folder" title="选择自动保存文件夹" aria-label="选择自动保存文件夹">${icon("folder")}</button>
    <button type="button" class="icon-btn" data-action="open-quick-folder" title="在文件管理器中打开" aria-label="打开自动保存文件夹" ${q.path ? "" : "disabled"}>${icon("folderOpen")}</button>
    <select class="quick-format" id="quickExportFormat" title="自动保存的文件类型" aria-label="自动保存类型">${formats
      .map((item) => `<option value="${esc(item.id)}" ${q.format === item.id ? "selected" : ""}>${esc(item.id === "txt" ? "TXT" : item.id === "xml" ? "XML" : "JSON")}</option>`)
      .join("")}</select>
    ${q.path ? `<button type="button" class="quick-clear" data-action="clear-quick-export" title="关闭自动保存到文件夹" aria-label="关闭自动保存">×</button>` : ""}
    <span class="quick-status ${statusClass}" id="quickExportStatus" title="${esc(q.path || "")}">${esc(status)}</span>`;
}

function refreshQuickExportBar() {
  const bar = $("quickExportBar");
  if (bar) bar.innerHTML = quickExportBarInnerHtml();
}

async function saveQuickExportConfig(patch) {
  const previous = state.quickExport || { path: "", format: "txt", last: null };
  const next = { path: previous.path || "", format: previous.format || "txt", ...patch };
  try {
    const res = await pj("/quick-export", {
      method: "PUT",
      body: { path: next.path, format: next.format },
    });
    const cfg = res.quick_export || {};
    const same = previous.path === cfg.path && previous.format === cfg.format;
    state.quickExport = {
      path: cfg.path || "",
      format: cfg.format || "txt",
      enabled: Boolean(cfg.path),
      last: same ? previous.last : null,
      lastError: null,
    };
    refreshQuickExportBar();
    return true;
  } catch (error) {
    showToast(error.message, "error");
    return false;
  }
}

async function pickFolderPath(title, initialPath = "") {
  if (state.pickingFolder) {
    showToast("文件夹选择窗口已经打开，请先完成或取消它");
    return null;
  }
  state.pickingFolder = true;
  try {
    const res = await rawApi("/system/select-folder", {
      method: "POST",
      body: { title, initial_path: initialPath || "" },
    });
    return res.path || null;
  } catch (error) {
    showToast(error.message, "error");
    return null;
  } finally {
    state.pickingFolder = false;
  }
}

async function pickFilePath(title, initialPath = "", extensions = [".pt"]) {
  if (state.pickingFolder) {
    showToast("文件选择窗口已经打开，请先完成或取消它");
    return null;
  }
  state.pickingFolder = true;
  try {
    const res = await rawApi("/system/select-file", {
      method: "POST",
      body: { title, initial_path: initialPath || "", extensions },
    });
    return res.path || null;
  } catch (error) {
    showToast(error.message, "error");
    return null;
  } finally {
    state.pickingFolder = false;
  }
}

async function openFolderPath(path) {
  if (!path) {
    showToast("还没有选择文件夹", "error");
    return;
  }
  try {
    await rawApi("/system/open-folder", { method: "POST", body: { path } });
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function pickQuickFolder() {
  const path = await pickFolderPath("选择自动保存文件夹", state.quickExport.path);
  if (!path) return;
  const ok = await saveQuickExportConfig({ path });
  if (ok) showToast("已开启：切换下一张时自动保存到所选文件夹（同名文件会更新）", "success");
}

async function clearQuickExport() {
  const ok = await saveQuickExportConfig({ path: "" });
  if (ok) showToast("已关闭自动保存到文件夹");
}

async function syncQuickExportForCurrent() {
  if (!state.quickExport?.path || !state.current || !state.projectId) return null;
  const projectId = state.projectId;
  const imageId = state.current.id;
  try {
    const res = await pj("/quick-export/sync", {
      method: "POST",
      body: { image_id: imageId },
    });
    if (projectId !== state.projectId) return res;
    if (res.enabled) {
      state.quickExport.last = res;
      state.quickExport.lastError = null;
      refreshQuickExportBar();
    }
    return res;
  } catch (error) {
    if (projectId === state.projectId) {
      state.quickExport.lastError = error.message;
      refreshQuickExportBar();
      showToast("自动保存到文件夹失败：" + error.message, "error");
    }
    return null;
  }
}

async function leaveCurrentImage() {
  await flushDraft();
  await syncQuickExportForCurrent();
}

function syncTrainFormFromDom() {
  const epochs = $("trainEpochs");
  const imgsz = $("trainImgsz");
  const batch = $("trainBatch");
  const base = $("trainBase");
  const modelName = $("trainModelName");
  if (epochs) state.trainForm.epochs = Number(epochs.value) || state.trainForm.epochs;
  if (imgsz) state.trainForm.imgsz = Number(imgsz.value) || state.trainForm.imgsz;
  if (batch) state.trainForm.batch = Number(batch.value) || state.trainForm.batch;
  if (base) state.trainForm.base_model = base.value || state.trainForm.base_model;
  if (modelName) state.trainForm.model_name = modelName.value;
}

function trainBaseOptions() {
  const options = [];
  (state.meta?.weights || []).forEach((weight) => {
    if (!weight.available) return;
    options.push({
      value: weight.id,
      group: weight.group || "官方预训练权重",
      label: `${weight.label} · ${weight.hint}${weight.downloaded ? "" : " · 首次使用自动下载"}`,
    });
  });
  state.models.forEach((model) => {
    const base = model.config?.base_label || model.config?.base_model || "项目模型";
    options.push({
      value: `model:${model.id}`,
      group: "项目已训练模型（续训）",
      label: `${model.name} · ${base} · mAP50 ${fmtMetric(model.metrics?.mAP50)} · ${model.class_names.join("、")}`,
    });
  });
  return options;
}

function trainBaseSelectHtml(options, selected) {
  const groups = new Map();
  options.forEach((option) => {
    if (!groups.has(option.group)) groups.set(option.group, []);
    groups.get(option.group).push(option);
  });
  return Array.from(groups.entries())
    .map(
      ([group, items]) => `<optgroup label="${esc(group)}">${items
        .map((option) => `<option value="${esc(option.value)}" ${option.value === selected ? "selected" : ""}>${esc(option.label)}</option>`)
        .join("")}</optgroup>`
    )
    .join("");
}

function jobsListHtml(limit = 6) {
  const jobs = (state.jobs?.recent || []).slice(0, limit);
  if (!jobs.length) return `<p class="subtle">还没有任务记录。</p>`;
  return `<div class="jobs-list">${jobs
    .map((job) => {
      const tone = job.status === "succeeded" ? "green" : job.status === "failed" ? "red" : job.status === "running" ? "amber" : "gray";
      return `<div class="job-row">
        <span class="job-kind">${JOB_KIND[job.kind] || job.kind}</span>
        <span class="job-desc">${esc(job.message || JOB_STATUS[job.status] || "")}</span>
        <span class="tag ${tone}">${JOB_STATUS[job.status] || job.status}</span>
        <time>${fmtTime(job.created_at)}</time>
      </div>`;
    })
    .join("")}</div>`;
}

function modelsTableHtml() {
  if (!state.models.length) {
    return `<div class="empty-state" style="min-height:160px"><div class="empty-symbol">◇</div><h3>还没有训练模型</h3><p>完成第一轮训练后，这里会出现验证集指标和“用它预标”的入口。</p></div>`;
  }
  return `<div class="table-wrap"><table class="data-table">
    <thead><tr><th>模型</th><th>验证 mAP50-95</th><th>mAP50</th><th>训练配置</th><th></th></tr></thead>
    <tbody>${state.models
      .map((model) => {
        const m = model.metrics || {};
        const test = m.test && typeof m.test.mAP50 === "number" ? `测试 mAP50 ${fmtMetric(m.test.mAP50)}` : "测试未评估";
        const conf = model.config || {};
        const bar = (value) => `<span class="metric-bar"><i><b style="width:${Math.round((Number(value) || 0) * 100)}%"></b></i>${fmtMetric(value)}</span>`;
        return `<tr>
          <td><div class="model-name">${esc(model.name)}</div><div class="model-time">${fmtTime(model.created_at)} · ${esc(model.snapshot_id || "")}</div></td>
          <td class="num">${bar(m["mAP50-95"])}</td>
          <td class="num">${fmtMetric(m.mAP50)}<div class="subtle">${test}</div></td>
          <td><div style="font-size:11px;font-weight:600">${esc(conf.augment_label || conf.augment_preset || "增强")} · ${conf.epochs || "—"} 轮</div><div class="model-time">${esc(conf.base_label || conf.base_model || "")} · ${conf.imgsz || "—"}px · batch ${conf.batch || "—"}</div></td>
          <td><button type="button" class="btn btn-sm" data-action="use-model" data-model-id="${esc(model.id)}">用它预标 →</button></td>
        </tr>`;
      })
      .join("")}</tbody>
  </table></div>`;
}

function trainViewHtml() {
  const pre = state.preflight || { ok: false, errors: ["正在检查数据…"], warnings: [], counts: {}, confirmed: 0 };
  const counts = pre.counts || {};
  const options = trainBaseOptions();
  const selectedBase = options.some((o) => o.value === state.trainForm.base_model) ? state.trainForm.base_model : (options[0]?.value || "");
  if (selectedBase) state.trainForm.base_model = selectedBase;
  const checkItems = [];
  (pre.errors || []).forEach((text) => checkItems.push(`<div class="check-item error"><span class="check-icon">!</span><span>${esc(text)}</span></div>`));
  (pre.warnings || []).forEach((text) => checkItems.push(`<div class="check-item warn"><span class="check-icon">△</span><span>${esc(text)}</span></div>`));
  if (!(pre.errors || []).length && !(pre.warnings || []).length) {
    checkItems.push(`<div class="check-item"><span class="check-icon">✓</span><span>训练、验证和独立测试集结构完整；增强只作用于训练集。</span></div>`);
  }
  return `<div class="stack">
    <div class="page-lead"><p>先用一小批已确认标注训练模型，再用它预标剩余图片。模型只是预标助手：验证结果不理想时，不要急着全量接受。</p></div>
    <div class="two-col">
      <section class="card card-pad">
        <div class="section-head"><div><h2>训练前检查</h2><p>只统计人工确认过的数据，模型草稿不会偷偷进入训练集。</p></div></div>
        <div class="stat-grid">
          <div class="stat-card"><span>已确认</span><b>${pre.confirmed || 0}</b></div>
          <div class="stat-card green"><span>训练集</span><b>${counts.train || 0}</b></div>
          <div class="stat-card amber"><span>验证集</span><b>${counts.val || 0}</b></div>
          <div class="stat-card"><span>测试集</span><b>${counts.test || 0}</b></div>
        </div>
        <div class="check-list">${checkItems.join("")}</div>
        ${pre.ok ? `<div class="preflight-pass" style="margin-top:14px"><span>✓</span><span>可以开始训练。首次训练会把划分固定下来，后续新增确认图片沿用已有划分。</span></div>` : `<div class="preflight-fail" style="margin-top:14px"><span>!</span><span>请先处理上面的错误。最简单的办法是回到标注工作台，再确认几张包含目标的图片。</span></div>`}
      </section>
      <section class="card card-pad">
      <div class="section-head"><div><h2>训练配置</h2><p>训练使用当前选中的同一套增强方案。不导出时，任务会在项目 runs 目录内部准备增强训练副本使用，不会写入你的导出文件夹。</p></div></div>
        <div class="form-grid">
          <div class="field full"><label for="trainBase">初始权重</label><select class="input" id="trainBase">${trainBaseSelectHtml(options, selectedBase)}</select><small>支持 YOLO26、YOLO11、YOLOv8。未下载的官方权重会在第一次训练时自动下载（需要联网）；续训时类别集合必须保持一致。</small></div>
          <div class="field full"><label for="trainModelName">模型名称（可选）</label><input class="input" id="trainModelName" type="text" maxlength="60" value="${esc(state.trainForm.model_name || "")}" placeholder="例如：路口_车辆_v1。留空时自动命名为“第 N 轮”"><small>名称会显示在模型记录和批量预标的模型列表里，方便区分不同实验。</small></div>
          <div class="field"><label for="trainEpochs">训练轮数</label><input class="input" id="trainEpochs" type="number" min="1" max="200" value="${esc(state.trainForm.epochs)}"></div>
          <div class="field"><label for="trainImgsz">图片尺寸</label><select class="input" id="trainImgsz">${[320, 416, 512, 640, 800].map((v) => `<option value="${v}" ${Number(state.trainForm.imgsz) === v ? "selected" : ""}>${v}px</option>`).join("")}</select></div>
          <div class="field"><label for="trainBatch">Batch size</label><input class="input" id="trainBatch" type="number" min="1" max="64" value="${esc(state.trainForm.batch)}"></div>
          <div class="field"><label>增强方案</label><button type="button" class="btn" data-action="goto-augment" style="justify-content:space-between"><span>${esc(offlineLabel())}</span><span>调整 →</span></button><small>当前方案用于训练时的在线增强：不导出，也会在训练内部按同一方案准备增强数据；验证集和测试集不做增强。</small></div>
        </div>
        <div class="form-actions">
          <div class="hint">训练使用真实数据，增强只改变训练样本的视角与外观。CPU 也可以运行，但会更慢。${state.project?.is_demo ? "<br>演示项目预填 24 轮 / 416px，CPU 约 1 分钟。" : ""}</div>
          <button type="button" class="btn btn-primary" id="startTrainBtn" data-action="start-train" ${pre.ok ? "" : "disabled"}>开始训练</button>
        </div>
      </section>
    </div>
    <section class="card card-pad">
      <div class="section-head"><div><h2>模型记录</h2><p>每一轮保留独立权重、训练快照和验证结果。测试集分数只在训练结束后评估一次。</p></div><span class="side-note">${state.models.length} 个模型</span></div>
      ${modelsTableHtml()}
    </section>
    <section class="card card-pad">
      <div class="section-head"><div><h2>最近任务</h2><p>训练、导入和预标共用一条本地任务队列，避免同时争抢显存。</p></div></div>
      ${jobsListHtml(8)}
    </section>
  </div>`;
}

async function openTrainView({ preserveForm = false } = {}) {
  syncTrainFormFromDom();
  const token = ++state.viewToken;
  const currentView = state.view;
  $("main").innerHTML = loadingViewHtml("正在检查训练数据…");
  try {
    const [preflight, modelsRes] = await Promise.all([pj("/train/preflight"), pj("/models")]);
    if (token !== state.viewToken || currentView !== state.view) return;
    state.preflight = preflight;
    state.models = modelsRes.models;
    state.externalModels = modelsRes.external_models || [];
    $("main").innerHTML = trainViewHtml();
    updateHeaderStats();
  } catch (error) {
    if (token !== state.viewToken) return;
    showToast(error.message, "error");
    $("main").innerHTML = `<div class="card card-pad"><div class="empty-state"><div class="empty-symbol">!</div><h3>训练前检查失败</h3><p>${esc(error.message)}</p></div></div>`;
  }
}

async function startTrainingFlow() {
  syncTrainFormFromDom();
  const form = state.trainForm;
  if (!form.base_model) {
    showToast("请选择初始权重", "error");
    return;
  }
  if (!Number.isInteger(Number(form.epochs)) || form.epochs < 1 || form.epochs > 200) {
    showToast("训练轮数需为 1–200 的整数", "error");
    return;
  }
  try {
    const button = $("startTrainBtn");
    if (button) button.disabled = true;
    if (!(await persistOfflineAugmentConfig())) {
      if (button) button.disabled = false;
      return;
    }
    const res = await pj("/train", {
      method: "POST",
      body: {
        epochs: Number(form.epochs),
        imgsz: Number(form.imgsz),
        batch: Number(form.batch),
        base_model: form.base_model,
        augment_preset: state.offlineAugment.preset,
        augment_params: { ...state.offlineAugment.params },
        augment_copies: state.offlineAugment.copies,
        augment_copies_mode: state.offlineAugment.copies_mode,
        augment_seed: state.offlineAugment.seed,
        augment_scheme_name: offlineLabel(),
        model_name: (form.model_name || "").trim(),
      },
    });
    state.trainForm.model_name = "";
    const modelNameInput = $("trainModelName");
    if (modelNameInput) modelNameInput.value = "";
    state.jobSeen[res.job_id] = "queued";
    showToast("训练任务已加入队列。当前页面会通过任务条显示进度。", "success");
    nudgePoll();
  } catch (error) {
    showToast(error.message, "error");
    const button = $("startTrainBtn");
    if (button) button.disabled = !(state.preflight && state.preflight.ok);
  }
}

// ---------------------------------------------------------------------------
// Augment view
// ---------------------------------------------------------------------------

function paramDecimals(spec) {
  if (Number(spec.step) >= 1) return 0;
  if (Number(spec.step) >= 0.05) return 2;
  return 3;
}

function formatAugmentValue(key, value) {
  const spec = (state.meta?.augment_params || []).find((item) => item.key === key);
  if (!spec) return String(value);
  return Number(value).toFixed(paramDecimals(spec)) + (key === "degrees" ? "°" : "");
}

function augmentControlHtml(spec) {
  const value = Number(state.augmentParams[spec.key] ?? spec.min ?? 0);
  return `<div class="param-control">
    <div class="param-head">
      <label for="aug_${esc(spec.key)}">${esc(spec.label)}</label>
      <output for="aug_${esc(spec.key)}" id="augValue_${esc(spec.key)}">${esc(formatAugmentValue(spec.key, value))}</output>
    </div>
    <input class="param-range" id="aug_${esc(spec.key)}" data-aug-param="${esc(spec.key)}" type="range" min="${esc(spec.min)}" max="${esc(spec.max)}" step="${esc(spec.step)}" value="${esc(value)}" aria-label="${esc(spec.label)}">
    <div class="param-foot"><span>${esc(spec.min)}</span><span>${esc(spec.help)}</span><span>${esc(spec.max)}</span></div>
  </div>`;
}

function augmentControlsHtml() {
  return `<div class="param-grid">${(state.meta?.augment_params || []).map(augmentControlHtml).join("")}</div>`;
}

function augmentSaveStateText() {
  if (state.augmentSaving) return "保存中…";
  return state.augmentSaved ? "已自动保存到项目" : "有未保存修改";
}

function updateAugmentSaveState() {
  const save = $("augmentSaveState");
  if (!save) return;
  save.textContent = augmentSaveStateText();
  save.className = "augment-save-state " + (state.augmentSaving ? "saving" : state.augmentSaved ? "saved" : "dirty");
}

function updateAugmentDerivedUI() {
  const badge = $("augmentLabelBadge");
  if (badge) badge.textContent = augmentLabel();
  updateAugmentSaveState();
  (state.meta?.augment_params || []).forEach((spec) => {
    const output = $(`augValue_${spec.key}`);
    if (output) output.textContent = formatAugmentValue(spec.key, state.augmentParams[spec.key]);
  });
}

async function persistAugmentConfig() {
  if (!state.projectId) return;
  clearTimeout(state.augmentSaveTimer);
  state.augmentSaveTimer = null;
  const seq = (state.augmentSaveSeq || 0) + 1;
  state.augmentSaveSeq = seq;
  const sent = augmentPayload();
  const signature = JSON.stringify(sent);
  state.augmentSaving = true;
  state.augmentSaved = false;
  updateAugmentSaveState();
  try {
    const res = await pj("/augment", { method: "PUT", body: sent });
    if (seq !== state.augmentSaveSeq) return;
    state.augmentSaving = false;
    state.augmentSaved = JSON.stringify(augmentPayload()) === signature;
    updateAugmentDerivedUI();
    return res.augment;
  } catch (error) {
    if (seq === state.augmentSaveSeq) {
      state.augmentSaving = false;
      state.augmentSaved = false;
      updateAugmentSaveState();
    }
    showToast("增强方案保存失败：" + error.message, "error");
  }
}

async function flushAugmentConfig() {
  clearTimeout(state.augmentSaveTimer);
  state.augmentSaveTimer = null;
  if (!state.augmentSaved) await persistAugmentConfig();
}

function scheduleAugmentChange() {
  state.augmentSaved = false;
  updateAugmentSaveState();
  clearTimeout(state.augmentSaveTimer);
  state.augmentSaveTimer = setTimeout(() => persistAugmentConfig(), 450);
  clearTimeout(state.augmentPreviewTimer);
  state.augmentPreviewTimer = setTimeout(() => {
    state.augmentPreviewTimer = null;
    loadAugmentPreview();
  }, 500);
}

function augmentPreviewHtml() {
  if (state.preview.loading) {
    return `<div class="preview-grid">${[0, 1, 2].map(() => `<div class="preview-card"><div class="skeleton" style="height:150px"></div><div class="preview-label"><span class="skeleton" style="display:block;height:12px;width:68%"></span></div></div>`).join("")}</div>`;
  }
  if (state.preview.error) {
    return `<div class="empty-state" style="min-height:170px"><div class="empty-symbol">!</div><h3>预览生成失败</h3><p>${esc(state.preview.error)}</p></div>`;
  }
  if (!state.preview.items?.length) {
    return `<div class="empty-state" style="min-height:190px"><div class="empty-symbol">◌</div><h3>还没有可预览的已确认标注</h3><p>先在标注工作台确认几张带框图片，再回来看看增强后的框是否仍然贴合物目标。</p><button type="button" class="btn btn-primary btn-sm" data-action="goto-label">去标注</button></div>`;
  }
  return `<div class="preview-grid">${state.preview.items
    .map(
      (item) => `<div class="preview-card">
        <div class="compare-pair">
          <figure><img src="${esc(item.before_url)}" alt="增强前"><figcaption>原图 · 训练前</figcaption></figure>
          <figure><img src="${esc(item.after_url)}" alt="增强后"><figcaption>效果示例</figcaption></figure>
        </div>
        <div class="preview-label"><strong>${esc(item.caption)}</strong> <span>· ${esc(item.filename)}</span></div>
      </div>`
    )
    .join("")}</div>`;
}

function offlinePreviewHtml() {
  const preview = state.offlinePreview || {};
  if (preview.loading) {
    return `<div class="preview-grid">${[0, 1, 2].map(() => `<div class="preview-card"><div class="skeleton" style="height:150px"></div><div class="preview-label"><span class="skeleton" style="display:block;height:12px;width:68%"></span></div></div>`).join("")}</div>`;
  }
  if (preview.error) {
    return `<div class="empty-state" style="min-height:170px"><div class="empty-symbol">!</div><h3>增强预览失败</h3><p>${esc(preview.error)}</p></div>`;
  }
  if (!preview.items?.length) {
    return `<div class="empty-state" style="min-height:190px"><div class="empty-symbol">◌</div><h3>当前没有可预览的训练图片</h3><p>增强预览只使用已确认且带标注框的训练图片；请先在标注工作台确认带框图片。</p><button type="button" class="btn btn-primary btn-sm" data-action="goto-label">去标注</button></div>`;
  }
  return `<div class="preview-grid">${preview.items
    .map(
      (item) => `<div class="preview-card">
        <div class="compare-pair">
          <figure><img src="${esc(item.before_url)}" alt="增强前"><figcaption>原始图片 · 带框</figcaption></figure>
          <figure><img src="${esc(item.after_url)}" alt="增强后"><figcaption>增强结果</figcaption></figure>
        </div>
        <div class="preview-label"><strong>${esc(item.caption)}</strong> <span>· ${esc(item.filename)}</span></div>
      </div>`
    )
    .join("")}</div>`;
}

async function loadOfflineAugmentPreview() {
  if (!state.projectId || state.view !== "augment") return;
  const payload = offlinePayload();
  const key = JSON.stringify(payload);
  state.offlinePreview = { key, items: null, error: null, loading: true };
  const host = $("offlinePreview");
  if (host) host.innerHTML = offlinePreviewHtml();
  const token = ++state.offlinePreviewSeq;
  try {
    const res = await pj("/offline-augment/preview", { method: "POST", body: payload });
    if (token !== state.offlinePreviewSeq || state.view !== "augment" || JSON.stringify(offlinePayload()) !== key) return;
    state.offlinePreview = { key, items: res.items || [], error: null, loading: false };
  } catch (error) {
    if (token !== state.offlinePreviewSeq || state.view !== "augment" || JSON.stringify(offlinePayload()) !== key) return;
    state.offlinePreview = { key, items: [], error: error.message, loading: false };
  }
  const hostAfter = $("offlinePreview");
  if (hostAfter) hostAfter.innerHTML = offlinePreviewHtml();
}

function offlineSchemeCardsHtml() {
  const active = offlineActiveSchemeId();
  const builtinCards = (state.meta?.offline_augment_presets || [])
    .map((item) => {
      const schemeId = `builtin:${item.id}`;
      return `<button type="button" class="preset-card ${schemeId === active ? "active" : ""}" data-action="select-augment-scheme" data-scheme-id="${esc(schemeId)}">
        <div class="preset-top"><strong>${esc(item.label)}</strong><span class="preset-radio"></span></div>
        <span class="mini-tag">${esc(item.tagline || "")}</span>
        <p>${esc(item.description || "")}</p>
        <span class="subtle">内置方案 · 点击切换</span>
      </button>`;
    })
    .join("");
  const customCards = (state.augmentSchemes || [])
    .map((scheme) => {
      const schemeId = `custom:${scheme.id}`;
      const baseLabel = offlinePresetById(scheme.preset)?.label || "标准增强";
      return `<button type="button" class="preset-card custom ${schemeId === active ? "active" : ""}" data-action="select-augment-scheme" data-scheme-id="${esc(schemeId)}">
        <div class="preset-top"><strong>${esc(scheme.name)}</strong><span class="preset-radio"></span></div>
        <span class="mini-tag">自定义方案</span>
        <p>${esc(offlineSchemeSummary(scheme.preset, scheme.params))}</p>
        <span class="subtle">基础：${esc(baseLabel)} · 点击切换</span>
      </button>`;
    })
    .join("");
  const addCard = `<button type="button" class="preset-card preset-card-add" data-action="save-custom-scheme">
    <div class="preset-top"><strong>＋ 自定义方案</strong><span class="preset-add-mark">＋</span></div>
    <span class="mini-tag">保存当前参数</span>
    <p>给当前调好的参数命名并保存成一张方案卡片。以后训练和导出直接点这张卡片即可切换。</p>
    <span class="subtle">点击命名并保存</span>
  </button>`;
  return builtinCards + customCards + addCard;
}

function augmentViewHtml() {
  const offline = state.offlineAugment || { path: "", copies: 1, preset: "standard", params: {}, seed: 20261230 };
  const offlineResult = state.offlineResult;
  const maxCopies = Number(state.meta?.offline_augment_limits?.max_copies) || 10;
  const copyOptions = Array.from({ length: maxCopies }, (_, index) => index + 1);
  const customActive = Boolean(offline.custom_id);
  const activeProbKeys = offlineActiveCategories();
  const effectiveCopies = offlineEffectiveCopies();
  const copyModeActive = offline.copies_mode === "active_categories";
  const activeCategoryNames = activeProbKeys.map((item) => item.label).join(" / ") || "无";
  const previewDescription = copyModeActive
    ? `当前为“按有占比类别逐项增强”模式：下面最多展示 4 个非零类别的对应效果，每份只应用该类别；任意角度旋转若开启会作为全局变换附加到每份。`
    : "当前为“固定份数”模式：下面用抽样展示全部非零类别强行触发的效果、按概率随机抽样的效果，以及 Mosaic 开启时的组合效果。";
  return `<div class="stack">
    <div class="page-lead"><p><b>项目只维护一套增强方案。</b>不导出时，训练任务会在内部按当前方案准备增强训练数据，这就是在线增强；导出时，同一套参数生成的图片与标注会写入文件夹，这就是离线数据。方案已接入参考 data-aug-tool 的任意角度旋转、角度分布、90°整倍数无损旋转、缩放回原尺寸、随机裁剪与边界填充，同时保留 Mosaic、HSV、随机擦除和概率占比大条。</p></div>
    <section class="card card-pad">
      <div class="section-head"><div><h2>选择增强方案</h2><p>点击方案卡片切换。不导出时，当前方案用于训练时的在线增强；导出时，同一份参数生成离线图片与标签。点击“＋ 自定义方案”可以把当前调好的参数命名保存成新卡片。</p></div><span class="side-note">当前：${esc(offlineLabel())}</span></div>
      <div class="preset-grid">${offlineSchemeCardsHtml()}</div>
    </section>
    <section class="card card-pad">
      <div class="section-head">
        <div><h2>微调增强参数 <span class="tag dark" id="offlineLabelBadge" style="margin-left:6px;vertical-align:2px">${esc(offlineLabel())}</span></h2><p>这里就是当前选中方案的全部参数；训练时在线应用和导出离线数据共用这一份。修改约半秒后自动保存，并刷新下方预览。${customActive ? "当前是自定义方案，修改会直接保存到卡片里。" : "当前是内置方案，调好后可点“＋ 自定义方案”命名保存。"}</p></div>
        <div class="inline-form"><span class="augment-save-state saved" id="offlineSaveState">${esc(offlineSaveStateText())}</span><button type="button" class="btn btn-sm" data-action="copy-offline-params-json">复制参数 JSON</button>${customActive ? `<button type="button" class="btn btn-sm" data-action="rename-custom-scheme">重命名方案</button><button type="button" class="btn btn-sm" data-action="delete-custom-scheme">删除方案</button>` : `<button type="button" class="btn btn-sm" data-action="reset-offline-params">恢复当前预设默认</button>`}</div>
      </div>
      <div class="offline-pipeline-line"><b>执行顺序</b><span>Mosaic（按概率前置）</span><i>→</i><span>任意角度旋转</span><i>→</i><span>无损旋转</span><i>→</i><span>水平/垂直翻转</span><i>→</i><span>缩放回原尺寸</span><i>→</i><span>随机裁剪</span><i>→</i><span>HSV</span><i>→</i><span>擦除</span></div>
      <div class="offline-prob-section">
        <div class="section-head"><div><h3>概率类增强占比 <span class="tag dark" id="offlineProbSummary"></span></h3><p>拖动节点调整相邻两项的占比，合计始终 100%。每一段都有最小可视宽度，即使为 0% 两个节点也不会重叠，随时可以再拉开。</p></div><span class="side-note">点击节点后可用 ← → 微调 1%</span></div>
        <div class="offline-prob-bar" id="offlineProbBar" aria-label="概率类增强占比分配条"></div>
        <div class="offline-prob-legend" id="offlineProbLegend"></div>
        <div class="offline-prob-hint">8 项占比合计固定为 100%。水平翻转、垂直翻转、旋转、缩放、调节（色相+饱和度+亮度）、裁剪、Mosaic、随机擦除都在同一条上；0% 项仍保留最小间距和可抓取节点。任意角度旋转是条外的全局开关，开启后会对每份增强副本生效。</div>
      </div>
      <div class="param-group-title">几何变换</div>
      ${offlineControlsHtml("geometry")}
      <div class="param-group-title">颜色 / Mosaic / 擦除（我们的增强）</div>
      ${offlineControlsHtml("pixel")}
      <div class="note-box" style="margin-top:14px"><strong>两种份数模式：</strong><b>固定份数</b>模式每张原图生成指定份数，每份按 8 项占比独立抽取，同一份可叠加多个类别；若整份一项都没抽中，会按非零项的占比权重补抽一项，<b>至少保底一项</b>（只要 8 项不是全 0），因此不会出现空增强。<b>按有占比类别逐项增强</b>模式下，每个非零项各生成 1 份（即便只有 1% 也纳入），不按概率抽样，每份只应用该类别对应的增强。<code>rotate_any</code>（任意角度旋转）不属于这 8 项，是全局开关，开启后会对每一份增强副本都生效。完全在画面外的框会丢弃，部分出界的框会被裁剪并标记 <code>truncated=1</code>。统一方案不包含 MixUp。</div>
      <details class="offline-advanced-json">
        <summary>高级：查看 / 编辑参数 JSON</summary>
        <div class="offline-custom-box">
          <div class="section-head"><div><h3>参数 JSON</h3><p>可以直接修改下面的 <code>preset</code>、<code>params</code>、<code>copies</code>、<code>seed</code>，再点“应用参数 JSON”。要保存成可复用卡片，请点上方“＋ 自定义方案”；要把调好的参数发给我，点上方“复制参数 JSON”即可。</p></div><div class="inline-form"><button type="button" class="btn btn-sm btn-primary" data-action="apply-offline-custom-params">应用参数 JSON</button></div></div>
          <textarea class="offline-json-editor" id="offlineCustomJson" spellcheck="false" autocomplete="off" aria-label="增强方案参数 JSON">${esc(offlineConfigJson())}</textarea>
          <small>格式：<code>preset</code> 是基础方案，<code>params</code> 的键必须来自上面的参数项，未写的键沿用基础方案；布尔值写 <code>true/false</code>，选项只接受下拉框中的值。8 项占比合计必须为 100%（关闭增强可全部为 0）。JSON 修改不会在你输入时自动保存，必须点“应用参数 JSON”。</small>
        </div>
      </details>
    </section>
    <section class="card card-pad">
      <div class="section-head"><div><h2>增强效果预览</h2><p>${esc(previewDescription)}</p></div><span class="side-note">不是最终输出，仅供调参</span></div>
      <div id="offlinePreview">${offlinePreviewHtml()}</div>
    </section>
    <section class="card card-pad">
      <div class="section-head"><div><h2>导出增强数据集（离线）</h2><p>不导出时，上方方案用于系统内训练的在线增强；点下面的按钮后，同一套参数会生成增强图片和 Pascal VOC XML 标注，写入新文件夹，这就是离线增强数据。</p></div><span class="side-note">导出即离线</span></div>
      <div class="form-grid">
        <div class="field full">
          <label for="offlineAugmentPath">增强后保存路径</label>
          <div class="inline-form export-path-row">
            <input class="input" id="offlineAugmentPath" type="text" value="${esc(offline.path)}" placeholder="例如 D:\\exports\\augmented" autocomplete="off">
            <button type="button" class="icon-btn" data-action="pick-offline-augment-folder" title="选择增强后保存文件夹" aria-label="选择增强后保存文件夹">${icon("folder")}</button>
            <button type="button" class="icon-btn" data-action="open-offline-augment-folder" title="在文件管理器中打开" aria-label="打开增强后保存文件夹">${icon("folderOpen")}</button>
          </div>
          <small>默认是当前项目目录下的 augmented 文件夹。导出会在该路径里新建“项目名_方案名_时间戳”子文件夹，不覆盖已有文件；自定义方案使用卡片名称作为方案名。</small>
        </div>
        <div class="field full">
          <span class="field-label">增强份数模式</span>
          <div class="scope-options copies-mode-options">
            <label class="radio-row"><input type="radio" name="offlineCopiesMode" value="fixed" ${copyModeActive ? "" : "checked"}><span><strong>固定份数：独立触发 + 至少保底一项</strong><span>每张原图生成固定 N 份增强图，每份按 8 项占比独立抽取；一份里可叠加多个类别，若全都没抽中则按占比权重补抽一项。</span></span></label>
            <label class="radio-row"><input type="radio" name="offlineCopiesMode" value="active_categories" ${copyModeActive ? "checked" : ""}><span><strong>按有占比类别逐项各增强 1 份</strong><span>当前非零 <b>${activeProbKeys.length}</b> 项（${esc(activeCategoryNames)}）→ 每张原图增强 <b>${activeProbKeys.length}</b> 份。≥1% 就纳入，不按概率抽样；每份只做对应类别（全局任意角度旋转开启时仍会附加）。</span></span></label>
          </div>
        </div>
        <div class="field">
          <label for="offlineAugmentCopies">固定份数（仅“固定份数”模式生效）</label>
          <select class="input" id="offlineAugmentCopies" ${copyModeActive ? "disabled" : ""}>${copyOptions.map((value) => `<option value="${value}" ${Number(offline.copies) === value ? "selected" : ""}>${value} 份</option>`).join("")}</select>
          <small>固定份数模式每张增强 N 份；按类别逐项模式当前每张增强 ${effectiveCopies} 份。输出总量 = 原图数 ×（1 + 每张增强份数）。</small>
        </div>
        <div class="field">
          <label for="offlineSeed">随机种子</label>
          <input class="input" id="offlineSeed" type="number" min="0" max="2147483647" step="1" value="${esc(offline.seed ?? 20261230)}">
          <small>相同参数与随机种子可复现同样结果。</small>
        </div>
        <div class="field">
          <span class="field-label">输出内容</span>
          <div class="offline-format-hint"><b>images/</b> 原图 + 增强图<br><b>labels/</b> Pascal VOC XML<br><b>classes.txt</b> · <b>summary.json</b> · <b>manifest.csv</b></div>
        </div>
      </div>
      ${offlineResult ? `<div class="export-result offline-result"><div><strong>离线导出完成</strong><code>${esc(offlineResult.output_dir)}</code><span>原图 ${offlineResult.original_images} 张 + 增强 ${offlineResult.augmented_images} 张 = 总计 ${offlineResult.total_images} 张图片 / ${offlineResult.total_labels} 个标签</span></div><button type="button" class="btn btn-sm" data-action="copy-offline-result-path">复制路径</button></div>` : ""}
      <div class="form-actions">
        <div class="hint">导出只处理已确认且带标注框的训练集图片；尚未划分数据时使用全部已确认带框图。验证集/测试集不会参与。<br>当前方案：<b>${esc(offlineLabel())}</b> · 模式：<b>${copyModeActive ? "按有占比类别逐项各 1 份" : "固定份数、按概率随机"}</b> · 每张原图增强 <b>${effectiveCopies}</b> 份。</div>
        <button type="button" class="btn btn-primary" data-action="start-offline-augment">导出增强数据集</button>
      </div>
    </section>
    <section class="card card-pad">
      <div class="section-head"><div><h2>使用边界</h2><p>增强不能创造新的类别和真实分布。</p></div></div>
      <div class="note-box"><strong>一套方案，两种用法：</strong>不导出时，项目内训练会在内部按当前方案准备增强训练数据（在线增强，不向你的导出文件夹写图片）；只有你点击导出，才会生成“原图 + 增强图”的离线文件夹。两处使用同一份 24 项参数、同一个随机种子与份数模式，并写入模型记录或导出 summary。增强只作用于训练集，验证集和测试集始终保持原图。若左右方向具有不同含义（例如文字、固定工位），应关闭或减小翻转；旋转、裁剪和缩放也会改变目标尺度和朝向，请先看预览再训练或导出。</div>
      <div class="form-actions" style="margin-top:14px"><div class="hint">当前方案：<b>${esc(offlineLabel())}</b>。想保存当前调好的参数，点上方“＋ 自定义方案”命名成卡片；要发给我，点“复制参数 JSON”。</div><button type="button" class="btn btn-primary" data-action="goto-train">用当前方案去训练 →</button></div>
    </section>
  </div>`;
}

function renderAugmentView() {
  $("main").innerHTML = augmentViewHtml();
  renderOfflineProbabilityBar();
  requestAnimationFrame(() => {
    if (state.view === "augment") renderOfflineProbabilityBar();
  });
}

async function loadAugmentPreview() {
  const payload = augmentPayload();
  const key = JSON.stringify(payload);
  state.preview = { key, items: null, error: null, loading: true };
  const host = $("augmentPreview");
  if (host) host.innerHTML = augmentPreviewHtml();
  const token = ++state.previewSeq;
  try {
    const res = await pj("/augment-preview", { method: "POST", body: payload });
    if (token !== state.previewSeq || state.view !== "augment" || JSON.stringify(augmentPayload()) !== key) return;
    state.preview = { key, items: res.items || [], error: null, loading: false };
  } catch (error) {
    if (token !== state.previewSeq || state.view !== "augment" || JSON.stringify(augmentPayload()) !== key) return;
    state.preview = { key, items: [], error: error.message, loading: false };
  }
  const hostAfter = $("augmentPreview");
  if (hostAfter) hostAfter.innerHTML = augmentPreviewHtml();
}

async function openAugmentView() {
  state.viewToken += 1;
  renderAugmentView();
  await loadOfflineAugmentPreview();
}

async function selectPreset(presetName) {
  if (state.preset === presetName && !augmentIsCustomized()) return;
  state.preset = presetName;
  localStorage.setItem("studio.preset", presetName);
  state.augmentParams = defaultAugmentParams(presetName);
  renderAugmentView();
  updateNavUI();
  await persistAugmentConfig();
  await loadAugmentPreview();
  await loadOfflineAugmentPreview();
}

async function resetAugmentPreset() {
  state.augmentParams = defaultAugmentParams(state.preset);
  renderAugmentView();
  await persistAugmentConfig();
  await loadAugmentPreview();
  await loadOfflineAugmentPreview();
  showToast("已恢复当前预设的默认参数", "success");
}

// ---------------------------------------------------------------------------
// Predict view
// ---------------------------------------------------------------------------

function allPredictModels() {
  return [
    ...state.models.map((model) => ({ ...model, is_custom: false })),
    ...(state.externalModels || []).map((model) => ({ ...model, is_custom: true })),
  ];
}

function predictModelOptionsHtml(selectedId) {
  const groups = [];
  if (state.models.length) {
    groups.push(`<optgroup label="项目训练模型">${state.models
      .map((model) => `<option value="${esc(model.id)}" ${model.id === selectedId ? "selected" : ""}>${esc(model.name)} · mAP50 ${fmtMetric(model.metrics?.mAP50)} · ${fmtTime(model.created_at)}</option>`)
      .join("")}</optgroup>`);
  }
  if (state.externalModels?.length) {
    groups.push(`<optgroup label="自定义模型">${state.externalModels
      .map((model) => `<option value="${esc(model.id)}" ${model.id === selectedId ? "selected" : ""}>${esc(model.name)}${model.name.includes(model.architecture_label) ? "" : " · " + esc(model.architecture_label)} · ${fmtTime(model.created_at)}</option>`)
      .join("")}</optgroup>`);
  }
  return groups.join("");
}

function modelSearchFileSize(value) {
  const size = Number(value) || 0;
  if (size <= 0) return "";
  if (size < 1024 * 1024) return `${Math.max(1, Math.round(size / 1024))} KB`;
  if (size < 1024 * 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  return `${(size / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}

function modelSearchHeat(value) {
  const number = Number(value) || 0;
  if (number <= 0) return "";
  if (number >= 10000) return `${(number / 10000).toFixed(1)} 万`;
  if (number >= 1000) return `${(number / 1000).toFixed(1)}k`;
  return String(Math.round(number));
}

function modelSearchProviderRows() {
  const ms = state.modelSearch;
  if (Array.isArray(ms.meta?.providers)) return ms.meta.providers;
  if (Array.isArray(ms.settings?.providers)) {
    return ms.settings.providers.map((item) => ({
      id: item.id,
      label: item.label,
      status: item.enabled ? "ready" : "missing_key",
      count: null,
      message: item.note || "",
      elapsed_ms: 0,
    }));
  }
  return [];
}

function modelSearchSourceChipsHtml() {
  const rows = modelSearchProviderRows();
  if (!rows.length) return "";
  return rows.map((item) => {
    const status = item.status || "ready";
    const count = item.count == null ? "" : ` ${item.count}`;
    const stateLabel = status === "missing_key" ? "未配置 Key" : status === "error" ? "失败" : status === "ready" ? "待搜索" : status === "empty" ? "0" : `${item.count ?? 0} 条`;
    return `<span class="model-source-chip ${esc(status)}" title="${esc(item.message || "")}"><i></i>${esc(item.label)} · ${esc(stateLabel)}</span>`;
  }).join("");
}

function modelSearchMetaHtml() {
  const ms = state.modelSearch;
  if (!ms.settingsLoaded) return "正在读取搜索源设置…";
  if (ms.loading) return `<span class="model-search-thinking"><span class="spin">◌</span> 正在把目标翻译成英文、扩展相关检索词并并行搜索各平台，随后生成中文名称和简介…</span>`;
  if (ms.error) return `<span class="model-search-error">${esc(ms.error)}</span>`;
  if (!ms.searched) {
    const rows = modelSearchProviderRows();
    const enabled = rows.filter((item) => item.status !== "missing_key").length;
    return `已接入 <b>${rows.length || 10}</b> 个来源，其中 <b>${enabled}</b> 个当前可用；未配置 API Key 的来源会自动跳过。`;
  }
  if (!ms.meta) return "";
  const meta = ms.meta;
  const bits = [`找到 <b>${meta.returned}</b> 个相关模型`];
  if (meta.ai?.used || meta.ai?.rerank_used) bits.push(`<span class="model-ai-badge">AI 增强${meta.ai?.provider ? ` · ${esc(meta.ai.provider)}` : ""}</span>`);
  if (!meta.ai?.used && meta.ai?.error) bits.push(`<span class="model-ai-warn" title="${esc(meta.ai.error)}">AI 未生效</span>`);
  if (meta.query_en) bits.push(`英文检索：<b>${esc(meta.query_en)}</b>`);
  const extraTerms = (meta.query_terms || []).filter((term) => String(term).toLowerCase() !== String(meta.query_en || "").toLowerCase()).slice(0, 5);
  if (extraTerms.length) bits.push(`相关词：${esc(extraTerms.join("、"))}`);
  if (Number.isFinite(Number(meta.elapsed_ms))) bits.push(`用时 ${(Number(meta.elapsed_ms) / 1000).toFixed(1)} 秒`);
  return bits.join(" · ");
}

function modelSearchResultsHtml() {
  const ms = state.modelSearch;
  if (ms.loading) {
    return `<div class="model-search-placeholder"><span class="spin">◌</span><strong>正在搜索并翻译模型信息</strong><span>英译、相关词扩展、平台检索和中文简介生成可能需要几秒。</span></div>`;
  }
  if (ms.error) {
    return `<div class="model-search-placeholder error"><strong>搜索失败</strong><span>${esc(ms.error)}</span></div>`;
  }
  if (!ms.searched) {
    return `<div class="model-search-placeholder"><div class="empty-symbol">⌕</div><strong>找一张更合适的模型</strong><span>输入你准备标注的目标，例如“鱼”“安全帽”“车辆”。系统会先把目标翻译成英文并扩展相关词，再搜索所有已接入平台，最终用中文展示名称和简介。</span></div>`;
  }
  if (!ms.results.length) {
    return `<div class="model-search-placeholder"><strong>没有找到匹配的 YOLO 模型</strong><span>可以换一个更常用的中文或英文词，或在设置中配置默认 DeepSeek Key 做英译和相关词扩展。当前各来源状态见上方。</span></div>`;
  }
  return ms.results.map(modelSearchCardHtml).join("");
}

function modelSearchProgressHtml(download) {
  if (!download || !["queued", "downloading", "extracting"].includes(download.state)) return "";
  const total = Number(download.total) || 0;
  const downloaded = Number(download.downloaded) || 0;
  const percent = Math.max(0, Math.min(100, Number(download.percent) || 0));
  const determinate = total > 0;
  const stageLabel = download.state === "queued" ? "准备下载" : download.state === "extracting" ? "正在解压" : "正在下载";
  const percentLabel = determinate ? `${percent}%` : "大小未知";
  const downloadedLabel = downloaded > 0 ? modelSearchFileSize(downloaded) : "0 KB";
  const totalLabel = determinate ? ` / ${modelSearchFileSize(total)}` : "";
  return `<div class="model-download-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}" aria-valuetext="${percentLabel}">
    <div class="model-progress-head"><span>${stageLabel}…</span><b>${percentLabel}</b></div>
    <div class="model-progress-track ${determinate ? "" : "indeterminate"}"><i style="width:${determinate ? percent : 100}%"></i></div>
    <div class="model-progress-bytes">${downloadedLabel}${totalLabel}</div>
  </div>`;
}

function modelSearchCardHtml(result) {
  const ms = state.modelSearch;
  const download = ms.downloads?.[result.id] || null;
  const title = result.source_title || result.title || result.title_zh || result.source_id;
  const aiAlias = result.title_zh && result.title_zh !== title ? result.title_zh : "";
  const originalTitle = result.original_title && result.original_title !== title ? result.original_title : "";
  const classes = Array.isArray(result.classes) ? result.classes : [];
  const classHtml = classes.length
    ? `<div class="model-class-list">${classes.slice(0, 5).map((name) => `<span class="model-class-tag" title="${esc(name)}">${esc(name)}</span>`).join("")}${classes.length > 5 ? `<span class="model-class-tag more">+${classes.length - 5}</span>` : ""}</div>`
    : "";
  const metaBits = [];
  if (result.author) metaBits.push(esc(result.author));
  if (result.license) metaBits.push(esc(result.license));
  const size = modelSearchFileSize(result.size_bytes);
  if (size) metaBits.push(esc(size));
  const heat = modelSearchHeat(result.downloads || result.stars || result.likes || 0);
  if (heat) metaBits.push(result.stars && !result.downloads ? `GitHub ${esc(heat)} 星` : `热度 ${esc(heat)}`);
  if (result.updated_at) metaBits.push(esc(fmtTime(result.updated_at)));
  const architecture = result.architecture || "";
  const architectureHtml = architecture
    ? `<div class="model-architecture"><span>架构版本</span><b>基于 ${esc(architecture)}</b></div>`
    : `<div class="model-architecture unknown"><span>架构版本</span><span>YOLO 版本未标注</span></div>`;
  const activeDownload = !!download && ["queued", "downloading", "extracting"].includes(download.state);
  const progressHtml = modelSearchProgressHtml(download);
  let downloadLabel = "下载";
  let downloadDisabled = false;
  let downloadTitle = result.download_format ? `下载 ${result.download_format.toUpperCase()} 权重到指定文件夹` : "下载模型";
  if (!result.download_available) {
    downloadLabel = "不可直接下载";
    downloadDisabled = true;
    downloadTitle = result.download_blocked_reason || "该来源没有直接下载链接";
  } else if (activeDownload) {
    if (download.state === "extracting") downloadLabel = "正在解压…";
    else if (Number(download.total) > 0 && Number(download.percent) >= 0) downloadLabel = `下载中 ${Number(download.percent) || 0}%`;
    else downloadLabel = "下载中…";
    downloadDisabled = true;
    downloadTitle = download.state === "extracting" ? "正在解压下载的模型包" : "正在下载模型权重";
  } else if (download?.state === "done") {
    downloadLabel = "已下载";
    downloadDisabled = true;
    downloadTitle = download.path || "已下载";
  } else if (download?.state === "error") {
    downloadLabel = "重试下载";
    downloadTitle = download.message || "上次下载失败，点击重试";
  }
  const canLoad = download?.state === "done" && /\.pt$/i.test(String(download.primary || download.path || ""));
  const downloadNote = download?.state === "done"
    ? `<div class="model-download-result"><span>✓ 已保存</span><code title="${esc(download.path)}">${esc(download.path)}</code></div>`
    : download?.state === "error"
      ? `<div class="model-download-error">${esc(download.message || "下载失败，请重试")}</div>`
      : "";
  return `<article class="model-card" data-source="${esc(result.provider)}" data-result-id="${esc(result.id)}">
    <div class="model-card-head">
      <span class="model-source-pill">${esc(result.provider_label || result.provider)}</span>
      <span class="model-task-pill">${esc(result.task_label || result.task)}</span>
      <span class="model-compat-pill ${esc(result.compatibility || "link")}">${esc(result.compatibility_label || "")}</span>
      <span class="model-relevance">相关度 ${Number(result.relevance) || 0}</span>
    </div>
    <h3 title="${esc(result.title || "")}">${esc(title)}</h3>
    ${aiAlias ? `<div class="model-zh-title" title="AI 生成的中文名称">AI 中文名 · ${esc(aiAlias)}</div>` : ""}
    ${originalTitle ? `<div class="model-orig-title" title="${esc(result.original_title || "")}">${esc(originalTitle)}</div>` : ""}
    ${architectureHtml}
    <p class="model-summary">${esc(result.summary || "")}</p>
    ${classHtml}
    ${metaBits.length ? `<div class="model-meta-line">${metaBits.join(" · ")}</div>` : ""}
    ${progressHtml}
    ${downloadNote}
    <div class="model-card-footer">
      <a class="model-source-link" href="${esc(result.url || "#")}" target="_blank" rel="noopener noreferrer" title="打开原始模型页面">来源页面 ↗</a>
      <div class="model-card-actions">
        ${canLoad ? `<button type="button" class="btn btn-sm model-use-btn" data-action="use-downloaded-model" data-result-id="${esc(result.id)}">载入预标</button>` : ""}
        <button type="button" class="btn btn-sm model-download-btn" data-action="download-model" data-result-id="${esc(result.id)}" ${downloadDisabled ? "disabled" : ""} title="${esc(downloadTitle)}">${result.download_available && !activeDownload && download?.state !== "done" && !download ? icon("download") : ""}${esc(downloadLabel)}</button>
      </div>
    </div>
  </article>`;
}

function modelSearchPanelHtml() {
  const ms = state.modelSearch;
  const settings = ms.settings || {};
  const settingsState = ms.settingsLoaded
    ? (settings.ai?.configured ? "AI 已配置" : "AI 未配置")
    : "读取设置中";
  const pathValue = ms.downloadPath || "";
  const defaultPath = ms.defaultDownloadPath || settings.default_download_path || "";
  const examples = ["鱼类", "安全帽", "车辆", "垃圾"];
  return `<section class="card card-pad model-search-panel" id="modelSearchPanel">
    <div class="section-head model-search-head">
      <div>
        <p class="eyebrow">OPEN MODEL FINDER</p>
        <h2>找开源 YOLO 模型</h2>
        <p>输入目标后先翻译成英文、扩展相关词并搜索所有已接入平台；标题保留 Hugging Face / Ultralytics 等来源网页上的原名，简介用中文概括，并标出 YOLO 架构、来源、相关度和真实下载进度。</p>
      </div>
      <button type="button" class="btn btn-sm model-search-settings-btn" data-action="model-search-settings" title="配置默认 DeepSeek；按需手动添加其他 AI 接口和平台 API 凭据">⚙ API / AI 设置 <span class="model-settings-state">${esc(settingsState)}</span></button>
    </div>
    <div class="model-search-bar">
      <input class="input" id="modelSearchInput" type="search" autocomplete="off" aria-label="搜索公开 YOLO 模型" placeholder="搜索模型或目标类别，例如：鱼类" value="${esc(ms.query || "")}" ${ms.loading ? "disabled" : ""}>
      <button type="button" class="btn btn-primary" data-action="model-search" ${ms.loading ? "disabled" : ""}>${ms.loading ? '<span class="spin">◌</span> 搜索中…' : "搜索"}</button>
    </div>
    <div class="model-search-examples"><span>试试：</span>${examples.map((text) => `<button type="button" class="model-example-chip" data-action="model-search-example" data-query="${esc(text)}">${esc(text)}</button>`).join("")}</div>
    <div class="field model-download-path">
      <label for="modelDownloadPath">模型下载到</label>
      <div class="inline-form model-download-row">
        <input class="input" id="modelDownloadPath" type="text" autocomplete="off" value="${esc(pathValue)}" placeholder="留空使用默认目录；或填写后端电脑上的绝对路径" aria-label="模型下载文件夹">
        <button type="button" class="icon-btn" data-action="pick-model-download-folder" title="选择模型下载文件夹" aria-label="选择模型下载文件夹">${icon("folder")}</button>
        <button type="button" class="btn btn-sm" data-action="open-model-download-folder" title="在文件管理器中打开下载文件夹" aria-label="打开模型下载文件夹">${icon("folderOpen")}</button>
      </div>
      <small>${defaultPath ? `默认目录：<code>${esc(defaultPath)}</code>。填写其他路径时会保存在后端电脑的该位置。` : "留空时会保存到 studio_data/downloaded_models。"}</small>
    </div>
    <div class="model-search-meta" aria-live="polite">${modelSearchMetaHtml()}</div>
    <div class="model-source-chips">${modelSearchSourceChipsHtml()}</div>
    <div class="model-result-list">${modelSearchResultsHtml()}</div>
  </section>`;
}

function renderModelSearchPanel({ resetScroll = false } = {}) {
  const panel = $("modelSearchPanel");
  if (!panel) return;
  const scrollTop = resetScroll ? 0 : panel.scrollTop;
  panel.outerHTML = modelSearchPanelHtml();
  const replacement = $("modelSearchPanel");
  if (replacement) replacement.scrollTop = scrollTop;
}

async function loadModelSearchConfig(force = false) {
  const ms = state.modelSearch;
  if (ms.settingsLoaded && !force) return;
  try {
    const cfg = await rawApi("/model-search/config");
    ms.settings = cfg;
    ms.settingsLoaded = true;
    ms.defaultDownloadPath = cfg.default_download_path || "";
    if (!ms.downloadPath && ms.defaultDownloadPath) ms.downloadPath = ms.defaultDownloadPath;
  } catch (error) {
    ms.settingsLoaded = true;
    if (!ms.error) ms.error = "读取搜索设置失败：" + error.message;
  }
}

async function runModelSearch(presetQuery = null) {
  const ms = state.modelSearch;
  if (ms.loading) return;
  const inputValue = presetQuery != null ? String(presetQuery) : ($("modelSearchInput")?.value ?? ms.query ?? "");
  const query = inputValue.trim();
  if (!query) {
    showToast("请输入要搜索的模型、目标类别或场景", "error");
    const input = $("modelSearchInput");
    if (input) input.focus();
    return;
  }
  const seq = ++ms.seq;
  ms.query = query;
  ms.loading = true;
  ms.searched = true;
  ms.error = "";
  ms.results = [];
  ms.meta = null;
  ms.providers = [];
  ms.downloads = {};
  renderModelSearchPanel({ resetScroll: true });
  try {
    const res = await rawApi("/model-search/search", { method: "POST", body: { query } });
    if (seq !== ms.seq) return;
    ms.results = Array.isArray(res.results) ? res.results : [];
    ms.meta = res;
    ms.providers = Array.isArray(res.providers) ? res.providers : [];
    if (res.default_download_path) ms.defaultDownloadPath = res.default_download_path;
    if (!ms.downloadPath && ms.defaultDownloadPath) ms.downloadPath = ms.defaultDownloadPath;
  } catch (error) {
    if (seq !== ms.seq) return;
    ms.error = error.message;
  } finally {
    if (seq === ms.seq) {
      ms.loading = false;
      if (state.view === "predict") renderModelSearchPanel();
    }
  }
}

async function pickModelDownloadFolder() {
  const ms = state.modelSearch;
  const path = await pickFolderPath("选择模型下载文件夹", ms.downloadPath || ms.defaultDownloadPath || "");
  if (!path) return;
  ms.downloadPath = path;
  localStorage.setItem("studio.modelDownloadPath", path);
  if (state.view === "predict") renderModelSearchPanel();
}

async function openModelDownloadFolder() {
  const ms = state.modelSearch;
  const inputPath = ($("modelDownloadPath")?.value || "").trim();
  const path = inputPath || ms.downloadPath || ms.defaultDownloadPath || "";
  if (!path) {
    showToast("请先设置模型下载文件夹", "error");
    return;
  }
  if (inputPath) {
    ms.downloadPath = inputPath;
    localStorage.setItem("studio.modelDownloadPath", inputPath);
  }
  await openFolderPath(path);
}

function modelSearchRefreshCard(resultId) {
  const ms = state.modelSearch;
  const result = ms.results.find((item) => item.id === resultId);
  if (!result) return;
  const card = Array.from(document.querySelectorAll("#modelSearchPanel .model-card")).find((node) => node.dataset.resultId === resultId);
  if (card) card.outerHTML = modelSearchCardHtml(result);
}

async function downloadModelResult(resultId) {
  const ms = state.modelSearch;
  const result = ms.results.find((item) => item.id === resultId);
  if (!result) {
    showToast("这个模型结果已过期，请重新搜索", "error");
    return;
  }
  const existing = ms.downloads[resultId];
  if (existing && ["queued", "downloading", "extracting"].includes(existing.state)) return;
  const targetDir = ($("modelDownloadPath")?.value || ms.downloadPath || "").trim();
  ms.downloadPath = targetDir;
  if (targetDir) localStorage.setItem("studio.modelDownloadPath", targetDir);
  else localStorage.removeItem("studio.modelDownloadPath");
  const entry = {
    state: "queued",
    percent: 0,
    downloaded: 0,
    total: 0,
    taskId: "",
    path: "",
    primary: "",
    files: [],
    message: "",
  };
  ms.downloads[resultId] = entry;
  modelSearchRefreshCard(resultId);
  let started;
  try {
    started = await rawApi("/model-search/download/start", { method: "POST", body: { result_id: resultId, target_dir: targetDir || null } });
  } catch (error) {
    entry.state = "error";
    entry.message = "下载失败：" + error.message;
    modelSearchRefreshCard(resultId);
    showToast("模型下载失败：" + error.message, "error");
    return;
  }
  if (!started?.task_id) {
    entry.state = "error";
    entry.message = "后端没有返回下载任务编号，请重试";
    modelSearchRefreshCard(resultId);
    showToast(entry.message, "error");
    return;
  }
  entry.taskId = started.task_id;
  let pollFailures = 0;
  while (ms.downloads?.[resultId] === entry) {
    let task;
    try {
      task = await rawApi(`/model-search/download/status/${encodeURIComponent(entry.taskId)}`);
      pollFailures = 0;
    } catch (error) {
      pollFailures += 1;
      if (pollFailures >= 3) {
        if (ms.downloads?.[resultId] === entry) {
          entry.state = "error";
          entry.message = "无法查询下载进度：" + error.message + "；后台任务可能仍在运行，请检查下载文件夹";
          modelSearchRefreshCard(resultId);
          showToast(entry.message, "error");
        }
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 650));
      continue;
    }
    if (ms.downloads?.[resultId] !== entry) break;
    if (task.status === "done") {
      const res = task.result || {};
      entry.state = "done";
      entry.percent = 100;
      entry.downloaded = Number(task.downloaded) || 0;
      entry.total = Number(task.total) || entry.downloaded;
      entry.path = res.saved_path || res.path || "";
      entry.primary = res.primary_path || res.path || res.saved_path || "";
      entry.files = res.files || [];
      entry.message = res.message || "下载完成";
      modelSearchRefreshCard(resultId);
      showToast(`模型已下载到 ${entry.path}`, "success");
      break;
    }
    if (task.status === "error") {
      entry.state = "error";
      entry.message = "下载失败：" + (task.error || task.message || "未知错误");
      modelSearchRefreshCard(resultId);
      showToast(entry.message, "error");
      break;
    }
    entry.state = ["queued", "downloading", "extracting"].includes(task.status) ? task.status : "downloading";
    entry.percent = Number(task.percent) || 0;
    entry.downloaded = Number(task.downloaded) || 0;
    entry.total = Number(task.total) || 0;
    entry.message = task.message || "";
    modelSearchRefreshCard(resultId);
    await new Promise((resolve) => setTimeout(resolve, 350));
  }
}

async function useDownloadedModel(resultId) {
  const ms = state.modelSearch;
  const entry = ms.downloads?.[resultId];
  const path = entry?.primary || entry?.path || "";
  if (!path) {
    showToast("还没有下载完成可直接载入的 .pt 文件", "error");
    return;
  }
  showToast("正在识别下载的模型结构与类别…");
  try {
    const info = await pj("/custom-models/inspect", { method: "POST", body: { path } });
    await openCustomModelDialog(info);
  } catch (error) {
    showToast(error.message, "error");
  }
}

const MODEL_SEARCH_PLATFORM_META = [
  { type: "huggingface", label: "Hugging Face", credential: "Token", username: false },
  { type: "roboflow", label: "Roboflow Universe", credential: "API Key", username: false },
  { type: "modelscope", label: "ModelScope 魔搭", credential: "Token", username: false },
  { type: "github", label: "GitHub", credential: "Token", username: false },
  { type: "kaggle", label: "Kaggle Models", credential: "API Key", username: true },
];

function modelSearchPlatformMeta(type) {
  return MODEL_SEARCH_PLATFORM_META.find((item) => item.type === type) || MODEL_SEARCH_PLATFORM_META[0];
}

function modelSearchNewAiId(existingIds = []) {
  let id = "";
  do {
    id = "ai_" + Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, "0");
  } while (existingIds.includes(id));
  return id;
}

function modelSearchSettingsField(label, controlHtml, hint = "", className = "") {
  return `<label class="settings-field ${esc(className)}"><span>${esc(label)}</span>${controlHtml}${hint ? `<small>${esc(hint)}</small>` : ""}</label>`;
}

function modelSearchSettingsHtml(draft) {
  const defaultAi = draft.aiDefault;
  const extraAiHtml = draft.extraAi.map((item) => {
    const configured = !!item.configured;
    return `<section class="settings-entry" data-ai-card data-ai-id="${esc(item.id)}" data-ai-configured="${configured ? "true" : "false"}">
      <div class="settings-entry-head">
        <div><span class="settings-entry-kicker">额外 AI 接口 · OpenAI 兼容</span><b>${configured ? "已保存 API Key" : "待填写 API Key"}</b></div>
        <span class="settings-status ${configured ? "ok" : ""}">${configured ? "已配置" : "未配置"}</span>
        <button type="button" class="btn btn-sm btn-ghost settings-remove-btn" data-remove-ai="${esc(item.id)}">删除</button>
      </div>
      <div class="settings-form-grid">
        ${modelSearchSettingsField("接口名称", `<input class="input" type="text" data-ai-field="name" value="${esc(item.name || "")}" placeholder="例如：公司网关 / OpenAI" autocomplete="off">`, "仅用于区分接口，可留空")}
        ${modelSearchSettingsField("模型名", `<input class="input" type="text" data-ai-field="model" value="${esc(item.model || "")}" placeholder="例如：gpt-4o-mini / deepseek-chat" required autocomplete="off">`)}
        ${modelSearchSettingsField("API 地址", `<input class="input" type="url" data-ai-field="base_url" value="${esc(item.base_url || "")}" placeholder="https://example.com/v1" required autocomplete="off">`, "OpenAI 兼容地址，通常以 /v1 结尾", "wide")}
        ${modelSearchSettingsField("API Key", `<input class="input" type="password" data-ai-field="api_key" placeholder="${configured ? "已保存，留空保持不变" : "请输入 API Key"}" ${configured ? "" : "required"} autocomplete="new-password">`, configured ? "已保存的密钥不会回显；留空保持不变" : "", "wide")}
      </div>
      <label class="settings-radio"><input type="radio" name="modelSearchAiActive" value="${esc(item.id)}" ${draft.activeId === item.id ? "checked" : ""}><span>设为当前使用的 AI</span></label>
    </section>`;
  }).join("");
  const usedPlatformTypes = new Set(draft.platforms.map((item) => item.type));
  const platformHtml = draft.platforms.map((item) => {
    const meta = modelSearchPlatformMeta(item.type);
    const configured = !!item.configured;
    const isNew = !!item.isNew;
    const options = MODEL_SEARCH_PLATFORM_META
      .filter((option) => option.type === item.type || !usedPlatformTypes.has(option.type))
      .map((option) => `<option value="${esc(option.type)}" ${option.type === item.type ? "selected" : ""}>${esc(option.label)}</option>`)
      .join("");
    const typeField = isNew
      ? modelSearchSettingsField("平台", `<select class="input" data-platform-type-select>${options}</select>`, "", "wide")
      : "";
    const usernameField = meta.username
      ? modelSearchSettingsField("Kaggle 用户名", `<input class="input" type="text" data-platform-field="username" value="${esc(item.username || "")}" placeholder="Kaggle username" required autocomplete="off">`)
      : "";
    return `<section class="settings-entry" data-platform-card data-platform-key="${esc(item._key)}" data-platform-type="${esc(item.type)}" data-platform-configured="${configured ? "true" : "false"}" data-platform-new="${isNew ? "true" : "false"}">
      <div class="settings-entry-head">
        <div><span class="settings-entry-kicker">平台 API 凭据</span><b>${esc(meta.label)}</b></div>
        <span class="settings-status ${configured ? "ok" : ""}">${configured ? "已配置" : "待填写"}</span>
        <button type="button" class="btn btn-sm btn-ghost settings-remove-btn" data-remove-platform="${esc(item._key)}">删除</button>
      </div>
      <div class="settings-form-grid">
        ${typeField}
        ${usernameField}
        ${modelSearchSettingsField(`${meta.credential}${meta.username ? "（API Key）" : ""}`, `<input class="input" type="password" data-platform-field="api_key" placeholder="${configured ? "已保存，留空保持不变" : `请输入 ${meta.credential}`}" ${configured ? "" : "required"} autocomplete="new-password">`, configured ? "已保存的密钥不会回显；留空保持不变" : "", "wide")}
      </div>
    </section>`;
  }).join("");
  const allPlatformTypesUsed = usedPlatformTypes.size >= MODEL_SEARCH_PLATFORM_META.length;
  return `<div class="modal-backdrop" data-settings-backdrop>
    <form class="modal-card model-search-settings-card" id="modelSearchSettingsForm" novalidate>
      <button type="button" class="modal-close" data-settings-close aria-label="关闭">×</button>
      <p class="eyebrow">MODEL SEARCH CONFIG</p>
      <h3>模型搜索与 AI 设置</h3>
      <p class="modal-desc">只固定保留默认 <b>DeepSeek</b> 的 API 地址、模型名和 Key。其他 OpenAI 兼容 AI 接口，以及 Hugging Face、Roboflow、ModelScope、GitHub、Kaggle 等平台 API 凭据，全部通过“添加”按钮按需手动添加；不添加也能使用内置词典和公开来源。</p>
      <div class="model-search-settings-scroll">
        <section class="settings-section">
          <div class="settings-section-head">
            <div><span class="settings-entry-kicker">默认 AI 接口</span><h4>DeepSeek</h4></div>
            <span class="settings-status ${defaultAi.configured ? "ok" : ""}">${defaultAi.configured ? "已配置 Key" : "未配置 Key"}</span>
          </div>
          <p class="settings-section-desc">AI Key 用于把搜索目标翻译成英文、扩展相关英文检索词、生成中文模型名称与简介，并重排相关度。未配置时仍会展示规则生成的中文名称和简介。</p>
          <div class="settings-form-grid">
            ${modelSearchSettingsField("API 地址", `<input class="input" type="url" data-setting="ai-default-base-url" value="${esc(defaultAi.base_url || "")}" placeholder="https://api.deepseek.com/v1" required autocomplete="off">`, "DeepSeek 默认 https://api.deepseek.com/v1；也可填写其他 OpenAI 兼容地址", "wide")}
            ${modelSearchSettingsField("模型名", `<input class="input" type="text" data-setting="ai-default-model" value="${esc(defaultAi.model || "")}" placeholder="deepseek-chat" required autocomplete="off">`)}
            ${modelSearchSettingsField("API Key", `<input class="input" type="password" data-setting="ai-default-key" placeholder="${defaultAi.configured ? "已保存，留空保持不变" : "请输入 DeepSeek API Key"}" autocomplete="new-password">`, defaultAi.configured ? "已保存的密钥不会回显；留空保持不变" : "请自行填写你的 API Key")}
          </div>
          <label class="settings-radio"><input type="radio" name="modelSearchAiActive" value="deepseek" ${draft.activeId === "deepseek" ? "checked" : ""}><span>设为当前使用的 AI</span></label>
        </section>

        <section class="settings-section">
          <div class="settings-section-head">
            <div><span class="settings-entry-kicker">按需添加</span><h4>其他 AI 接口</h4></div>
            <button type="button" class="btn btn-sm settings-add-btn" data-settings-action="add-ai">＋ 添加 AI 接口</button>
          </div>
          ${extraAiHtml || `<p class="settings-empty">尚未添加额外 AI 接口。点击右上角“＋ 添加 AI 接口”可接入 OpenAI 兼容服务，并可在多个接口之间切换当前使用项。</p>`}
        </section>

        <section class="settings-section">
          <div class="settings-section-head">
            <div><span class="settings-entry-kicker">按需添加</span><h4>平台 API 凭据</h4></div>
            <button type="button" class="btn btn-sm settings-add-btn" data-settings-action="add-platform" ${allPlatformTypesUsed ? "disabled" : ""}>${allPlatformTypesUsed ? "所有平台均已添加" : "＋ 添加平台 API"}</button>
          </div>
          <p class="settings-section-desc">Hugging Face、Roboflow、ModelScope、GitHub、Kaggle 的凭据不会预填或固定展示，只有你手动添加后才会出现在这里。Roboflow Universe 必须配置 API Key 才能搜索；其他平台 Token 可提高限额或用于受限模型下载。</p>
          ${platformHtml || `<p class="settings-empty">尚未添加平台 API。公开来源仍可匿名搜索；需要 Roboflow 或受限模型下载时再手动添加。</p>`}
        </section>
      </div>
      <p class="settings-privacy-note">所有密钥只保存在运行后端的本机 <code>studio_data/model_search_config.json</code>，不会回显到浏览器，也不会写入日志。已保存的 API Key 留空表示保持不变；删除接口或平台后点击保存才会真正移除。</p>
      <div class="modal-actions">
        <button type="button" class="btn btn-ghost" data-settings-close>取消</button>
        <button type="submit" class="btn btn-primary" data-settings-save>保存设置</button>
      </div>
    </form>
  </div>`;
}

function syncModelSearchSettingsDraft(form, draft) {
  const value = (selector) => String(form.querySelector(selector)?.value ?? "").trim();
  draft.aiDefault.base_url = value('[data-setting="ai-default-base-url"]');
  draft.aiDefault.model = value('[data-setting="ai-default-model"]');
  draft.aiDefault.api_key = value('[data-setting="ai-default-key"]');
  const active = form.querySelector('input[name="modelSearchAiActive"]:checked');
  draft.activeId = active?.value || "deepseek";
  draft.extraAi = Array.from(form.querySelectorAll("[data-ai-card]")).map((card) => ({
    id: card.dataset.aiId,
    name: String(card.querySelector('[data-ai-field="name"]')?.value ?? "").trim(),
    base_url: String(card.querySelector('[data-ai-field="base_url"]')?.value ?? "").trim(),
    model: String(card.querySelector('[data-ai-field="model"]')?.value ?? "").trim(),
    api_key: String(card.querySelector('[data-ai-field="api_key"]')?.value ?? "").trim(),
    configured: card.dataset.aiConfigured === "true",
  }));
  draft.platforms = Array.from(form.querySelectorAll("[data-platform-card]")).map((card) => ({
    _key: card.dataset.platformKey,
    type: card.querySelector("[data-platform-type-select]")?.value || card.dataset.platformType,
    username: String(card.querySelector('[data-platform-field="username"]')?.value ?? "").trim(),
    api_key: String(card.querySelector('[data-platform-field="api_key"]')?.value ?? "").trim(),
    configured: card.dataset.platformConfigured === "true",
    isNew: card.dataset.platformNew === "true",
  }));
}

async function openModelSearchSettings() {
  await loadModelSearchConfig(true);
  const ms = state.modelSearch;
  const cfg = ms.settings || {};
  let nextPlatformKey = 1;
  const draft = {
    aiDefault: {
      base_url: cfg.ai_default?.base_url || cfg.ai?.base_url || "https://api.deepseek.com/v1",
      model: cfg.ai_default?.model || cfg.ai?.model || "deepseek-chat",
      configured: !!cfg.ai_default?.configured,
      api_key: "",
    },
    activeId: cfg.ai?.active_id || cfg.ai_default?.id || "deepseek",
    extraAi: (cfg.ai_providers || []).map((item) => ({ ...item, api_key: "" })),
    platforms: (cfg.platform_credentials || []).map((item) => ({
      ...item,
      _key: item.id || item.type,
      api_key: "",
      isNew: false,
    })),
  };
  const root = $("modalRoot");
  return new Promise((resolve) => {
    let closed = false;
    const close = () => {
      if (closed) return;
      closed = true;
      root.innerHTML = "";
      document.removeEventListener("keydown", onKey);
      resolve(true);
    };
    const onKey = (event) => {
      if (event.key === "Escape") close();
    };
    document.addEventListener("keydown", onKey);

    function renderSettings({ keepScroll = true } = {}) {
      const previous = root.querySelector(".model-search-settings-scroll");
      const scrollTop = keepScroll && previous ? previous.scrollTop : 0;
      root.innerHTML = modelSearchSettingsHtml(draft);
      const form = $("modelSearchSettingsForm");
      const scroller = root.querySelector(".model-search-settings-scroll");
      if (scroller) scroller.scrollTop = scrollTop;
      // Unsaved keys stay in JS memory only while this dialog is open; never
      // serialize them into value attributes of the generated HTML.
      const defaultKeyInput = form.querySelector('[data-setting="ai-default-key"]');
      if (defaultKeyInput) defaultKeyInput.value = draft.aiDefault.api_key || "";
      form.querySelectorAll("[data-ai-card]").forEach((card) => {
        const item = draft.extraAi.find((candidate) => candidate.id === card.dataset.aiId);
        const input = card.querySelector('[data-ai-field="api_key"]');
        if (input) input.value = item?.api_key || "";
      });
      form.querySelectorAll("[data-platform-card]").forEach((card) => {
        const item = draft.platforms.find((candidate) => candidate._key === card.dataset.platformKey);
        const input = card.querySelector('[data-platform-field="api_key"]');
        if (input) input.value = item?.api_key || "";
      });
      root.querySelector("[data-settings-backdrop]")?.addEventListener("mousedown", (event) => {
        if (event.target === event.currentTarget) close();
      });
      root.querySelectorAll("[data-settings-close]").forEach((button) => button.addEventListener("click", close));
      form.addEventListener("change", (event) => {
        const platformSelect = event.target.closest("[data-platform-type-select]");
        if (platformSelect) {
          const previousType = platformSelect.closest("[data-platform-card]")?.dataset.platformType;
          syncModelSearchSettingsDraft(form, draft);
          const key = platformSelect.closest("[data-platform-card]")?.dataset.platformKey;
          const item = draft.platforms.find((candidate) => candidate._key === key);
          if (item && previousType !== platformSelect.value) {
            item.type = platformSelect.value;
            item.username = "";
            item.api_key = "";
            item.configured = false;
          }
          renderSettings();
          return;
        }
        const radio = event.target.closest('input[name="modelSearchAiActive"]');
        if (radio) draft.activeId = radio.value;
      });
      form.addEventListener("click", (event) => {
        const button = event.target.closest("button[data-settings-action], button[data-remove-ai], button[data-remove-platform]");
        if (!button) return;
        if (button.dataset.settingsAction === "add-ai") {
          syncModelSearchSettingsDraft(form, draft);
          const id = modelSearchNewAiId(draft.extraAi.map((item) => item.id));
          draft.extraAi.push({ id, name: "", base_url: "", model: "", api_key: "", configured: false });
          renderSettings();
          const cards = root.querySelectorAll("[data-ai-card]");
          cards[cards.length - 1]?.scrollIntoView({ block: "nearest" });
          return;
        }
        if (button.dataset.removeAi != null) {
          syncModelSearchSettingsDraft(form, draft);
          const id = button.dataset.removeAi;
          draft.extraAi = draft.extraAi.filter((item) => item.id !== id);
          if (draft.activeId === id) draft.activeId = "deepseek";
          renderSettings();
          return;
        }
        if (button.dataset.settingsAction === "add-platform") {
          syncModelSearchSettingsDraft(form, draft);
          const used = new Set(draft.platforms.map((item) => item.type));
          const meta = MODEL_SEARCH_PLATFORM_META.find((item) => !used.has(item.type));
          if (!meta) {
            showToast("所有平台的 API 凭据都已添加", "error");
            return;
          }
          draft.platforms.push({
            _key: `new_platform_${nextPlatformKey++}`,
            type: meta.type,
            username: "",
            api_key: "",
            configured: false,
            isNew: true,
          });
          renderSettings();
          const cards = root.querySelectorAll("[data-platform-card]");
          cards[cards.length - 1]?.scrollIntoView({ block: "nearest" });
          return;
        }
        if (button.dataset.removePlatform != null) {
          syncModelSearchSettingsDraft(form, draft);
          const key = button.dataset.removePlatform;
          draft.platforms = draft.platforms.filter((item) => item._key !== key);
          renderSettings();
        }
      });
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        syncModelSearchSettingsDraft(form, draft);
        if (!form.reportValidity()) return;
        const saveButton = form.querySelector("[data-settings-save]");
        const payload = {
          ai_base_url: draft.aiDefault.base_url.trim(),
          ai_model: draft.aiDefault.model.trim(),
          ai_api_key: draft.aiDefault.api_key.trim(),
          ai_active_id: draft.activeId,
          ai_providers: draft.extraAi.map((item) => ({
            id: item.id,
            name: item.name.trim(),
            base_url: item.base_url.trim(),
            model: item.model.trim(),
            api_key: item.api_key.trim(),
          })),
          platform_credentials: draft.platforms.map((item) => ({
            type: item.type,
            username: item.type === "kaggle" ? item.username.trim() : "",
            api_key: item.api_key.trim(),
          })),
        };
        if (saveButton) {
          saveButton.disabled = true;
          saveButton.textContent = "保存中…";
        }
        try {
          const saved = await rawApi("/model-search/config", { method: "PUT", body: payload });
          ms.settings = saved;
          ms.settingsLoaded = true;
          if (saved.default_download_path) ms.defaultDownloadPath = saved.default_download_path;
          close();
          showToast("搜索与 AI 设置已保存", "success");
          if (state.view === "predict") renderModelSearchPanel();
        } catch (error) {
          if (saveButton) {
            saveButton.disabled = false;
            saveButton.textContent = "保存设置";
          }
          showToast(error.message, "error");
        }
      });
      const first = form.querySelector("input:not([type=radio])");
      if (first && !previous) setTimeout(() => first.focus(), 30);
    }

    renderSettings({ keepScroll: false });
  });
}

function predictViewHtml() {
  const models = allPredictModels();
  const selected = models.find((model) => model.id === state.predictModelId) || models[0] || null;
  if (selected) state.predictModelId = selected.id;
  const remaining = state.stats.unlabeled || 0;
  const unconfirmed = remaining + (state.stats.draft || 0);
  const modelOptions = predictModelOptionsHtml(selected?.id || "");
  let modelInfoLine = "";
  if (selected?.is_custom) {
    modelInfoLine = `自定义模型 · 基础架构 ${selected.architecture_label} · ${selected.architecture_source} · ${selected.class_names.length} 个类别 · 仅用于批量预标`;
  } else if (selected) {
    modelInfoLine = `训练：${selected.config?.augment_label || ""} · ${selected.config?.epochs || "—"} 轮 · ${selected.config?.base_label || ""}${state.project?.is_demo ? " · 演示模型使用较低默认阈值 0.01" : ""}`;
  }
  const stackClassKeys = Array.isArray(selected?.classes) ? selected.classes : [];
  const stackClassNames = Array.isArray(selected?.class_names) ? selected.class_names : [];
  const stackClassOptionsHtml = stackClassKeys.length
    ? stackClassKeys.map((key, index) => `<label class="stack-class-option"><input type="checkbox" name="predStackClass" value="${esc(key)}" checked><span>${esc(stackClassNames[index] || key)}</span></label>`).join("")
    : `<div class="hint">当前模型没有可用的类别信息，无法叠加。</div>`;
  if (!models.length) {
    return `<div class="stack">
      <div class="page-lead"><p>还没有可用的预标模型。可以先在右侧搜索公开的 YOLO 模型并下载，也可以训练第一轮模型或载入本机自定义 .pt。</p></div>
      <div class="predict-workbench">
        <div class="stack predict-left">
          <section class="card card-pad"><div class="empty-state" style="min-height:300px"><div class="empty-symbol">◎</div><h3>先准备一个模型，才能批量预标</h3><p>可以训练第一轮模型，也可以直接载入一个 Ultralytics 兼容的自定义 .pt 检测权重，或在右侧搜索开源模型并下载。预标只会生成草稿，不会覆盖已确认标注。</p><div class="inline-form" style="justify-content:center;margin-top:6px"><button type="button" class="btn btn-primary" data-action="goto-train">训练第一轮模型</button><button type="button" class="btn" data-action="choose-custom-model">${icon("folderOpen")} 选择自定义模型 (.pt)</button></div></div></section>
          <section class="card card-pad"><div class="section-head"><div><h2>最近任务</h2><p>预标任务会显示进度；完成后刷新复查队列。</p></div></div>${jobsListHtml(8)}</section>
        </div>
        ${modelSearchPanelHtml()}
      </div>
    </div>`;
  }
  return `<div class="stack">
    <div class="page-lead"><p>选择一个模型，让它先为图片画框。预标结果一律是草稿；“仅未标注”和“未标注 + 草稿”范围不会覆盖已确认内容，选择“全部图片”时会先自动备份当前标注，再用模型草稿覆盖所有状态。需要多模型分工时，先用一个模型生成草稿，再切换模型并选择“叠加到已有草稿”，只补充勾选的类别。</p></div>
    <div class="predict-workbench">
    <div class="stack predict-left">
    <div class="two-col predict-left-col">
      <section class="card card-pad">
        <div class="section-head"><div><h2>设置预标任务</h2><p>先用 20 张试跑，确认效果后再处理剩余全部。</p></div></div>
        <div class="form-grid">
          <div class="field full">
            <label for="predModel">使用模型</label>
            <div class="custom-model-row">
              <select class="input" id="predModel">${modelOptions}</select>
              <button type="button" class="btn" data-action="choose-custom-model" title="选择本机自定义 YOLO .pt 模型">${icon("folderOpen")} 自定义模型</button>
            </div>
            ${selected ? `<small>${esc(modelInfoLine)}</small>` : ""}
          </div>
          <div class="field full"><span class="field-label">处理范围</span>
            <div class="scope-options">
              <label class="radio-row"><input type="radio" name="predScope" value="unlabeled" checked><span><strong>仅未标注图片</strong><span>跳过已有草稿，不重复处理。适合第一次全量预标。</span></span></label>
              <label class="radio-row"><input type="radio" name="predScope" value="unconfirmed"><span><strong>未标注 + 已有草稿（重新预测）</strong><span>会用新模型覆盖旧草稿；已确认内容不会被碰。</span></span></label>
              <label class="radio-row"><input type="radio" name="predScope" value="stack"><span><strong>叠加到已有草稿（推荐多模型分工）</strong><span>只用新模型补充勾选类别的框；草稿里其他类别和手动修改的框保留，已确认 / 无目标图片不碰。适合先用一个模型标头盔，再用另一个模型叠加反光背心。</span></span></label>
              <label class="radio-row danger"><input type="radio" name="predScope" value="all"><span><strong>全部图片（含已确认、无目标）</strong><span>重新推理全部图片并统一写成模型草稿；已确认和无目标标注也会被替换。执行前会自动把当前标注备份到项目 backups 目录，请谨慎选择。</span></span></label>
            </div>
            <div class="stack-class-box hidden" id="predStackClassBox">
              <div class="stack-class-head"><strong>叠加时只写入这些类别</strong><span>默认全选；可只勾选反光背心等目标类别，避免覆盖其他类别。</span></div>
              <div class="stack-class-grid">${stackClassOptionsHtml}</div>
              <small>勾选类别的旧“模型框”会被新模型结果替换；未勾选类别、手动修改过的框和手动框都会保留。新模型没有检出某个类别时，只会移除该类别旧的模型框。</small>
            </div>
          </div>
          <div class="field"><label for="predConf">低置信过滤</label><input class="input" id="predConf" type="number" min="0.01" max="0.95" step="0.01" value="${state.project?.is_demo ? "0.01" : "0.25"}"><small>低于此值的框不生成草稿。演示模型置信度偏低，默认 0.01。</small></div>
          <div class="field"><label for="predReview">草稿复查阈值</label><input class="input" id="predReview" type="number" min="0.01" max="0.95" step="0.01" value="${state.project?.is_demo ? "0.03" : "0.55"}"><small>任一框低于此值的草稿会进入低置信复查。${state.project?.is_demo ? "演示默认 0.03。" : ""}</small></div>
        </div>
        <div class="target-banner" style="margin-top:16px">
          <div><strong>待处理图片</strong><p>按当前已确认状态估算</p></div>
          <div style="text-align:right"><div class="target-num" id="predTargetCount">${remaining}</div><p id="predTargetHint">仅未标注 · 全量还有 ${unconfirmed} 张未确认</p></div>
        </div>
        <div class="form-actions">
          <div class="hint">预标是批量推理，不会改动模型权重。取消任务时，已生成的草稿会保留；全部范围在覆盖前先备份。</div>
          <div class="inline-form" style="flex-wrap:nowrap">
            <button type="button" class="btn" data-action="predict-trial" ${remaining + (state.stats.draft || 0) > 0 ? "" : "disabled"}>试跑 20 张</button>
            <button type="button" class="btn btn-primary" data-action="predict-all" ${unconfirmed > 0 ? "" : "disabled"}>按当前范围预标全部 →</button>
          </div>
        </div>
      </section>
      <section class="card card-pad">
        <div class="section-head"><div><h2>预标之后会发生什么</h2><p>全量预标不等于全量可信，接下来是分流复查。</p></div></div>
        <div class="process-line">
          <div class="process-node"><b>${remaining}</b><span>未标注</span></div>
          <div class="process-arrow">→</div>
          <div class="process-node"><b>${state.stats.draft || 0}</b><span>待复查草稿</span></div>
          <div class="process-arrow">→</div>
          <div class="process-node"><b>${(state.stats.confirmed || 0) + (state.stats.negative || 0)}</b><span>已确认</span></div>
        </div>
        <div class="note-box" style="margin-top:15px"><strong>建议节奏</strong><br>第一轮训练后，试跑 20 张并检查有框、空结果和低置信三类样本。确认模型可用，再做全量预标。高置信草稿仍需你主动点击“批量接受”，系统不会自动把它们当成标准答案。</div>
        <div class="check-list">
          <div class="check-item"><span class="check-icon">✓</span><span>“仅未标注”和“未标注 + 草稿”不会覆盖已确认/无目标；选择“全部”时会先备份，再将所有图片写成草稿。</span></div>
          <div class="check-item"><span class="check-icon">✓</span><span>“叠加到已有草稿”只处理当前草稿图片，只替换勾选类别的旧模型框；其他类别、手动框和已确认内容保留。</span></div>
          <div class="check-item"><span class="check-icon">✓</span><span>空结果会标记为“空结果草稿”，不会直接当负样本。</span></div>
          <div class="check-item warn"><span class="check-icon">△</span><span>修改过任意一个框后，该框不再保留旧模型置信度，不能参与批量接受。</span></div>
        </div>
      </section>
    </div>
    <section class="card card-pad">
      <div class="section-head"><div><h2>最近任务</h2><p>预标任务会显示进度；完成后刷新复查队列。</p></div><button type="button" class="btn btn-sm" data-action="goto-review">去复查 →</button></div>
      ${jobsListHtml(8)}
    </section>
    </div>
    ${modelSearchPanelHtml()}
    </div>
  </div>`;
}

function renderPredictCounts() {
  const scope = document.querySelector('input[name="predScope"]:checked')?.value || "unlabeled";
  const remaining = state.stats.unlabeled || 0;
  const unconfirmed = remaining + (state.stats.draft || 0);
  const total = state.stats.total || 0;
  const draft = state.stats.draft || 0;
  const count = scope === "all" ? total : scope === "unlabeled" ? remaining : scope === "stack" ? draft : unconfirmed;
  const target = $("predTargetCount");
  const hint = $("predTargetHint");
  if (target) target.textContent = String(count);
  if (hint) {
    hint.textContent =
      scope === "all"
        ? `全部 ${total} 张 · 含已确认 ${state.stats.confirmed || 0}、无目标 ${state.stats.negative || 0}、草稿 ${draft}`
        : scope === "unlabeled"
          ? `仅未标注 · 全量未确认 ${unconfirmed} 张`
          : scope === "stack"
            ? `仅叠加已有草稿 ${draft} 张 · 已确认 ${state.stats.confirmed || 0}、无目标 ${state.stats.negative || 0} 保持不变`
            : `未标注 + 草稿 · 其中未标注 ${remaining} 张`;
  }
  const stackBox = $("predStackClassBox");
  if (stackBox) stackBox.classList.toggle("hidden", scope !== "stack");
  document.querySelectorAll('[data-action="predict-trial"], [data-action="predict-all"]').forEach((button) => {
    button.disabled = count <= 0;
  });
  const trialButton = document.querySelector('[data-action="predict-trial"]');
  if (trialButton) trialButton.textContent = scope === "stack" ? "叠加试跑 20 张" : "试跑 20 张";
  const allButton = document.querySelector('[data-action="predict-all"]');
  if (allButton) allButton.textContent = scope === "all" ? "覆盖全部图片 →" : scope === "stack" ? "叠加预标全部草稿 →" : "按当前范围预标全部 →";
}

async function openPredictView() {
  const token = ++state.viewToken;
  $("main").innerHTML = loadingViewHtml("正在读取模型与剩余图片…");
  try {
    const [modelsRes] = await Promise.all([pj("/models"), loadModelSearchConfig()]);
    if (token !== state.viewToken || state.view !== "predict") return;
    state.models = modelsRes.models;
    state.externalModels = modelsRes.external_models || [];
    renderPredictView();
  } catch (error) {
    if (token !== state.viewToken) return;
    showToast(error.message, "error");
    $("main").innerHTML = loadingViewHtml("读取模型失败");
  }
}

function renderPredictView() {
  $("main").innerHTML = predictViewHtml();
  renderPredictCounts();
  updateHeaderStats();
}

async function startPredictFlow(limit) {
  const modelId = $("predModel")?.value;
  if (!modelId) {
    showToast("请选择模型", "error");
    return;
  }
  const scope = document.querySelector('input[name="predScope"]:checked')?.value || "unlabeled";
  const conf = parseFloat($("predConf")?.value);
  const review = parseFloat($("predReview")?.value);
  if (!Number.isFinite(conf) || conf < 0.01 || conf > 0.95) {
    showToast("低置信过滤需在 0.01 到 0.95 之间", "error");
    return;
  }
  const minReview = state.project?.is_demo ? 0.01 : 0.1;
  if (!Number.isFinite(review) || review < minReview || review > 0.95) {
    showToast(`复查阈值需在 ${minReview} 到 0.95 之间`, "error");
    return;
  }
  const isStack = scope === "stack";
  let stackClasses = [];
  if (isStack) {
    stackClasses = Array.from(document.querySelectorAll('input[name="predStackClass"]:checked')).map((input) => input.value);
    if (!stackClasses.length) {
      showToast("叠加预标至少需要勾选一个模型类别", "error");
      return;
    }
  }
  if (scope === "all") {
    const total = state.stats.total || 0;
    const affected = limit > 0 ? Math.min(limit, total) : total;
    const ok = await confirmDialog({
      title: limit > 0 ? `试跑“全部”范围：将覆盖前 ${affected} 张图片？` : `用当前模型覆盖全部 ${affected} 张图片？`,
      text: "“全部图片”包含已确认和已确认无目标。执行后，这些图片的标注和确认状态都会被所选模型的预测结果替换为草稿，空结果也会覆盖原标注。\n\n任务开始前，系统会自动把当前全部标注备份到项目目录的 backups 文件夹。任务执行期间你手动修改或确认过的图片会被跳过，不会被覆盖。",
      okLabel: limit > 0 ? "试跑并覆盖" : "我已了解，覆盖全部",
      tone: "danger",
    });
    if (!ok) return;
  } else if (isStack && limit === 0) {
    const count = state.stats.draft || 0;
    const selectedNames = Array.from(document.querySelectorAll('input[name="predStackClass"]:checked')).map((input) => input.closest("label")?.innerText?.trim() || input.value);
    const ok = await confirmDialog({
      title: `叠加预标到全部 ${count} 张已有草稿？`,
      text: `只会处理当前草稿图片；未标注、已确认、无目标图片都不会变化。\n\n勾选类别：${selectedNames.join("、")}。新模型只替换这些类别的旧模型框并追加新框；草稿里其他类别的框、手动修改的框和手动框全部保留。新模型对这些类别没有检出时，只移除这些类别旧的模型框。`,
      okLabel: "开始叠加预标",
    });
    if (!ok) return;
  } else if (limit === 0) {
    const count = scope === "unlabeled" ? state.stats.unlabeled : (state.stats.unlabeled || 0) + (state.stats.draft || 0);
    const ok = await confirmDialog({
      title: `预标全部 ${count} 张未确认图片？`,
      text: scope === "unlabeled" ? "仅处理还没有草稿的图片。任务执行期间可以继续标注；已确认内容不会被覆盖。" : "会重新预测未标注图片和已有草稿，旧草稿将被新模型的草稿替换；已确认内容不会被碰。",
      okLabel: "开始预标",
    });
    if (!ok) return;
  }
  try {
    const res = await pj("/predict", {
      method: "POST",
      body: {
        model_id: modelId,
        scope,
        conf,
        review_threshold: review,
        limit: limit || 0,
        stack_classes: isStack ? stackClasses : undefined,
      },
    });
    state.jobSeen[res.job_id] = "queued";
    state.predictModelId = modelId;
    showToast(isStack ? (limit ? "叠加试跑任务已加入队列" : "叠加预标任务已加入队列") : (limit ? "试跑任务已加入队列" : "预标任务已加入队列"), "success");
    nudgePoll();
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function chooseCustomModelFlow() {
  const initial = localStorage.getItem("studio.customModelFile") || "";
  const path = await pickFilePath("选择自定义 YOLO 模型文件 (.pt)", initial, [".pt"]);
  if (!path) return;
  localStorage.setItem("studio.customModelFile", path);
  showToast("正在识别模型结构与类别…");
  let info;
  try {
    info = await pj("/custom-models/inspect", { method: "POST", body: { path } });
  } catch (error) {
    showToast(error.message, "error");
    return;
  }
  await openCustomModelDialog(info);
}

function openCustomModelDialog(info) {
  return new Promise((resolve) => {
    const root = $("modalRoot");
    let busy = false;
    const close = (value = null) => {
      if (busy && value === null) return;
      root.innerHTML = "";
      document.removeEventListener("keydown", onKey);
      resolve(value);
    };
    const onKey = (event) => {
      if (event.key === "Escape") close();
    };
    const missing = info.missing_classes || [];
    const classChips = (info.class_names || [])
      .map((name) => `<span class="tag gray">${esc(name)}</span>`)
      .join("");
    const detectionHtml = info.architecture_detected
      ? `<div class="model-detect-line ok"><span class="check-icon">✓</span><div><strong>自动识别为基础架构：${esc(info.architecture_label)}</strong><span>依据：${esc(info.architecture_source || "权重元数据")}。将直接使用，无需手动选择。</span></div></div>`
      : `<div class="model-detect-line unknown"><span class="check-icon">!</span><div><strong>未能自动识别这个权重基于哪个模型训练</strong><span>请选择它对应的基础架构。该选择会记录在模型来源信息里，推理仍按权重文件内的结构执行。</span></div></div>
        <div class="field"><label for="customArchitectureSelect">基础架构</label><select class="input" id="customArchitectureSelect">${(info.architecture_options || []).map((item) => `<option value="${esc(item.id)}">${esc(item.label)}</option>`).join("")}</select></div>`;
    root.innerHTML = `<div class="modal-backdrop" data-custom-model-backdrop>
      <form class="modal-card custom-model-card" id="customModelForm" novalidate>
        <button type="button" class="modal-close" data-custom-cancel aria-label="关闭">×</button>
        <p class="eyebrow">CUSTOM MODEL</p>
        <h3>载入自定义模型</h3>
        <p class="modal-desc">把本机已有的 .pt 检测权重用于当前项目的批量预标。权重会复制到项目目录，原文件移动不影响后续使用。</p>
        <div class="custom-model-summary">
          <div><span>文件</span><b title="${esc(info.path)}">${esc(info.file_name)}</b></div>
          <div><span>任务</span><b>目标检测</b></div>
          <div><span>类别数</span><b>${info.class_count}</b></div>
        </div>
        ${detectionHtml}
        <div class="field" style="margin-top:13px"><span class="field-label">模型类别（按权重顺序）</span><div class="model-class-list">${classChips}</div></div>
        ${missing.length ? `<div class="note-box" style="margin-top:12px"><strong>将自动新增类别</strong><br>当前项目里没有这些同名类别：${esc(missing.join("、"))}。载入后会创建它们，并把模型输出映射到这些类别。</div>` : `<div class="check-item" style="margin-top:12px"><span class="check-icon">✓</span><span>模型类别都能按名称匹配到当前项目已有类别。</span></div>`}
        <div class="formula" style="margin-top:12px">自定义模型只会出现在“批量预标”的模型列表里，不会出现在训练页的续训权重列表中。预标结果仍是草稿，不会自动确认。</div>
        <div class="modal-actions">
          <button type="button" class="btn btn-ghost" data-custom-cancel>取消</button>
          <button type="submit" class="btn btn-primary" id="customModelSubmit">载入并用于预标</button>
        </div>
      </form>
    </div>`;
    document.addEventListener("keydown", onKey);
    root.querySelectorAll("[data-custom-cancel]").forEach((button) => button.addEventListener("click", () => close()));
    root.querySelector("[data-custom-model-backdrop]").addEventListener("mousedown", (event) => {
      if (event.target === event.currentTarget) close();
    });
    const form = $("customModelForm");
    const submit = $("customModelSubmit");
    const cancelButtons = Array.from(root.querySelectorAll("[data-custom-cancel]"));
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (busy) return;
      const selectedArch = info.architecture_detected ? null : ($("customArchitectureSelect")?.value || "");
      if (!info.architecture_detected && !selectedArch) {
        showToast("请选择基础架构", "error");
        return;
      }
      busy = true;
      submit.disabled = true;
      submit.textContent = "正在载入…";
      cancelButtons.forEach((button) => { button.disabled = true; });
      try {
        const res = await pj("/custom-models", {
          method: "POST",
          body: { path: info.path, architecture: selectedArch },
        });
        state.predictModelId = res.model.id;
        busy = false;
        close(res.model);
        if (!state.activeClassKey && res.classes?.length) state.activeClassKey = res.classes[0].key;
        await refreshProjectState();
        if (state.view === "predict") await openPredictView();
        const extra = res.added_classes?.length ? `；自动新增类别：${res.added_classes.join("、")}` : "";
        showToast(`已载入自定义模型 · 基础架构 ${res.model.architecture_label} · ${res.model.architecture_source}${extra}`, "success");
      } catch (error) {
        showToast(error.message, "error");
        busy = false;
        submit.disabled = false;
        submit.textContent = "载入并用于预标";
        cancelButtons.forEach((button) => { button.disabled = false; });
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Export view
// ---------------------------------------------------------------------------

function exportViewHtml() {
  const s = state.stats || {};
  const complete = (s.total || 0) > 0 && (s.unlabeled || 0) === 0 && (s.draft || 0) === 0;
  const formats = state.meta?.export_formats || [
    { id: "txt", label: "TXT · YOLO", description: "每张图片一个 YOLO TXT 标签，附带 data.yaml 与 classes.txt。" },
    { id: "xml", label: "XML · Pascal VOC", description: "每张图片一个 Pascal VOC 标注 XML。" },
    { id: "json", label: "JSON · COCO", description: "COCO 检测标注 JSON。" },
  ];
  const selectedFormat = formats.find((item) => item.id === state.exportFormat) || formats[0];
  const verifiedCount = (s.confirmed || 0) + (s.negative || 0);
  const exportCount = verifiedCount + (state.exportIncludeDrafts ? s.draft || 0 : 0);
  const direct = Boolean(state.exportDirect);
  const formatDetails = {
    txt: [
      "<b>labels/confirmed/*.txt</b>：已确认 YOLO 标签与空标签（负样本）",
      "<b>labels/draft/*.txt</b>：包含草稿时才有，单独存放",
      "<b>data.yaml</b>、<b>classes.txt</b>：当前类别顺序",
    ],
    xml: [
      "<b>annotations/confirmed/*.xml</b>：Pascal VOC 标注（像素坐标）",
      "<b>annotations/draft/*.xml</b>：包含草稿时才有，单独存放",
      "<b>classes.txt</b>：类别顺序",
    ],
    json: [
      "<b>annotations/instances.json</b>：仅已确认图片的 COCO 标注",
      "包含草稿时改为 <b>annotations/confirmed.json</b> 与 <b>annotations/draft.json</b>",
      "<b>classes.txt</b>：category_id 按此顺序从 1 开始",
    ],
  };
  return `<div class="stack">
    <section class="card card-pad">
      <div class="section-head"><div><h2>选择导出格式</h2><p>同一种格式既可以直接写进本机文件夹，也可以打包成 ZIP 下载。</p></div><span class="side-note">当前格式：${esc(selectedFormat.label)}</span></div>
      <div class="export-format-grid">${formats
        .map(
          (item) => `<button type="button" class="format-card ${item.id === state.exportFormat ? "active" : ""}" data-export-format="${esc(item.id)}">
            <div class="format-top"><strong>${esc(item.label)}</strong><span class="preset-radio"></span></div>
            <p>${esc(item.description)}</p>
            <span class="subtle">${item.id === "txt" ? "labels/*.txt + data.yaml" : item.id === "xml" ? "annotations/*.xml" : "annotations/*.json"}</span>
          </button>`
        )
        .join("")}</div>
    </section>
    <div class="two-col">
      <section class="card card-pad">
        <div class="section-head"><div><h2>数据集状态与导出范围</h2><p>只导出当前有明确状态的图片；未标注图片不会生成伪造标签。</p></div></div>
        <div class="export-ready ${complete ? "ok" : "warn"}">
          <span class="check-icon">${complete ? "✓" : "△"}</span>
          <div><strong>${complete ? "所有图片都有明确的人工确认状态" : "还有图片未完成确认"}</strong><p>${complete ? "可以导出完整可信标签。" : `仍有 ${s.unlabeled || 0} 张未标注、${s.draft || 0} 张模型草稿。`}</p></div>
        </div>
        <div style="margin-top:10px">
          <div class="export-stat"><span>已确认标注</span><b>${s.confirmed || 0}</b></div>
          <div class="export-stat"><span>已确认无目标（有效负样本）</span><b>${s.negative || 0}</b></div>
          <div class="export-stat"><span>草稿（需明确选择才会导出）</span><b>${s.draft || 0}</b></div>
          <div class="export-stat"><span>未标注（不导出）</span><b>${s.unlabeled || 0}</b></div>
        </div>
        <div class="field" style="margin-top:12px">
          <span class="field-label">导出范围</span>
          <div class="scope-options">
            <label class="radio-row"><input type="radio" name="exportScope" value="confirmed" ${state.exportIncludeDrafts ? "" : "checked"}><span><strong>仅已确认（推荐）</strong><span>已确认标注 + 已确认无目标。可安全用于训练和评估。</span></span></label>
            <label class="radio-row"><input type="radio" name="exportScope" value="drafts" ${state.exportIncludeDrafts ? "checked" : ""}><span><strong>已确认 + 草稿（检查包）</strong><span>草稿会单独放入 draft 目录或 draft.json，不要不检查就直接训练。</span></span></label>
          </div>
        </div>
        <div class="export-target-line">本次将导出 <b>${exportCount}</b> 张图片的标注 · <span>${esc(selectedFormat.label)}</span></div>
        <div class="field" style="margin-top:14px">
          <span class="field-label">写入方式</span>
          <div class="scope-options">
            <label class="radio-row"><input type="radio" name="exportLayout" value="direct" ${direct ? "checked" : ""}><span><strong>直接写入所选文件夹</strong><span>标注和清单直接写到所选目录下的 <code>labels/confirmed</code>、<code>annotations</code>、<code>data.yaml</code> 等位置；已有同名文件会在覆盖前弹窗确认，其他旧文件不会自动清理。</span></span></label>
            <label class="radio-row"><input type="radio" name="exportLayout" value="subfolder" ${direct ? "" : "checked"}><span><strong>在所选文件夹中新建子文件夹</strong><span>自动创建 <code>项目名_时间戳_范围_格式</code> 子文件夹，不覆盖已有文件。</span></span></label>
          </div>
        </div>
        <div class="field" style="margin-top:15px">
          <label for="exportPath">${direct ? "标注输出文件夹" : "父文件夹"}</label>
          <div class="inline-form export-path-row">
            <input class="input" id="exportPath" type="text" value="${esc(state.exportPath)}" placeholder="${direct ? "例如 D:\\my_dataset 或 D:\\annotations" : "例如 D:\\exports\\my_dataset"}" autocomplete="off">
            <button type="button" class="icon-btn" data-action="pick-export-folder" title="选择导出文件夹" aria-label="选择导出文件夹">${icon("folder")}</button>
            <button type="button" class="icon-btn" data-action="open-export-folder" title="在文件管理器中打开" aria-label="打开导出文件夹">${icon("folderOpen")}</button>
            <button type="button" class="btn btn-primary" data-action="export-folder" ${exportCount > 0 && !state.exporting ? "" : "disabled"}>${state.exporting ? "正在导出…" : direct ? "写入所选文件夹" : "导出到新子文件夹"}</button>
          </div>
          <small>${direct ? "标注和清单会直接写入这个文件夹。点击导出后会再次确认覆盖同名文件；文件写入运行后端的这台电脑。" : "填写父文件夹的绝对路径。系统会自动在其中创建一个带项目名、时间戳和格式的新子文件夹，不会覆盖已有导出。文件写入运行后端的这台电脑。"}</small>
        </div>
        ${state.exportResult ? `<div class="export-result"><div><strong>${esc(state.exportResult.format_label)} 已导出</strong><code>${esc(state.exportResult.path)}</code><span>${state.exportResult.counts.exported_images} 张图片的标注 · ${state.exportResult.files} 个文件 · ${state.exportResult.mode === "direct" ? `直接写入${state.exportResult.overwritten ? `（覆盖 ${state.exportResult.overwritten} 个同名文件）` : ""}` : "新建子文件夹"}</span></div><button type="button" class="btn btn-sm" data-action="copy-export-path">复制路径</button></div>` : ""}
        <div class="export-download-row">
          <div><strong>或下载 ZIP</strong><span>打包当前格式与范围。浏览器会把 ZIP 保存到默认下载目录。</span></div>
          <button type="button" class="btn" data-action="export-zip" ${exportCount > 0 ? "" : "disabled"}>下载 ZIP</button>
        </div>
        <div class="formula"><strong>导出前记住</strong><br>YOLO / Pascal VOC / COCO 的类别编号都按当前类别顺序生成，项目内类别标识保持稳定。<br>“机器接受”的图片来自批量接受操作，manifest.json 会保留模型来源。</div>
      </section>
      <section class="card card-pad">
        <div class="section-head"><div><h2>${esc(selectedFormat.label)} 会生成什么</h2><p>目录结构与 已确认 / 草稿 的分离方式。</p></div></div>
        <div class="check-list">
          ${(formatDetails[state.exportFormat] || []).map((line) => `<div class="check-item"><span class="check-icon">✓</span><span>${line}</span></div>`).join("")}
          <div class="check-item"><span class="check-icon">✓</span><span><b>manifest.json</b>：每张图片的状态、来源、划分、框数和标注文件，可用于追溯。</span></div>
          <div class="check-item"><span class="check-icon">✓</span><span><b>README.txt / NOT_READY.txt</b>：说明当前包是否完整，以及如何读取。</span></div>
          <div class="check-item warn"><span class="check-icon">△</span><span>导出只包含标注与清单，<b>不包含图片</b>。使用 TXT 格式时，请按 data.yaml 的约定另放 images/{train,val,test}。</span></div>
        </div>
        <div class="note-box" style="margin-top:15px"><strong>关于“全部标完”</strong><br>只有未标注和草稿都处理完之后，这里才会提示数据完整。模型草稿可以帮助减少工作量，但在没有人工确认前，它们不应被当作完整训练集。</div>
      </section>
    </div>
  </div>`;
}

function renderExportView() {
  $("main").innerHTML = exportViewHtml();
}

async function openExportView() {
  const token = ++state.viewToken;
  try {
    await refreshProjectState();
  } catch (error) {
    showToast(error.message, "error");
  }
  if (token !== state.viewToken || state.view !== "export") return;
  renderExportView();
}

function exportScopeAndFormat() {
  return { includeDrafts: state.exportIncludeDrafts, format: state.exportFormat };
}

async function downloadExport() {
  const { includeDrafts, format } = exportScopeAndFormat();
  if (includeDrafts) {
    const ok = await confirmDialog({
      title: "下载包含模型草稿的检查包？",
      text: "草稿不是已确认标注。它们会在包内单独放入 draft 目录或 draft.json，manifest 中也会标明状态。请不要把整个包当作人工确认的数据集直接训练。",
      okLabel: "仍要下载",
    });
    if (!ok) return;
  }
  window.location.href = `${API}/projects/${state.projectId}/export?format=${encodeURIComponent(format)}&include_drafts=${includeDrafts ? "true" : "false"}`;
  showToast("下载已开始，请查看浏览器下载列表");
}

async function exportToFolder() {
  if (state.exporting) return;
  const pathValue = ($("exportPath")?.value || state.exportPath || "").trim();
  if (!pathValue) {
    showToast("请先填写导出文件夹路径，例如 D:\\exports", "error");
    const input = $("exportPath");
    if (input) input.focus();
    return;
  }
  state.exportPath = pathValue;
  localStorage.setItem("studio.exportPath", pathValue);
  const { includeDrafts, format } = exportScopeAndFormat();
  const direct = Boolean(state.exportDirect);
  const notices = [];
  if (direct) {
    notices.push(`将直接写入所选文件夹：\n${pathValue}\n\n该文件夹中已有的同名标注、data.yaml、classes.txt、README/NOT_READY 和 manifest.json 会被覆盖；不是本次导出生成的旧文件不会被删除。\n\n请确认这是正确的标注输出目录。`);
  }
  if (includeDrafts) {
    notices.push("草稿不会被视为已确认标注。导出时会把它们放在独立的 draft 目录或 draft.json 中，但请只拿已确认部分训练。");
  }
  if (notices.length) {
    const ok = await confirmDialog({
      title: direct ? "直接写入所选文件夹？" : "把草稿一起导出到文件夹？",
      text: notices.join("\n\n"),
      okLabel: direct ? (includeDrafts ? "确认覆盖并导出（含草稿）" : "确认覆盖并导出") : "继续导出",
      tone: direct ? "danger" : "primary",
    });
    if (!ok) return;
  }
  state.exporting = true;
  state.exportResult = null;
  renderExportView();
  try {
    const res = await pj("/export-folder", {
      method: "POST",
      body: {
        path: pathValue,
        format,
        include_drafts: includeDrafts,
        mode: direct ? "direct" : "subfolder",
        overwrite: direct,
      },
    });
    state.exportResult = res;
    if (res.mode === "direct") {
      showToast(`已把 ${res.counts.exported_images} 张图片的 ${res.format_label} 标注直接写入所选文件夹${res.overwritten ? `（覆盖 ${res.overwritten} 个同名文件）` : ""}`, "success");
    } else {
      showToast(`已导出 ${res.counts.exported_images} 张图片的 ${res.format_label} 标注到新建子文件夹`, "success");
    }
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    state.exporting = false;
    if (state.view === "export") renderExportView();
  }
}

async function copyExportPath() {
  const value = state.exportResult?.path;
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    showToast("导出路径已复制", "success");
  } catch (error) {
    showToast("浏览器不允许自动复制，请手动选中路径复制", "error");
  }
}

async function pickExportFolder() {
  const path = await pickFolderPath("选择导出文件夹", state.exportPath || "");
  if (!path) return;
  state.exportPath = path;
  localStorage.setItem("studio.exportPath", path);
  state.exportResult = null;
  if (state.view === "export") renderExportView();
}

async function openExportFolder() {
  const path = (($("exportPath")?.value || state.exportPath || "") + "").trim();
  if (!path) {
    showToast("请先选择导出文件夹", "error");
    return;
  }
  state.exportPath = path;
  localStorage.setItem("studio.exportPath", path);
  await openFolderPath(path);
}

function openImportAnnotationsModal() {
  const root = $("modalRoot");
  let busy = false;
  let pickBusy = false;
  const close = () => {
    if (busy) return;
    root.innerHTML = "";
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (event) => {
    if (event.key === "Escape") close();
  };
  root.innerHTML = `<div class="modal-backdrop" data-import-backdrop>
    <form class="modal-card import-card" id="importAnnotationsForm" novalidate>
      <button type="button" class="modal-close" data-import-cancel aria-label="关闭">×</button>
      <p class="eyebrow">IMPORT ANNOTATIONS</p>
      <h3>导入已有标注</h3>
      <p class="modal-desc">把已有的 YOLO TXT、Pascal VOC XML 或 COCO JSON 标注导入当前项目。图片需要已经导入，并按图片 ID、原始文件名或唯一文件名主干匹配。</p>
      <div class="modal-fields">
        <div class="field">
          <label for="importAnnotationsPath">标注文件夹或单个标注文件</label>
          <div class="inline-form path-picker-row">
            <input class="input" id="importAnnotationsPath" type="text" placeholder="例如 D:\\dataset\\labels" autocomplete="off">
            <button type="button" class="icon-btn" id="importPickFolder" title="选择标注文件夹" aria-label="选择标注文件夹">${icon("folder")}</button>
          </div>
          <small>支持本系统导出的完整文件夹、增量保存文件夹，以及常见 YOLO / Pascal VOC / COCO 标注目录。</small>
        </div>
        <div class="form-grid">
          <div class="field">
            <label for="importAnnotationsFormat">标注格式</label>
            <select class="input" id="importAnnotationsFormat">
              <option value="auto">自动识别</option>
              <option value="txt">TXT · YOLO</option>
              <option value="xml">XML · Pascal VOC</option>
              <option value="json">JSON · COCO</option>
            </select>
          </div>
          <div class="field">
            <span class="field-label">重复图片处理</span>
            <label class="check-row"><input type="checkbox" id="importOverwrite"><span>覆盖已有标注和草稿</span></label>
            <small>默认只补充当前还没有标注的图片。</small>
          </div>
        </div>
        <div class="note-box"><strong>导入规则</strong><br>有框的文件默认写为“已确认”，空标签写为“已确认无目标”；如果标注包含本系统的清单且原状态是草稿，会保留为草稿。文件中出现的缺失类别会按名称自动创建；未出现在文件中的图片不受影响。</div>
      </div>
      <div class="modal-actions">
        <button type="button" class="btn btn-ghost" data-import-cancel>取消</button>
        <button type="submit" class="btn btn-primary" id="importAnnotationsSubmit">开始导入</button>
      </div>
    </form>
  </div>`;
  document.addEventListener("keydown", onKey);
  const form = $("importAnnotationsForm");
  const pathInput = $("importAnnotationsPath");
  const pickButton = $("importPickFolder");
  const formatSelect = $("importAnnotationsFormat");
  const overwriteInput = $("importOverwrite");
  const submitButton = $("importAnnotationsSubmit");
  const cancelButtons = Array.from(root.querySelectorAll("[data-import-cancel]"));
  const backdrop = root.querySelector("[data-import-backdrop]");

  backdrop.addEventListener("mousedown", (event) => {
    if (event.target === event.currentTarget) close();
  });
  cancelButtons.forEach((button) => button.addEventListener("click", close));
  pickButton.addEventListener("click", async () => {
    if (pickBusy || busy) return;
    pickBusy = true;
    pickButton.disabled = true;
    try {
      const selected = await pickFolderPath("选择标注文件夹", pathInput.value.trim());
      if (selected) pathInput.value = selected;
    } finally {
      pickBusy = false;
      pickButton.disabled = false;
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy) return;
    const pathValue = pathInput.value.trim();
    if (!pathValue) {
      showToast("请填写或选择标注文件夹", "error");
      pathInput.focus();
      return;
    }
    busy = true;
    pathInput.disabled = true;
    formatSelect.disabled = true;
    overwriteInput.disabled = true;
    pickButton.disabled = true;
    cancelButtons.forEach((button) => { button.disabled = true; });
    submitButton.disabled = true;
    submitButton.textContent = "正在导入…";
    let result = null;
    try {
      result = await pj("/annotations/import", {
        method: "POST",
        body: {
          path: pathValue,
          format: formatSelect.value,
          overwrite: overwriteInput.checked,
        },
      });
    } catch (error) {
      showToast(error.message, "error");
      busy = false;
      pathInput.disabled = false;
      formatSelect.disabled = false;
      overwriteInput.disabled = false;
      pickButton.disabled = false;
      cancelButtons.forEach((button) => { button.disabled = false; });
      submitButton.disabled = false;
      submitButton.textContent = "开始导入";
      return;
    }
    busy = false;
    close();
    const keepId = state.current?.id || null;
    const fallback = state.currentIndex;
    await refreshProjectState();
    if (!state.activeClassKey && state.classes.length) state.activeClassKey = state.classes[0].key;
    if (state.view === "label" || state.view === "review") {
      await loadLabelListAndSelect({ keepId, fallbackIndex: fallback });
    }
    const lines = [
      `识别格式：${String(result.format || "").toUpperCase()}`,
      `已导入 ${result.imported} 张图片（已确认 ${result.imported_confirmed}，无目标 ${result.imported_negative}，草稿 ${result.imported_draft}）`,
      `跳过已有标注 ${result.skipped_existing} 张，未匹配 ${result.unmatched} 项`,
    ];
    if (result.added_classes?.length) lines.push(`自动新增类别：${result.added_classes.join("、")}`);
    if (result.warnings?.length) {
      lines.push("", "提示：", ...result.warnings.slice(0, 6));
    }
    await showNoticeModal("标注导入完成", lines.join("\n"));
  });
}

// ---------------------------------------------------------------------------
// View switching and binding
// ---------------------------------------------------------------------------

async function showView(view) {
  if (!state.projectId) return;
  if (state.loadingView) {
    state.pendingView = view;
    return;
  }
  state.pendingView = null;
  if (state.immersiveOpen) closeImmersive({ restoreLabel: false });
  if (state.view === view && !["label", "review"].includes(view)) {
    // Re-clicking the current tab refreshes that view.
  }
  state.loadingView = true;
  try {
    if ((state.view === "label" || state.view === "review") && state.current) {
      try {
        await leaveCurrentImage();
      } catch (error) {
        return;
      }
    }
    if (state.view === "augment") {
      clearTimeout(state.augmentPreviewTimer);
      state.augmentPreviewTimer = null;
      if (!state.augmentSaved) await flushAugmentConfig();
    }
    if (state.classDeleteMode) {
      state.classDeleteMode = false;
      state.classDeleteSelected = new Set();
    }
    disposeEditor();
    state.view = view;
    if (view === "label") {
      state.filter = "all";
      state.page = 1;
      state.current = null;
      state.imagesData = null;
    } else if (view === "review") {
      state.filter = "draft";
      state.page = 1;
      state.current = null;
      state.imagesData = null;
    }
    updateNavUI();
    renderTopbar();
    renderJobBar();
    if (view === "label" || view === "review") {
      await loadLabelListAndSelect({ fallbackIndex: 0 });
    } else if (view === "train") {
      await openTrainView();
    } else if (view === "augment") {
      await openAugmentView();
    } else if (view === "predict") {
      await openPredictView();
    } else if (view === "export") {
      await openExportView();
    }
  } finally {
    state.loadingView = false;
    const pending = state.pendingView;
    state.pendingView = null;
    if (pending && pending !== state.view && state.projectId) {
      showView(pending).catch(() => {});
    }
  }
}

async function selectProjectById(projectId) {
  if (!projectId || projectId === state.projectId) return;
  try {
    await enterProject(projectId);
  } catch (error) {
    showToast(error.message, "error");
  }
}

function cycleClass(delta) {
  if (!state.classes.length) return;
  if (state.editor && state.editor.selectedIndex >= 0) {
    const box = state.editor.boxes[state.editor.selectedIndex];
    let idx = state.classes.findIndex((c) => c.key === box.class_id);
    idx = (idx + delta + state.classes.length) % state.classes.length;
    selectClassChip(state.classes[idx].key);
  } else {
    let idx = state.classes.findIndex((c) => c.key === state.activeClassKey);
    idx = (idx + delta + state.classes.length) % state.classes.length;
    selectClassChip(state.classes[idx].key);
  }
}

const GUIDE_SECTIONS = [
  { id: "quick", label: "五分钟上手" },
  { id: "label", label: "标注工作台" },
  { id: "augment", label: "数据增强" },
  { id: "train", label: "训练与模型" },
  { id: "predict", label: "批量预标" },
  { id: "review", label: "复查队列" },
  { id: "export", label: "导出数据集" },
  { id: "faq", label: "快捷键与排错" },
];

function guideSectionHtml(id, title, tag, body) {
  return `<article class="guide-section" id="guide-${id}">
    <p class="eyebrow">${esc(tag)}</p>
    <h3>${esc(title)}</h3>
    ${body}
  </article>`;
}

function tutorialHtml() {
  const sections = [
    guideSectionHtml("quick", "五分钟走通完整流程", "QUICK START", `
      <div class="guide-callout"><strong>核心节奏：</strong>先人工确认一小批种子图片 → 增强并训练 → 用模型给剩余图片画草稿 → 只把不确定的草稿交给人复查 → 把新确认的图片加入下一轮训练。</div>
      <ol class="guide-steps">
        <li><b>新建项目</b>，点击“＋ 类别”添加 1–3 个目标类别。类别名要明确、互斥。</li>
        <li><b>导入图片</b>：可点“＋ 图片”在浏览器中选择文件上传；也可点击带文件夹图标的“图片文件夹”，在弹出的系统文件夹选择窗口里直接挑选本机图片文件夹（导入任务会复制图片到项目目录）。如果已经有 TXT / XML / JSON 标注，再点“导入标注”按文件名匹配到当前图片。</li>
        <li>在“标注工作台”画框，点击 <b>确认标注</b>；确实没有目标的图片点击 <b>确认无目标</b>。至少确认 5 张，并且让验证集有带框图片。</li>
        <li>打开“数据增强”，选一个预设并按需拖动滑块微调；在“训练与模型”里选择权重，点击 <b>开始训练</b>。</li>
        <li>训练完成后在模型记录中点击 <b>用它预标</b>，先用少量试跑，再预标剩余图片。</li>
        <li>打开“复查队列”处理草稿：检查、修改，再确认。高置信草稿可以设置阈值后批量接受。</li>
        <li>把新确认的图片带上，继续下一轮训练，直到没有未标注和待复查草稿。</li>
        <li>在“导出数据集”选择 TXT / XML / JSON，填写本机路径直接导出到文件夹，或下载 ZIP。</li>
      </ol>
      <p class="guide-muted">提示：100 张只是启动预算，不是保证。类别覆盖、尺度和背景的多样性，比单纯凑数量更重要。</p>`),
    guideSectionHtml("label", "标注工作台", "LABEL", `
      <h4>界面与状态</h4>
      <p>左侧是图片库和筛选项；中间是画布与类别条；右侧是当前图片的标注状态和标注框列表。顶部始终显示图片总数、已确认、草稿和未标注数量。</p>
      <div class="guide-state-row">
        <span class="tag gray">未标注</span><span>还没有任何标注</span>
        <span class="tag amber">模型草稿</span><span>模型给出，尚未人工确认</span>
        <span class="tag green">已确认</span><span>人工确认或批量接受，可进入训练</span>
        <span class="tag green">无目标</span><span>人工确认没有目标，是有效负样本</span>
      </div>
      <h4>画框与修改</h4>
      <ul class="guide-list">
        <li><b>画新框：</b>先在类别条点选一个类别，然后在图片空白处按住鼠标拖拽，松开即可添加。</li>
        <li><b>选中与移动：</b>单击标注框选中，按住框内部拖动可以移动。</li>
        <li><b>缩放：</b>选中框后，拖拽四个角的控制点改变大小。</li>
        <li><b>改类别：</b>保持框选中，点击顶部类别条中的目标类别；也可按 <kbd>Q</kbd> / <kbd>E</kbd> 切换。</li>
        <li><b>删除：</b>选中框后按 <kbd>Space</kbd>（也支持 Delete / Backspace），或点击右侧标注框列表里的 ×。</li>
        <li><b>模型草稿：</b>改框或改类别后，该框的旧模型置信度会被移除，不能参与批量接受；需要你明确点击确认。</li>
      </ul>
      <h4>保存与确认</h4>
      <p>修改会在停笔约 0.7 秒后自动保存为草稿/更新当前状态。自动保存不等于确认：确认标注只表示当前有框，确认无目标会把空标签作为负样本。画布底部会显示“已保存 / 保存中 / 有未保存修改”。</p>
      <h4>沉浸标注</h4>
      <p>点击画布上方的 <b>沉浸标注</b> 进入全屏工作区，右侧显示已标注数量、总进度和当前第几张。滚轮会围绕指针放大 / 缩小，画布尺寸始终按原图长宽比同步计算，放大不会拉伸变形；放大后仍可直接画框、移动和调整四角，保存的坐标仍是原图比例。</p>
      <ul class="guide-list">
        <li><b>平移与还原：</b>按住鼠标中键拖动，或使用滚动条；双击画布、点击“适应窗口”可还原到初始大小。</li>
        <li><b>全屏与退出：</b>顶部“全屏”切换浏览器全屏；“退出沉浸”或 <kbd>Esc</kbd> 返回普通工作台。</li>
        <li><b>连续标注：</b>右侧“上一张 / 下一张”和 <kbd>A</kbd> / <kbd>D</kbd> 可跨页切换；确认、无目标、撤回和类别切换（<kbd>Q</kbd> / <kbd>E</kbd>）在沉浸模式下同样有效。</li>
      </ul>
      <h4>导入已有标注</h4>
      <p>点击画布上方的 <b>导入标注</b>，选择 TXT（YOLO）、XML（Pascal VOC）或 COCO JSON 标注所在的文件夹，图片需要已经导入当前项目。系统会先按图片 ID、原始文件名、唯一文件名主干匹配，再导入框。</p>
      <ul class="guide-list">
        <li>标注里的类别名称不存在时会自动创建；已有同名类别会复用。</li>
        <li><b>TXT 没有提供 class.txt / classes.txt 时也能导入：</b>项目里已有类别就先按索引使用已有名称，缺少的名称自动命名为“类别1”“类别2”…；导入完成后这些类别会立即出现在类别条（#classRow）里，可以直接用来画框和改类。</li>
        <li>默认只补充当前“未标注”的图片，不覆盖已有标注或草稿；勾选“覆盖已有标注和草稿”才会替换。</li>
        <li>没有空值和注释说明时，有框文件按已确认导入，空标签按“已确认无目标”导入；如果包含本系统导出的清单且原状态是草稿，会保留为草稿。</li>
        <li>导入完成后会弹出结果，说明导入、跳过、未匹配数量以及新增类别。</li>
      </ul>
      <h4>自动保存到文件夹（边标边存）</h4>
      <p>在类别条下方找到“自动保存”栏。点击文件夹图标会打开这台电脑的文件夹选择窗口；选择文件夹并选定 TXT / XML / JSON 后，每当你切换到上一张或下一张（A / D、左右按钮、点击列表、切换筛选/分页/视图），当前图片就会自动写入该文件夹。点击右边的打开文件夹图标可以直接在资源管理器中查看。</p>
      <ul class="guide-list">
        <li>自动写入的文件以原图文件名命名，例如 <code>road_001.txt</code> / <code>road_001.xml</code> / <code>road_001.json</code>。</li>
        <li>选择文件夹后会立即写入 <code>class.txt</code> 和 <code>classes.txt</code>，并随每次同步、新增/改名/删除类别自动更新，始终保持与当前类别顺序一致。</li>
        <li>建议选择空文件夹或专用输出文件夹；同名文件会在下次保存时被更新。</li>
        <li>文件夹里的 <code>autosave_manifest.json</code> 记录每张图的状态（草稿 / 已确认 / 无目标）与类别顺序；草稿也会写入以便不丢工作，但不要未检查就把整个文件夹用于正式训练。</li>
        <li>没有标注的图片不会被写入文件；切换类型后旧类型文件不会自动删除，点 × 可关闭自动保存。</li>
      </ul>
      <h4>批量删除类别</h4>
      <p>点击类别条上的 <b>批量删除</b> 进入多选模式：此时画布暂时不可编辑，点击要删除的类别（可多选，再点一次取消），然后点 <b>删除所选（N）</b> 并确认。删除后：</p>
      <ul class="guide-list">
        <li>所有图片中属于这些类别的标注框都会被移除，剩余类别按原顺序连续编号。</li>
        <li>如果某张已确认或草稿图片因此没有任何框，它会改回“未标注”；已确认无目标保持不变。</li>
        <li>至少保留一个类别；只有一个类别时按钮会拒绝操作。按 <kbd>Esc</kbd> 或“取消”退出删除模式。</li>
        <li>删除前系统会自动把当前类别和全部标注备份到项目 <code>backups</code> 目录（<code>before_delete_classes_*.json</code>）。该操作不能用 Ctrl+Z 撤回。</li>
      </ul>
      <h4>快捷键</h4>
      <table class="guide-table"><tbody>
        <tr><td><kbd>A</kbd> / <kbd>D</kbd></td><td>上一张 / 下一张图片</td></tr>
        <tr><td><kbd>Q</kbd> / <kbd>E</kbd></td><td>未选中框时切换绘制类别；已选中框时切换该框类别</td></tr>
        <tr><td><kbd>Space</kbd> / <kbd>Delete</kbd></td><td>删除选中的标注框</td></tr>
        <tr><td><kbd>Ctrl</kbd> + <kbd>Z</kbd></td><td>撤回当前图片上一步框编辑（画框、移动、缩放、改类别、删除）</td></tr>
        <tr><td><kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>Z</kbd> / <kbd>Ctrl</kbd> + <kbd>Y</kbd></td><td>重做刚才撤回的操作</td></tr>
        <tr><td><kbd>Esc</kbd></td><td>关闭当前弹窗 / 教程 / 沉浸标注；批量删除模式下退出删除模式</td></tr>
      </tbody></table>`),
    guideSectionHtml("augment", "数据增强", "AUGMENT", `
      <h4>一套方案，两种用法</h4>
      <p>项目只维护<b>一套增强方案</b>：不导出时，训练任务在内部按当前方案准备增强训练数据，这就是在线增强；点击导出时，同一套参数生成图片和 Pascal VOC XML 写进文件夹，这就是离线数据。训练和导出共用同一份 24 项参数、份数模式和随机种子，名称也会写入模型记录或导出 summary。验证集和测试集永远不参与。</p>
      <h4>方案卡片与自定义方案</h4>
      <p>“选择增强方案”区域是一排 <code>button.preset-card</code> 卡片：四个内置方案（标准增强、轻量增强、几何增强、关闭增强）加自定义方案。点击任意卡片即切换整套参数，卡片右上角圆点表示当前选中。</p>
      <ul class="guide-list">
        <li><b>＋ 自定义方案：</b>预设网格末尾多了一张虚线卡片。点击后弹出命名框，把当前调好的 24 项参数保存成新的自定义方案卡片，并自动成为当前方案。</li>
        <li><b>微调：</b>参数修改约 0.5 秒后自动保存。选中的是内置方案时，修改后的工作参数会显示为“自定义 · 原预设名”，不会覆盖内置默认值；点击“恢复当前预设默认”可还原。</li>
        <li><b>自定义方案自动保存：</b>选中自定义方案后，任何参数修改都会直接写回这张卡片。参数区右上角显示“已自动保存到自定义方案”。</li>
        <li><b>重命名 / 删除：</b>选中自定义方案后，参数区右上角会出现“重命名方案”“删除方案”。删除只移除这张方案卡片，不删除项目图片、标注、其他方案或已经导出的文件；当前会切回基础预设默认值。</li>
        <li><b>训练时在线应用：</b>不导出直接开始训练时，训练任务会在项目的 <code>runs</code> 目录内部按当前方案生成增强训练副本，计算时使用同一套几何/颜色/Mosaic 规则；不会往你的导出文件夹写图片。验证集和测试集不增强。</li>
        <li>内置方案之间切换会加载各自的默认参数；自定义方案之间切换会恢复该卡片保存的参数。</li>
      </ul>
      <h4>微调增强参数（几何能力参考 data-aug-tool）</h4>
      <p>这是唯一的一套参数编辑区：当前方案的 24 项参数都在这里，修改后训练和导出都会使用。几何能力来自参考工具：</p>
      <h4>概率占比大条</h4>
      <p>参数卡片顶部是一条 78px 高的加粗分段横条，8 个增强类别都在这条上，合计固定为 100%：<b>水平翻转、垂直翻转、旋转、缩放、调节（色相+饱和度+亮度）、裁剪、Mosaic、随机擦除</b>。没有“未分配”段。标准增强为 25 / 0 / 5 / 15 / 15 / 5 / 25 / 10（%）。</p>
      <ul class="guide-list">
        <li><b>拖动节点：</b>只在左右相邻两项之间转移占比，合计始终 100%；拖动按 1% 步进。聚焦节点后，<kbd>←</kbd> / <kbd>→</kbd> 每次微调 1%，<kbd>Home</kbd> / <kbd>End</kbd> 到边界。</li>
        <li><b>0% 也不会挤在一起：</b>每段都保留约 30–46px 的最小可视宽度，两个相邻节点不会重叠；把某项拖到 0% 后，仍可抓住节点把它重新拉出来。</li>
        <li><b>两种份数模式：</b>下方“每张图增强几张”区域可选“固定份数”或“按有占比类别逐项各增强 1 份”。固定份数给每张原图固定 N 份，8 个类别按占比作为概率独立触发（可叠加）；若一份中 8 项都没触发，则按非零占比权重补抽一项，保证至少有一项增强。按有占比类别模式会让每个非零项各生成 1 份（1% 也算），不按概率抽样，每份只做对应类别。</li>
        <li><b>任意角度旋转：</b>它是条外的全局开关，不属于这 8 项；开启后，无论哪种份数模式，都会对每份增强副本附加一次按范围随机的任意角度旋转。</li>
        <li>20 项其他参数仍在下方：任意角度旋转开关、角度范围/分布/填充、缩放范围、裁剪范围、HSV 幅度、擦除块数与面积。</li>
      </ul>
      <h4>几何与像素参数</h4>
      <ul class="guide-list">
        <li><b>任意角度旋转：</b>设置最小/最大旋转角（-180°~180°），角度可“随机分布”或“平均分布”；后者把角度范围均匀分摊到本次全部增强图。</li>
        <li><b>旋转：</b>概率大条中简称为“旋转”；按概率随机选择 90°/180°/270° 整倍数做无损旋转，框精确变换。</li>
        <li><b>水平 / 垂直翻转：</b>由概率大条控制，分别按概率执行。</li>
        <li><b>缩放：</b>由占比条控制是否触发及频率；触发时在 <code>scale_min</code> 到 <code>scale_max</code> 之间取倍数，放大后居中裁剪，缩小后居中填充，结果保持原图尺寸。</li>
        <li><b>裁剪：</b>由占比条控制；触发时按 <code>crop_min</code>~<code>crop_max</code> 随机裁出区域并缩回原尺寸；完全在区域外的框丢弃，部分出界的框裁剪并写入 <code>truncated=1</code>。</li>
        <li><b>旋转填充：</b><code>constant</code> 用 <code>border_value</code> 灰度纯色填充，<code>reflect</code> 用边缘反射。</li>
        <li><b>调节：</b>由占比条控制是否触发；触发时按下方设置好的色相/饱和度/亮度幅度三项一起随机调整。Mosaic 与随机擦除同样由占比条控制。</li>
      </ul>
      <p><b>随机擦除的面积怎么调：</b>触发擦除后，默认画 2 个灰色遮挡块；每块面积占整张图的 0.2%–2%（不是边长比例），长宽比随机。下方“擦除块数”“单块最小擦除面积”“单块最大擦除面积”可调；块数 1–8，面积 0.1%–30%，最小值不能大于最大值。填充色取图片平均色后压暗，只改图像像素，不移动也不删除标注框。增大面积或块数前先看效果预览，避免把目标整块遮掉。</p>
      <p>固定份数模式的执行顺序：Mosaic（触发时前置）→ 全局任意角度旋转（开启时）→ 旋转 → 水平/垂直翻转 → 缩放 → 裁剪 → 调节 → 随机擦除；按有占比类别逐项模式则每份只做对应类别，再附加全局任意角度旋转（如开启）。任意角度旋转对图像和框使用同一个仿射矩阵，框取变换后四角的外接矩形。统一方案不包含 MixUp。</p>
      <h4>高级参数 JSON 与预览</h4>
      <ul class="guide-list">
        <li>参数区底部折叠的“高级：查看 / 编辑参数 JSON”是辅助入口，包含 <code>name</code>、<code>preset</code>、<code>copies</code>、<code>copies_mode</code>、<code>seed</code> 和完整 <code>params</code>（24 项）。可直接修改后点 <b>应用参数 JSON</b>；不会在你输入时自动保存。</li>
        <li>保存成卡片的主入口是预设网格里的 <b>＋ 自定义方案</b>；不是 JSON 文本框。JSON 适合高级批量修改和把参数发给我。</li>
        <li>只接受参数表中的键、布尔值和选项；角度/缩放/裁剪范围的最小值不能大于最大值；8 项占比合计必须为 100%（或全为 0 表示关闭概率增强），非法值会报错拒绝。</li>
        <li><b>复制参数 JSON</b> 会把当前参数连同方案名复制到剪贴板，可以把这段 JSON 发给我按同一份参数重新增强。</li>
        <li>固定份数模式预览通常有三张：全部非零类别强制触发示例、按概率真实抽样、Mosaic 组合（开启 Mosaic 且源图足够时）。按有占比类别逐项模式则最多展示 4 个非零类别的逐项效果，每张只做该类（以及全局任意角度旋转）。预览不入库、不是最终输出，也不等于已经导出。</li>
      </ul>
      <h4>导出增强数据集（离线）</h4>
      <p>不导出时，上方方案用于训练在线增强；在“导出增强数据集（离线）”卡片里点击 <b>导出增强数据集</b>，才会生成图片文件。“增强后保存路径”默认是当前项目目录下的 <code>augmented</code> 文件夹，可用输入框修改或点击文件夹图标选择。选择份数模式：<b>固定份数</b>（1–10 份，按占比概率抽取）或 <b>按有占比类别逐项各增强 1 份</b>（每个非零类别一份，1% 也纳入），再设置随机种子（默认 20261230）后点击导出：后台任务会在所选路径里新建 <code>项目名_方案名_时间戳</code> 子文件夹，不会覆盖已有导出。自定义方案会直接用卡片名作为“方案名”。</p>
      <ul class="guide-list">
        <li>处理范围：已确认且带标注框的训练集图片；尚未划分数据时使用全部已确认带框图。无框图、草稿和未标注图不参与。</li>
        <li>输出：<code>images/</code> 图片、<code>labels/</code> Pascal VOC XML 标注、<code>classes.txt</code>、<code>summary.json</code>、<code>manifest.csv</code>、<code>README.txt</code>。summary 记录完整参数、份数模式、非零类别与随机种子；manifest 的 <code>category</code> 列记录按类别模式的类别键，<code>ops</code> 列记录实际执行的变换和数值。</li>
        <li>每张原图自身也会保留在输出中；总图片数/标签数 = 原图数 ×（1 + 每张原图实际增强份数）。固定份数为所选 N；按类别逐项模式为非零类别数。</li>
        <li>命令行：<code>python -m studio.offline_augment --source ... --output-parent ... --params-file my_params.json --copies-mode active_categories</code> 可直接消费与页面复制内容相同的 JSON。</li>
      </ul>
      <div class="guide-callout"><strong>重要：</strong>训练和导出共用同一套方案；不导出时用于训练在线增强，导出后生成离线图片/标签。增强只作用于训练集，验证集和测试集保持原图。增强不会增加真实的独立样本，也不能让模型认识从未标注过的新类别。</div>`),
    guideSectionHtml("train", "训练与模型", "TRAIN", `
      <h4>训练前检查</h4>
      <p>“已确认”只统计人工确认和无目标图片，模型草稿不会进入训练。至少需要 5 张已确认图片，并且训练集、验证集里都要有带框图片；首次训练会固定训练 / 验证 / 测试划分，后续新增图片沿用已有划分。红色提示必须处理，黄色提示表示结果可能不可靠。</p>
      <h4>选择初始权重</h4>
      <ul class="guide-list">
        <li><b>YOLO26n / s / m：</b>新一代检测模型，先用 n 验证流程，样本更多或追求精度时再试 s / m。</li>
        <li><b>YOLO11n / s、YOLOv8n / s / m：</b>经典可选权重，可作为对比实验。</li>
        <li><b>首次使用自动下载：</b>未下载的官方权重在第一次训练时会联网获取并保存到项目目录。若下载失败，请检查网络，或手动把 .pt 放到项目根目录。</li>
        <li><b>项目已训练模型：</b>选择“项目已训练模型”可以在上一轮权重上继续训练。类别集合必须一致；新增类别后请换回官方权重。</li>
      </ul>
      <h4>配置项</h4>
      <p><b>模型名称</b>可以自己填写，例如“路口_车辆_v1”，它会显示在模型记录和预标模型列表里；留空时才自动命名为“第 N 轮”。<b>训练轮数</b>控制看到全部训练数据的次数；<b>图片尺寸</b>越大，小目标越清楚但越慢、越占显存；<b>Batch size</b>是每次迭代的图片数量。先用默认值跑通，再根据验证结果调整。增强方案按钮会跳到“数据增强”并显示当前是否为自定义参数。</p>
      <h4>任务与模型记录</h4>
      <p>训练在后台单任务队列执行，顶部任务条显示进度，可取消。成功后新增一个独立模型，保留权重、快照、增强参数和验证/测试 mAP。点击“用它预标”会进入批量预标并选中这个模型。</p>`),
    guideSectionHtml("predict", "批量预标", "PRE-LABEL", `
      <ul class="guide-list">
        <li><b>使用模型：</b>选择任意一轮训练好的模型。默认选中最近一次训练结果。</li>
        <li><b>自定义模型：</b>点击模型下拉框右侧的“自定义模型”按钮，在系统文件选择窗口中选择本机 .pt 检测权重。系统会先尝试从权重元数据中自动识别它基于 YOLO26n / YOLO11n / YOLOv8n 等哪个基础架构；如果能识别会直接显示并可以载入；如果识别不了，会弹出一个“基础架构”下拉框让你选择。模型类别按名称匹配，项目缺少的类别会自动创建。自定义模型只用于批量预标，不会出现在训练页的续训列表里。</li>
        <li><b>找开源模型：</b>右侧“找开源 YOLO 模型”搜索栏会同时查询 Ultralytics Platform、Hugging Face、Roboflow Universe、ModelScope、Kaggle Models、GitHub，以及 MMYOLO、PaddleDetection、ONNX Model Zoo、NVIDIA TAO。示例输入“鱼”会先翻译成英文并扩展相关词，再读取网页详情，卡片按相关度排序。标题保留来源网页原名（Hugging Face 模型卡 H1、Ultralytics 数据集页 H1 等）；配置 AI 后会在原名下方显示“AI 中文名”，并用中文概括网页简介。</li>
        <li><b>下载与载入：</b>在“模型下载到”设置本机绝对路径（留空使用默认目录）；点击卡片右下角“下载”会把权重保存到该路径。若下载的是 Ultralytics 兼容的目标检测 .pt，下载完成后会多出“载入预标”按钮，可直接打开自定义模型确认窗口；其他格式会标明需要转换。</li>
        <li><b>API Key 与爬虫：</b>面板右上角“API / AI 设置”固定只显示默认 DeepSeek 的 API 地址、模型名和 Key；其他 OpenAI 兼容 AI 接口以及 Hugging Face、Roboflow、ModelScope、GitHub、Kaggle 平台凭据通过“添加”按钮手动添加，不再固定显示或预填。公开 API 可用时不填 Key 也能搜索；Roboflow 搜索需要手动添加其 API Key。AI Key 用于把目标翻译成英文、扩展检索词、生成中文别名/简介和重排相关度；未配置时使用内置词典和规则。Key 只保存在后端本机 <code>studio_data/model_search_config.json</code>，不会回传到浏览器，也不会写入日志。</li>
        <li><b>处理范围：</b>“仅未标注”跳过已有草稿，适合第一次预标；“未标注 + 已有草稿”会用新模型重新预测并覆盖旧草稿，但不会覆盖已确认或无目标图片；“叠加到已有草稿”只处理已有草稿图片，配合类别勾选把第二个模型补充到已有草稿中；“全部图片（含已确认、无目标）”会把所有图片的标注与确认状态替换为模型草稿。选择“全部”会要求二次确认，并在任务开始前自动把当前全部标注备份到项目目录的 <code>backups</code> 文件夹；执行期间手动修改或确认过的图片会被跳过。</li>
        <li><b>多模型叠加：</b>先用一个模型预标（例如头盔），再把“使用模型”切换成第二个模型（例如反光背心），处理范围选择“叠加到已有草稿”，在“叠加时只写入这些类别”里只勾选第二个模型负责的类别。新模型只替换这些类别的旧模型框，其他类别框、手动修改过的框和手动框都会保留；已确认、无目标图片不会进入叠加范围。</li>
        <li><b>低置信过滤：</b>低于该值的框不会生成草稿。模型质量一般时可先调低，再在复查时筛选，不要一开始就把阈值调高到看不见框。</li>
        <li><b>草稿复查阈值：</b>任一框低于该值的草稿会被标成“低置信草稿”，在复查队列中优先出现。</li>
        <li><b>先试跑：</b>建议先点“试跑 20 张”检查框是否合理、阈值是否合适，再执行全量预标。</li>
      </ul>
      <div class="guide-callout"><strong>安全规则：</strong>预标结果全部是草稿，系统不会自动接受它们。“仅未标注”和“未标注 + 草稿”不会覆盖已确认/无目标；“叠加到已有草稿”只处理草稿，只替换勾选类别的模型框，保留其他类别和手动框；“全部”是显式的覆盖操作，开始前会备份当前标注。任务开始后被人改过或确认过的图片不会在本轮预标中被覆盖；模型没有检出目标的空结果会被标成“空结果草稿”，不会被当作负样本直接训练。<br><br>开源模型的使用受各自许可证约束（例如官方 YOLO 权重通常使用 AGPL-3.0）；下载前请查看来源页面的许可证和用途限制。</div>`),
    guideSectionHtml("review", "复查队列", "REVIEW", `
      <p>复查队列只显示草稿，并优先排列空结果和低置信草稿。高置信不等于一定正确，仍建议抽查。</p>
      <ul class="guide-list">
        <li><b>逐张复查：</b>选中草稿后，直接点击“确认标注”表示接受现有框；拖动框、改类别或删除框后，点击“确认标注”保存你的修改。</li>
        <li><b>补漏：</b>模型漏检时，在草稿图上直接补画框；模型框错得离谱时，把它删掉再画。</li>
        <li><b>确认无目标：</b>只有人工确认图片确实没有目标时才使用。空结果草稿绝不能直接批量接受。</li>
        <li><b>批量接受：</b>在复查横幅输入阈值并点击“批量接受”，只会接受所有框都有模型分数且每框都达到阈值的草稿；包含空结果或人工改过的框的图片会被跳过。</li>
        <li><b>之后：</b>被确认的图片会出现在“已确认/无目标”里，可以作为下一轮训练的新增数据。</li>
      </ul>`),
    guideSectionHtml("export", "导出数据集", "EXPORT", `
      <h4>三种格式</h4>
      <table class="guide-table"><tbody>
        <tr><td><b>TXT · YOLO</b></td><td>每张图一个 TXT；包含 <code>labels/confirmed</code>、<code>labels/draft</code>（如包含草稿）、<code>data.yaml</code>。</td></tr>
        <tr><td><b>XML · Pascal VOC</b></td><td>每张图一个 XML；包含 <code>annotations/confirmed</code>、<code>annotations/draft</code>（如包含草稿），框已换算成像素坐标。</td></tr>
        <tr><td><b>JSON · COCO</b></td><td>包含 <code>annotations/instances.json</code>；如包含草稿则改为 <code>confirmed.json</code> 与 <code>draft.json</code>。</td></tr>
      </tbody></table>
      <h4>导出范围</h4>
      <p><b>仅已确认（推荐）：</b>导出已确认标注和已确认无目标，可安全用于训练。未标注不导出。<b>已确认 + 草稿（检查包）：</b>额外导出草稿并放在独立目录/文件，不能把它当作完整训练集。</p>
      <h4>导出到本机文件夹</h4>
      <ol class="guide-steps">
        <li>选择格式，并确认导出范围。</li>
        <li>在“写入方式”选择：<b>直接写入所选文件夹</b>会把 <code>labels/confirmed</code>、<code>annotations</code>、<code>data.yaml</code> 和清单直接写到所选目录；<b>在所选文件夹中新建子文件夹</b>则自动创建 <code>项目名_时间戳_范围_格式</code> 子目录，不覆盖已有导出。</li>
        <li>填写或选择文件夹路径后点击对应导出按钮。直接写入会先弹窗确认覆盖同名文件；确认后才会开始写入。</li>
        <li>成功后页面会显示完整路径，可点击“复制路径”，再到资源管理器粘贴打开。</li>
      </ol>
      <div class="guide-callout"><strong>说明：</strong>所有导出都包含 <code>classes.txt</code>、<code>manifest.json</code> 与 <code>README.txt</code>（数据不完整时为 <code>NOT_READY.txt</code>）。导出只包含标注和清单，不复制图片；使用 TXT 格式训练时，请按 data.yaml 的约定另放 images/{train,val,test}。<br><br>直接写入只会覆盖本次生成的同名文件，不会自动删除所选目录里其他旧文件、其他格式文件或旧草稿；需要干净的导出目录时，请选择空文件夹或“新建子文件夹”。</div>`),
    guideSectionHtml("faq", "快捷键与排错", "HELP", `
      <h4>快捷键速查</h4>
      <table class="guide-table"><tbody>
        <tr><td><kbd>A</kbd> / <kbd>D</kbd></td><td>上一张 / 下一张图片</td></tr>
        <tr><td><kbd>Q</kbd> / <kbd>E</kbd></td><td>切换绘制类别，或切换选中框的类别</td></tr>
        <tr><td><kbd>Space</kbd></td><td>删除选中的标注框（与 Delete / Backspace 相同）</td></tr>
        <tr><td><kbd>Ctrl</kbd> + <kbd>Z</kbd></td><td>撤回当前图片上一步标注编辑（没有可撤回时不会改动）</td></tr>
        <tr><td><kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>Z</kbd> / <kbd>Ctrl</kbd> + <kbd>Y</kbd></td><td>重做</td></tr>
        <tr><td><kbd>Esc</kbd></td><td>关闭弹窗与教程</td></tr>
      </tbody></table>
      <h4>常见问题</h4>
      <ul class="guide-list">
        <li><b>“开始训练”不可用：</b>先看训练前检查的红色提示。通常是确认图片少于 5 张，或验证集没有带框图片；回到标注工作台再确认几张即可。</li>
        <li><b>选了一个模型但训练报错下载失败：</b>官方权重第一次使用需要联网。也可以手动下载同名 .pt 放到项目根目录，或在权重下拉里选择已经存在的模型。</li>
        <li><b>训练很慢：</b>当前环境如果显示 CPU 模式，说明 PyTorch 是 CPU 版；安装 CUDA 版 PyTorch 后会自动使用 GPU。也可以先用更小的图片尺寸或 YOLO26n 验证流程。</li>
        <li><b>预标没有框：</b>降低“低置信过滤”或“草稿复查阈值”，或换质量更好的模型。模型指标高不代表每个新场景都有足够置信度。</li>
        <li><b>模型续训报类别不一致：</b>添加或删除了类别后，旧模型的类别集合和当前项目不同。请改用官方权重重新训练，不能直接续训。</li>
        <li><b>导出路径失败：</b>需要填写运行后端这台电脑上的绝对路径。Linux / 服务器请填写服务器自己的路径，不是浏览器电脑的路径。</li>
        <li><b>任务不见了：</b>服务重启会中断运行时任务并标记失败，重新提交即可；训练快照和已完成的模型不会丢失。</li>
        <li><b>点击文件夹图标没有弹出选择窗口：</b>文件夹选择由运行后端的那台电脑弹出。请确认后端是运行在带桌面的本机账户下；选择窗口已打开时不要重复点击。导出页面也可以直接在路径输入框粘贴绝对路径。</li>
        <li><b>自定义模型无法自动识别基础架构：</b>部分第三方训练出来的 .pt 不保留原始 train_args.model 或 model.yaml 信息。按弹窗提示选择它基于的 YOLO 家族与规模即可；系统把该选择记录为“手动选择”，推理仍按权重自带的网络结构执行。只支持目标检测 .pt，不支持分类、分割、姿态权重。</li>
        <li><b>导入标注后未匹配很多：</b>先确认图片已经导入当前项目，且标注文件名与图片原始文件名（不含扩展名）一致，或 TXT/XML 是本系统导出的带清单格式。可在导入弹窗中手动指定 TXT / XML / JSON 格式。</li>
        <li><b>Ctrl + Z 撤回不了确认操作：</b>撤销针对当前图片的框编辑（画框、移动、缩放、改类别、删除）。如果已经确认并切到下一张，请回到该图片修改后重新确认。</li>
      </ul>`),
  ];
  return `<div class="modal-backdrop guide-backdrop" data-guide-backdrop>
    <div class="guide-modal" role="dialog" aria-modal="true" aria-label="整套操作教程">
      <aside class="guide-side">
        <div class="guide-side-brand"><span class="brand-mark"><i></i><i></i><i></i><i></i></span><div><strong>操作教程</strong><small>LABEL LOOP GUIDE</small></div></div>
        <nav class="guide-nav" aria-label="教程目录">${GUIDE_SECTIONS.map(
          (section) => `<button type="button" data-guide-jump="${section.id}" class="${section.id === "quick" ? "active" : ""}">${esc(section.label)}</button>`
        ).join("")}</nav>
        <p class="guide-side-note">本教程会随界面一起更新，不需要联网。</p>
      </aside>
      <section class="guide-main">
        <header class="guide-head"><div><p class="eyebrow">COMPLETE USER GUIDE · v0.14.1</p><h2>整套系统操作教程</h2></div><button type="button" class="guide-close" data-guide-close aria-label="关闭教程">×</button></header>
        <div class="guide-content" id="guideContent">${sections.join("")}</div>
      </section>
    </div>
  </div>`;
}

function openTutorial() {
  const root = $("modalRoot");
  root.innerHTML = tutorialHtml();
  const content = $("guideContent");
  const close = () => {
    root.innerHTML = "";
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (event) => {
    if (event.key === "Escape") close();
  };
  document.addEventListener("keydown", onKey);
  root.querySelector("[data-guide-backdrop]").addEventListener("mousedown", (event) => {
    if (event.target === event.currentTarget) close();
  });
  root.querySelectorAll("[data-guide-close]").forEach((button) => button.addEventListener("click", close));
  root.querySelectorAll("[data-guide-jump]").forEach((button) => {
    button.addEventListener("click", () => {
      const target = document.getElementById(`guide-${button.dataset.guideJump}`);
      if (!target || !content) return;
      root.querySelectorAll("[data-guide-jump]").forEach((item) => item.classList.toggle("active", item === button));
      const targetTop =
        target.getBoundingClientRect().top - content.getBoundingClientRect().top + content.scrollTop - 12;
      content.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
    });
  });
  content?.addEventListener("scroll", () => {
    const contentTop = content.getBoundingClientRect().top;
    let current = GUIDE_SECTIONS[0].id;
    GUIDE_SECTIONS.forEach((section) => {
      const element = document.getElementById(`guide-${section.id}`);
      if (element && element.getBoundingClientRect().top - contentTop <= 120) current = section.id;
    });
    root.querySelectorAll("[data-guide-jump]").forEach((button) => button.classList.toggle("active", button.dataset.guideJump === current));
  });
  if (content) content.scrollTop = 0;
}

function bindGlobalEvents() {
  $("onboardNewBtn").addEventListener("click", createProjectFlow);
  $("onboardDemoBtn").addEventListener("click", createDemoFlow);
  $("onboardGuideBtn").addEventListener("click", openTutorial);
  $("tutorialBtn").addEventListener("click", openTutorial);
  $("newProjectBtn").addEventListener("click", createProjectFlow);
  $("projectSelect").addEventListener("change", (event) => selectProjectById(event.target.value));

  $("sideNav").addEventListener("click", (event) => {
    const button = event.target.closest("[data-nav]");
    if (button) showView(button.dataset.nav);
  });

  $("jobBar").addEventListener("click", async (event) => {
    const button = event.target.closest("[data-cancel-job]");
    if (!button) return;
    const ok = await confirmDialog({ title: "取消这个任务？", text: "训练取消后不会保存这一轮模型；预标取消后，已经生成的草稿会保留。", okLabel: "取消任务", tone: "danger" });
    if (!ok) return;
    try {
      const jobId = button.dataset.cancelJob;
      await pj(`/jobs/${jobId}/cancel`, { method: "POST" });
      state.jobSeen[jobId] = state.jobSeen[jobId] || "running";
      showToast("已请求取消，等待任务停止…");
      nudgePoll(300);
    } catch (error) {
      showToast(error.message, "error");
    }
  });

  $("uploadInput").addEventListener("change", (event) => uploadFiles(event.target.files));

  $("main").addEventListener("click", async (event) => {
    const target = event.target.closest("[data-action], [data-image-id], [data-label-filter], [data-page], [data-preset], [data-export-format], [data-box-index]");
    if (!target) return;
    if (target.dataset.modalCancel !== undefined) return;
    const action = target.dataset.action;

    if (target.dataset.imageId) {
      await selectImage(target.dataset.imageId);
      return;
    }
    if (target.dataset.labelFilter) {
      await changeLabelFilter(target.dataset.labelFilter);
      return;
    }
    if (target.dataset.page) {
      await changePage(target.dataset.page === "next" ? 1 : -1);
      return;
    }
    if (target.dataset.preset) {
      await selectPreset(target.dataset.preset);
      return;
    }
    if (target.dataset.exportFormat) {
      if (state.exporting || state.exportFormat === target.dataset.exportFormat) return;
      state.exportFormat = target.dataset.exportFormat;
      state.exportResult = null;
      renderExportView();
      return;
    }
    if (target.dataset.boxIndex !== undefined && !action) {
      const index = Number(target.dataset.boxIndex);
      if (target.tagName !== "SELECT" && !event.target.closest("select") && state.editor) state.editor.select(index);
      return;
    }
    if (!action) return;
    if (action === "enter-immersive") {
      openImmersive();
    } else if (action === "model-search") {
      await runModelSearch();
    } else if (action === "model-search-example") {
      await runModelSearch(target.dataset.query || "");
    } else if (action === "download-model") {
      await downloadModelResult(target.dataset.resultId);
    } else if (action === "use-downloaded-model") {
      await useDownloadedModel(target.dataset.resultId);
    } else if (action === "pick-model-download-folder") {
      await pickModelDownloadFolder();
    } else if (action === "open-model-download-folder") {
      await openModelDownloadFolder();
    } else if (action === "model-search-settings") {
      await openModelSearchSettings();
    } else if (action === "select-class") {
      selectClassChip(target.dataset.classKey);
    } else if (action === "start-class-delete") {
      startClassDeleteMode();
    } else if (action === "toggle-class-delete") {
      toggleClassDelete(target.dataset.classKey);
    } else if (action === "cancel-class-delete") {
      cancelClassDeleteMode();
    } else if (action === "confirm-class-delete") {
      await confirmClassDelete();
    } else if (action === "undo") {
      if (!state.editor || !state.editor.undo()) showToast("当前图片没有可撤回的操作");
    } else if (action === "import-annotations") {
      openImportAnnotationsModal();
    } else if (action === "prev-image") {
      await navigateImage(-1);
    } else if (action === "next-image") {
      await navigateImage(1);
    } else if (action === "add-class") {
      await addClassFlow();
    } else if (action === "upload") {
      $("uploadInput").click();
    } else if (action === "import-path") {
      await importImagesFromFolderFlow();
    } else if (action === "confirm") {
      await commitCurrent("confirm");
    } else if (action === "negative") {
      await commitCurrent("negative");
    } else if (action === "remove-box") {
      if (state.editor) state.editor.removeBox(Number(target.dataset.boxIndex));
    } else if (action === "accept-drafts") {
      await batchAcceptDrafts();
    } else if (action === "pick-quick-folder") {
      await pickQuickFolder();
    } else if (action === "open-quick-folder") {
      await openFolderPath(state.quickExport.path);
    } else if (action === "clear-quick-export") {
      await clearQuickExport();
    } else if (action === "reset-augment") {
      await resetAugmentPreset();
    } else if (action === "select-augment-scheme") {
      await selectAugmentScheme(target.dataset.schemeId);
    } else if (action === "save-custom-scheme") {
      await saveCustomSchemeFlow();
    } else if (action === "rename-custom-scheme") {
      await renameCustomSchemeFlow();
    } else if (action === "delete-custom-scheme") {
      await deleteCustomSchemeFlow();
    } else if (action === "reset-offline-params") {
      await resetOfflinePreset();
    } else if (action === "apply-offline-custom-params") {
      await applyOfflineCustomParameters();
    } else if (action === "copy-offline-params-json") {
      await copyOfflineParametersJson();
    } else if (action === "pick-offline-augment-folder") {
      await pickOfflineAugmentFolder();
    } else if (action === "open-offline-augment-folder") {
      await openOfflineAugmentFolder();
    } else if (action === "start-offline-augment") {
      await startOfflineAugmentFlow();
    } else if (action === "copy-offline-result-path") {
      await copyOfflineResultPath();
    } else if (action === "goto-augment") {
      await showView("augment");
    } else if (action === "goto-train") {
      await showView("train");
    } else if (action === "goto-label") {
      await showView("label");
    } else if (action === "goto-review") {
      await showView("review");
    } else if (action === "start-train") {
      await startTrainingFlow();
    } else if (action === "use-model") {
      state.predictModelId = target.dataset.modelId;
      await showView("predict");
    } else if (action === "choose-custom-model") {
      await chooseCustomModelFlow();
    } else if (action === "predict-trial") {
      await startPredictFlow(20);
    } else if (action === "predict-all") {
      await startPredictFlow(0);
    } else if (action === "export-folder") {
      await exportToFolder();
    } else if (action === "pick-export-folder") {
      await pickExportFolder();
    } else if (action === "open-export-folder") {
      await openExportFolder();
    } else if (action === "export-zip") {
      await downloadExport();
    } else if (action === "copy-export-path") {
      await copyExportPath();
    }
  });

  $("main").addEventListener("dblclick", (event) => {
    const chip = event.target.closest('.class-chip[data-action="select-class"]');
    if (chip) selectClassChip(chip.dataset.classKey, true);
  });

  $("main").addEventListener("input", (event) => {
    const target = event.target;
    if (target.matches("[data-offline-param]")) {
      if (setOfflineParamFromControl(target)) scheduleOfflineChange();
      return;
    }
    if (target.matches("[data-aug-param]")) {
      const key = target.dataset.augParam;
      if (!(state.meta?.augment_params || []).some((spec) => spec.key === key)) return;
      state.augmentParams[key] = Number(target.value);
      updateAugmentDerivedUI();
      scheduleAugmentChange();
      return;
    }
    if (target.id === "exportPath") {
      state.exportPath = target.value;
      localStorage.setItem("studio.exportPath", state.exportPath);
      return;
    }
    if (target.id === "modelSearchInput") {
      state.modelSearch.query = target.value;
      return;
    }
    if (target.id === "modelDownloadPath") {
      state.modelSearch.downloadPath = target.value;
      if (target.value.trim()) localStorage.setItem("studio.modelDownloadPath", target.value);
      else localStorage.removeItem("studio.modelDownloadPath");
      return;
    }
    if (target.id === "offlineAugmentPath") {
      state.offlineAugment.path = target.value;
      return;
    }
    if (target.id === "offlineCustomJson") {
      state.offlineJSONDirty = true;
    }
  });

  $("main").addEventListener("change", async (event) => {
    const target = event.target;
    if (target.matches("[data-box-class]")) {
      if (state.editor) state.editor.changeSelectedClass(target.value);
      return;
    }
    if (target.matches("[data-offline-param]")) {
      if (setOfflineParamFromControl(target)) scheduleOfflineChange();
      return;
    }
    if (target.name === "predScope") {
      renderPredictCounts();
      return;
    }
    if (target.id === "predModel") {
      state.predictModelId = target.value;
      renderPredictView();
      return;
    }
    if (target.name === "exportScope") {
      state.exportIncludeDrafts = target.value === "drafts";
      state.exportResult = null;
      renderExportView();
      return;
    }
    if (target.name === "exportLayout") {
      state.exportDirect = target.value === "direct";
      localStorage.setItem("studio.exportDirect", state.exportDirect ? "true" : "false");
      state.exportResult = null;
      renderExportView();
      return;
    }
    if (target.id === "quickExportFormat") {
      const changed = await saveQuickExportConfig({ format: target.value });
      if (changed && state.quickExport.path) {
        showToast(`自动保存类型已切换为 ${target.value.toUpperCase()}；之前生成的旧类型文件不会自动删除`);
      }
      return;
    }
    if (target.id === "trainImgsz") {
      syncTrainFormFromDom();
      return;
    }
    if (target.id === "offlinePresetSelect") {
      await selectOfflinePreset(target.value);
      return;
    }
    if (target.name === "offlineCopiesMode") {
      state.offlineAugment.copies_mode = target.value === "active_categories" ? "active_categories" : "fixed";
      state.offlineJSONDirty = false;
      syncOfflineJsonFromState();
      const saved = await persistOfflineAugmentConfig();
      if (saved) {
        renderAugmentView();
        await loadOfflineAugmentPreview();
      }
      return;
    }
    if (target.id === "offlineAugmentCopies") {
      const maxCopies = Number(state.meta?.offline_augment_limits?.max_copies) || 10;
      state.offlineAugment.copies = clamp(parseInt(target.value, 10) || 1, 1, maxCopies);
      state.offlineJSONDirty = false;
      syncOfflineJsonFromState();
      await persistOfflineAugmentConfig();
      await loadOfflineAugmentPreview();
      return;
    }
    if (target.id === "offlineAugmentPath") {
      state.offlineAugment.path = target.value;
      await persistOfflineAugmentConfig();
      return;
    }
    if (target.id === "offlineSeed") {
      const seed = parseInt(target.value, 10);
      state.offlineAugment.seed = Number.isFinite(seed) ? seed : 20261230;
      scheduleOfflineChange();
    }
  });

  $("main").addEventListener("keydown", (event) => {
    if (event.target?.id === "modelSearchInput" && event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      runModelSearch().catch((error) => showToast(error.message, "error"));
    }
  });

  document.addEventListener("keydown", async (event) => {
    const tag = (event.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || event.target.isContentEditable) return;
    if ($("modalRoot").children.length) return;
    if (!state.projectId || !["label", "review"].includes(state.view)) return;
    const key = event.key.toLowerCase();
    if (state.immersiveOpen && key === "escape") {
      event.preventDefault();
      closeImmersive();
      return;
    }
    if (state.classDeleteMode) {
      if (key === "escape") {
        event.preventDefault();
        cancelClassDeleteMode();
      }
      return;
    }
    const modifier = event.ctrlKey || event.metaKey;
    if (modifier && key === "z") {
      event.preventDefault();
      if (!state.editor) return;
      const ok = event.shiftKey ? state.editor.redo() : state.editor.undo();
      if (!ok) showToast(event.shiftKey ? "没有可重做的操作" : "当前图片没有可撤回的操作");
      return;
    }
    if (modifier && key === "y") {
      event.preventDefault();
      if (!state.editor || !state.editor.redo()) showToast("没有可重做的操作");
      return;
    }
    if (modifier || event.altKey) return;
    if (key === "a") {
      event.preventDefault();
      if (state.immersiveOpen) await immersiveStep(-1);
      else await navigateImage(-1);
    } else if (key === "d") {
      event.preventDefault();
      if (state.immersiveOpen) await immersiveStep(1);
      else await navigateImage(1);
    } else if (key === "q") {
      event.preventDefault();
      cycleClass(-1);
    } else if (key === "e") {
      event.preventDefault();
      cycleClass(1);
    } else if (event.code === "Space" || key === "delete" || key === "backspace") {
      if (state.editor) {
        event.preventDefault();
        state.editor.removeSelected();
      }
    }
  });

  window.addEventListener("beforeunload", (event) => {
    if (state.dirty) {
      event.preventDefault();
      event.returnValue = "";
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (state.view === "label" || state.view === "review") && state.current) {
      leaveCurrentImage().catch(() => {});
    }
    if (document.hidden && state.view === "augment" && !state.augmentSaved) flushAugmentConfig().catch(() => {});
  });

  document.addEventListener("pointerdown", offlineProbabilityPointerDown);
  document.addEventListener("keydown", offlineProbabilityHandleKeydown);
  document.addEventListener("fullscreenchange", () => {
    if (!state.immersiveOpen) return;
    updateImmersiveFullscreenButton();
    requestAnimationFrame(() => {
      if (state.immersiveOpen) fitImmersiveStage();
    });
  });
  window.addEventListener("resize", () => {
    if (state.view === "augment") renderOfflineProbabilityBar();
    if (state.immersiveOpen) fitImmersiveStage();
  });
}

async function init() {
  bindGlobalEvents();
  try {
    const [meta, projectData] = await Promise.all([rawApi("/meta"), rawApi("/projects")]);
    state.meta = meta;
    state.projects = projectData.projects || [];
    const device = meta.device || {};
    $("metaDevice").textContent = device.cuda ? `GPU 已就绪 · ${device.gpu}` : "CPU 模式 · 训练会慢一些";
    if (!state.projects.length) {
      showOnboarding();
      return;
    }
    const remembered = localStorage.getItem("studio.project");
    const project = state.projects.find((p) => p.id === remembered) || state.projects[0];
    await enterProject(project.id);
  } catch (error) {
    showOnboarding();
    const note = document.querySelector(".onboarding-action .action-inner");
    if (note) {
      const p = document.createElement("p");
      p.className = "modal-desc";
      p.style.color = "var(--red)";
      p.textContent = `无法连接本地服务：${error.message}`;
      note.appendChild(p);
    }
  }
}

document.addEventListener("DOMContentLoaded", init);
