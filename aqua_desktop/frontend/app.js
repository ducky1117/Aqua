/* Aqua — Sea-Thru Studio · Tauri v2 desktop frontend (vanilla JS, zero build step).
 *
 * Inside Tauri (withGlobalTauri: true) we talk to the Rust backend through
 * window.__TAURI__.core.invoke / window.__TAURI__.event.listen /
 * window.__TAURI__.core.convertFileSrc. Opened directly in a normal browser,
 * a Browser Preview Mock Bridge with synthetic images stands in so the whole
 * UI can be exercised without the backend.
 *
 * IPC contract (snake_case, must match aqua_desktop/src-tauri 1:1):
 *   get_app_info()                         list_presets()
 *   discover_photos({ dirs })              save_preset({ name, params })
 *   pick_files({ kind, multiple })         delete_preset({ name })
 *   pick_save_path({ default_name, extension })
 *   load_photo({ path, model_path, provider, refit, mock_depth })
 *   render_photo({ photo_id, tier, params })
 *   save_photo({ photo_id, output_path, params })
 *   probe_video({ path })                  start_video_job({ req })
 *   start_batch_photos({ req })            cancel_job({ job_id })
 *   open_in_shell({ path })
 *   events: "video:progress", "batch:progress"
 */
(() => {
  "use strict";

  // =====================================================================
  // Contract constants
  // =====================================================================
  const CMD = Object.freeze({
    GET_APP_INFO: "get_app_info",
    DISCOVER_PHOTOS: "discover_photos",
    PICK_FILES: "pick_files",
    PICK_SAVE_PATH: "pick_save_path",
    LOAD_PHOTO: "load_photo",
    RENDER_PHOTO: "render_photo",
    CLOSE_PHOTO: "close_photo",
    SAVE_PHOTO: "save_photo",
    LIST_PRESETS: "list_presets",
    SAVE_PRESET: "save_preset",
    DELETE_PRESET: "delete_preset",
    PROBE_VIDEO: "probe_video",
    PREPARE_VIDEO_PREVIEW: "prepare_video_preview",
    START_VIDEO_JOB: "start_video_job",
    START_BATCH_PHOTOS: "start_batch_photos",
    CANCEL_JOB: "cancel_job",
    OPEN_IN_SHELL: "open_in_shell",
  });
  const EVT = Object.freeze({ VIDEO_PROGRESS: "video:progress", BATCH_PROGRESS: "batch:progress" });

  /** TuneParams — the 12 keys accepted by render_photo / save_photo / presets. */
  const TUNE_KEYS = Object.freeze([
    "max_gain", "z_clip", "auto_z_clip", "strength", "near_preserve_z", "bluewater_protect",
    "far_desat_strength", "far_desat_start_frac", "contrast_strength", "camera_matrix_weight",
    "chroma_denoise_strength", "wb_mode",
  ]);
  const DEFAULT_PARAMS = Object.freeze({
    max_gain: 8.0,
    z_clip: null,
    auto_z_clip: false,
    strength: 1.0,
    near_preserve_z: 0.0,
    bluewater_protect: 0.35,
    far_desat_strength: 0.25,
    far_desat_start_frac: 0.65,
    contrast_strength: 0.35,
    camera_matrix_weight: 0.35,
    chroma_denoise_strength: 6.0,
    wb_mode: "gray_world",
  });
  const Z_CLIP_FALLBACK = 6.0;
  const DRAFT_DEBOUNCE_MS = 30;   // draft renders while dragging
  const PREVIEW_SETTLE_MS = 140;  // full preview once the drag rests

  // =====================================================================
  // Small helpers
  // =====================================================================
  const $ = (id) => document.getElementById(id);
  const store = {
    get(k, d = null) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) { /* private mode */ } },
  };
  /** First defined value among several candidate keys (backend-shape tolerant). */
  function pick(obj, ...keys) {
    if (!obj || typeof obj !== "object") return undefined;
    for (const k of keys) {
      const v = k.split(".").reduce((o, p) => (o && typeof o === "object" ? o[p] : undefined), obj);
      if (v !== undefined && v !== null) return v;
    }
    return undefined;
  }
  const num = (v) => (typeof v === "number" && isFinite(v) ? v : (typeof v === "string" && v !== "" && isFinite(+v) ? +v : undefined));
  const fmt = (v, d = 3) => { const n = num(v); return n === undefined ? "–" : n.toFixed(d); };
  const fmtMs = (v) => { const n = num(v); return n === undefined ? "–" : `${Math.round(n)} ms`; };
  const fmtSec = (v) => { const n = num(v); return n === undefined ? "–" : `${n.toFixed(2)} s`; };
  function fmtClock(sec) {
    const n = num(sec); if (n === undefined || n < 0) return "–";
    const s = Math.round(n), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
  }
  function fmtBytes(n) {
    n = num(n); if (n === undefined) return "–";
    const u = ["B", "KB", "MB", "GB"]; let i = 0; while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
  }
  const basename = (p) => String(p || "").split(/[\\/]/).pop();
  const dirname = (p) => { const s = String(p || ""); const i = Math.max(s.lastIndexOf("\\"), s.lastIndexOf("/")); return i > 0 ? s.slice(0, i) : s; };
  const stem = (p) => basename(p).replace(/\.[^.]+$/, "");
  const sep = (p) => (String(p).includes("\\") ? "\\" : "/");
  const b64src = (s, mime = "image/jpeg") => (!s ? "" : String(s).startsWith("data:") ? s : `data:${mime};base64,${s}`);
  const toArray = (v, ...keys) => (Array.isArray(v) ? v : (pick(v, ...keys) || []));
  const asPaths = (v) => {
    if (v === null || v === undefined) return [];
    if (typeof v === "string") return [v];
    if (Array.isArray(v)) return v.map((x) => (typeof x === "string" ? x : pick(x, "path"))).filter(Boolean);
    return asPaths(pick(v, "paths", "path", "files"));
  };
  const errText = (e) => (e && (e.message || e.error)) || String(e);

  let toastTimer = null;
  function toast(msg, isError = false, ms = 4200) {
    const t = $("toast");
    t.textContent = msg;
    t.className = isError ? "toast error" : "toast";
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, ms);
  }

  // =====================================================================
  // Bridge: Tauri v2 or Browser Preview Mock
  // =====================================================================
  const TAURI = window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === "function"
    ? window.__TAURI__ : null;

  /** Tauri maps JS camelCase args to Rust snake_case by default; our contract is snake_case.
   *  Send both spellings of multi-word top-level keys so either backend convention works
   *  (unknown keys are ignored by Tauri's argument deserializer). */
  function withArgAliases(args) {
    if (!args) return args;
    const out = { ...args };
    for (const k of Object.keys(args)) {
      if (k.includes("_")) {
        const camel = k.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
        if (!(camel in out)) out[camel] = args[k];
      }
    }
    return out;
  }

  const bridge = TAURI ? {
    mock: false,
    invoke: (cmd, args) => TAURI.core.invoke(cmd, withArgAliases(args)),
    listen: (evt, cb) => TAURI.event.listen(evt, (e) => cb(e.payload)),
    fileSrc: (p) => (p ? TAURI.core.convertFileSrc(p) : ""),
  } : createMockBridge();

  const invoke = (cmd, args) => bridge.invoke(cmd, args);

  // =====================================================================
  // Global state
  // =====================================================================
  const state = {
    info: null,
    modelPath: store.get("aqua.modelPath", ""),
    mockDepth: store.get("aqua.mockDepth", !TAURI),
    photoProvider: store.get("aqua.photoProvider", "auto"),
    dirs: store.get("aqua.dirs", []),
    photos: [],          // [{ path, name, dir }]
    currentPath: "",
    photoId: null,
    loaded: false,
    loadSeq: 0,
    params: { ...DEFAULT_PARAMS, ...store.get("aqua.params", {}) },
    lastZClip: Z_CLIP_FALLBACK,
    renderSeq: 0,        // stale-request guard: only the newest response is painted
    paintedSeq: 0,
    draftTimer: null,
    previewTimer: null,
    split: 50,
    zoom: false,
    depthView: false,
    afterSrc: "",
    depthSrc: "",
    presets: [],         // [{ name, builtin, params }]
    video: { input: "", output: "", probe: null, jobId: null, running: false, lastOutput: "", proxySeq: 0, proxyPath: "" },
    batch: { files: store.get("aqua.batchFiles", []), outDir: store.get("aqua.batchOut", ""), jobId: null, running: false, done: 0 },
  };
  if (typeof state.params.z_clip === "number") state.lastZClip = state.params.z_clip;

  // =====================================================================
  // Tabs
  // =====================================================================
  const TAB_IDS = ["photo", "video", "batch"];
  function selectTab(name, focus = false) {
    for (const t of TAB_IDS) {
      const btn = $(`tab-${t}`), panel = $(`panel-${t}`), on = t === name;
      btn.setAttribute("aria-selected", String(on));
      btn.tabIndex = on ? 0 : -1;
      panel.hidden = !on;
      if (on && focus) btn.focus();
    }
    store.set("aqua.tab", name);
    if (name === "video") syncVideoPlayers();
  }
  function initTabs() {
    for (const t of TAB_IDS) $(`tab-${t}`).addEventListener("click", () => selectTab(t));
    document.querySelector(".tabs").addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const cur = TAB_IDS.indexOf(store.get("aqua.tab", "photo"));
      const next = TAB_IDS[(cur + (e.key === "ArrowRight" ? 1 : TAB_IDS.length - 1)) % TAB_IDS.length];
      selectTab(next, true);
      e.preventDefault();
    });
    selectTab(TAB_IDS.includes(store.get("aqua.tab")) ? store.get("aqua.tab") : "photo");
  }

  // =====================================================================
  // App info / status pills / diagnostics
  // =====================================================================
  function setPill(id, cls, text, title) {
    const el = $(id);
    el.className = `pill ${cls}`;
    el.textContent = text;
    if (title) el.title = title;
  }
  async function refreshAppInfo() {
    let info;
    try { info = await invoke(CMD.GET_APP_INFO); } catch (e) { toast(`get_app_info 실패: ${errText(e)}`, true); return; }
    state.info = info || {};
    const provider = String(pick(info, "provider", "active_provider", "default_provider") || "cpu");
    const dml = !!(pick(info, "directml_compiled", "directml_available", "directml", "dml_available") ?? /directml|dml/i.test(provider));
    const isGpu = /directml|dml|gpu|cuda/i.test(provider) || (provider === "auto" && dml);
    setPill("pillProvider", isGpu ? "gpu" : "", isGpu ? "DirectML GPU" : "CPU", `provider: ${provider}`);

    const backendModel = pick(info, "model_path", "default_model_path", "model.path") || "";
    if (!state.modelPath && backendModel) state.modelPath = backendModel;
    const modelOk = !!(pick(info, "model_ok", "model_exists", "model.ok", "model_found") ?? !!state.modelPath);
    const modelReady = (modelOk && !!state.modelPath) || state.mockDepth;
    setPill("pillModel", modelReady ? "ok" : "warn", modelOk && state.modelPath ? "ONNX OK" : (state.mockDepth ? "Mock depth" : "모델 선택 필요"),
      state.modelPath || "ONNX 깊이 모델이 필요합니다");

    const ff = pick(info, "ffmpeg_version", "ffmpeg", "ffmpeg_path", "ffmpeg.path");
    const ffOk = !!(pick(info, "ffmpeg_found", "ffmpeg_ok", "ffmpeg_available", "ffmpeg.ok") ?? !!ff);
    setPill("pillFfmpeg", ffOk ? "ok" : "warn", ffOk ? "FFmpeg OK" : "FFmpeg 미설치", typeof ff === "string" ? ff : "");

    $("modelPath").value = state.modelPath || "";
    $("diagVersion").textContent = pick(info, "version", "app_version") || "–";
    $("diagDml").textContent = dml ? "사용 가능" : "사용 불가";
    $("diagProvider").textContent = provider;
    $("diagFfmpeg").textContent = ffOk ? (pick(info, "ffmpeg_version") || (typeof ff === "string" ? ff : "OK")) : "미설치 (PATH에 ffmpeg 필요)";
    $("diagFfmpeg").title = typeof ff === "string" ? ff : "";
    $("diagModel").textContent = state.modelPath ? basename(state.modelPath) : "없음";
    $("diagModel").title = state.modelPath || "";
    const pdir = pick(info, "presets_dir", "preset_dir");
    $("diagPresets").textContent = pdir || "–";
    $("diagPresets").title = pdir || "";
    $("openPresetsBtn").disabled = !pdir;
    updateVideoButtons();
  }

  // =====================================================================
  // Photo Studio — library
  // =====================================================================
  function normalizePhotos(res) {
    return toArray(res, "photos", "items", "files").map((p) => {
      if (typeof p === "string") return { path: p, name: basename(p), dir: dirname(p) };
      const path = pick(p, "path", "full_path", "id");
      return { path, name: pick(p, "name", "file_name") || basename(path), dir: pick(p, "dir", "folder") || dirname(path) };
    }).filter((p) => p.path);
  }
  function mergePhotos(list) {
    const seen = new Set(state.photos.map((p) => p.path));
    for (const p of list) if (!seen.has(p.path)) { state.photos.push(p); seen.add(p.path); }
    renderPhotoList();
  }
  function renderPhotoList() {
    const sel = $("photoSelect");
    sel.innerHTML = "";
    const ph = document.createElement("option");
    ph.value = ""; ph.textContent = state.photos.length ? `— 사진 선택 (${state.photos.length}) —` : "— 사진을 선택하세요 —";
    sel.appendChild(ph);
    const byDir = {};
    for (const p of state.photos) (byDir[p.dir] = byDir[p.dir] || []).push(p);
    for (const [dir, items] of Object.entries(byDir)) {
      const og = document.createElement("optgroup");
      og.label = dir;
      for (const p of items) {
        const o = document.createElement("option");
        o.value = p.path; o.textContent = p.name;
        og.appendChild(o);
      }
      sel.appendChild(og);
    }
    sel.value = state.currentPath || "";

    const strip = $("filmstrip");
    strip.innerHTML = "";
    for (const p of state.photos) {
      const item = document.createElement("div");
      item.className = "film-item";
      item.setAttribute("aria-selected", String(p.path === state.currentPath));
      const b = document.createElement("button");
      b.className = "film"; b.type = "button"; b.role = "option";
      b.textContent = p.name; b.title = p.path;
      b.setAttribute("aria-selected", String(p.path === state.currentPath));
      b.addEventListener("click", () => loadPhoto(p.path));
      const x = document.createElement("button");
      x.className = "film-close"; x.type = "button";
      x.textContent = "×";
      x.title = `${p.name} 닫기`;
      x.setAttribute("aria-label", `${p.name} 닫기`);
      x.addEventListener("click", (e) => { e.stopPropagation(); closePhoto(p.path); });
      item.appendChild(b);
      item.appendChild(x);
      strip.appendChild(item);
    }
    if (state.photos.length > 1) {
      const clearBtn = document.createElement("button");
      clearBtn.className = "film-clear"; clearBtn.type = "button";
      clearBtn.textContent = "모두 닫기";
      clearBtn.title = "열린 사진 목록 모두 닫기";
      clearBtn.addEventListener("click", closeAllPhotos);
      strip.appendChild(clearBtn);
    }
  }
  async function discoverDirs(dirs) {
    if (!dirs.length) return;
    try {
      const res = await invoke(CMD.DISCOVER_PHOTOS, { dirs });
      const list = normalizePhotos(res);
      mergePhotos(list);
      if (!list.length) toast("폴더에서 지원되는 사진을 찾지 못했습니다");
      return list;
    } catch (e) { toast(`discover_photos 실패: ${errText(e)}`, true); return []; }
  }
  async function openFiles() {
    let res;
    try { res = await invoke(CMD.PICK_FILES, { kind: "photo", multiple: true }); } catch (e) { toast(errText(e), true); return; }
    const paths = asPaths(res);
    if (!paths.length) return;
    mergePhotos(paths.map((p) => ({ path: p, name: basename(p), dir: dirname(p) })));
    loadPhoto(paths[0]);
  }
  async function openFolder() {
    let res;
    try { res = await invoke(CMD.PICK_FILES, { kind: "folder", multiple: false }); } catch (e) { toast(errText(e), true); return; }
    const dir = asPaths(res)[0];
    if (!dir) return;
    state.dirs = [dir, ...state.dirs.filter((d) => d !== dir)].slice(0, 8);
    store.set("aqua.dirs", state.dirs);
    const list = await discoverDirs([dir]);
    if (list && list.length && !state.loaded) loadPhoto(list[0].path);
  }

  // =====================================================================
  // Photo Studio — load / render
  // =====================================================================
  function setBusy(on, text) {
    $("busyOverlay").hidden = !on;
    if (text) $("busyText").textContent = text;
  }
  function setPhotoControls(enabled) {
    for (const id of ["refitBtn", "depthToggle", "zoomToggle", "saveFullBtn"]) $(id).disabled = !enabled;
    $("closePhotoBtn").disabled = !state.currentPath;
  }
  function resetTelemetry() {
    for (const id of ["telResolution", "telProvider", "telLoad", "telFit", "telRender", "telGainCap", "telWaterMask"]) {
      $(id).textContent = "–";
    }
    $("telPhysics").innerHTML = '<tr><td colspan="4" class="muted">사진이 로드되지 않았습니다</td></tr>';
  }
  function clearActivePhoto() {
    state.loadSeq++;
    state.renderSeq++;
    state.paintedSeq = state.renderSeq;
    clearTimeout(state.draftTimer);
    clearTimeout(state.previewTimer);
    state.currentPath = "";
    state.photoId = null;
    state.loaded = false;
    state.afterSrc = "";
    state.depthSrc = "";
    state.depthView = false;
    state.zoom = false;
    $("depthToggle").setAttribute("aria-pressed", "false");
    $("zoomToggle").setAttribute("aria-pressed", "false");
    $("zoomToggle").textContent = "맞춤";
    $("viewport").classList.remove("loaded", "zoomed");
    $("viewport").classList.add("fit");
    $("beforeImg").removeAttribute("src");
    $("afterImg").removeAttribute("src");
    $("afterLabel").textContent = "Sea-Thru";
    $("afterLabel").classList.remove("depth");
    $("latencyBadge").hidden = true;
    setBusy(false);
    setPhotoControls(false);
    resetTelemetry();
    setSplit(50);
  }
  function closePhoto(path) {
    const target = path || state.currentPath;
    if (!target) return;
    const isActive = target === state.currentPath;
    const evictId = isActive ? (state.photoId || target) : target;
    state.photos = state.photos.filter((p) => p.path !== target);
    if (isActive) clearActivePhoto();
    renderPhotoList();
    invoke(CMD.CLOSE_PHOTO, { photo_id: evictId }).catch(() => {});
  }
  function closeAllPhotos() {
    if (!state.photos.length && !state.loaded) return;
    state.photos = [];
    state.dirs = [];
    store.set("aqua.dirs", []);
    clearActivePhoto();
    renderPhotoList();
    invoke(CMD.CLOSE_PHOTO, { photo_id: null }).catch(() => {});
  }
  async function loadPhoto(path, refit = false) {
    if (!path) return;
    if (!state.modelPath && !state.mockDepth) {
      toast("ONNX 모델을 먼저 선택하세요 (일괄 처리 & 설정 탭) — 또는 Mock depth 사용", true);
      selectTab("batch");
      return;
    }
    const seq = ++state.loadSeq;
    state.currentPath = path;
    renderPhotoList();
    setBusy(true, refit ? "깊이 재추정 중…" : "깊이 추정 & 물리 피팅 중…");
    setPhotoControls(false);
    const t0 = performance.now();
    let res;
    try {
      res = await invoke(CMD.LOAD_PHOTO, {
        path,
        model_path: state.modelPath || null,
        provider: state.photoProvider,
        refit,
        mock_depth: !!state.mockDepth,
      });
    } catch (e) {
      if (seq === state.loadSeq) { setBusy(false); setPhotoControls(state.loaded); toast(`load_photo 실패: ${errText(e)}`, true); }
      return;
    }
    if (seq !== state.loadSeq) return; // a newer photo was requested meanwhile
    state.photoId = pick(res, "photo_id", "id");
    const before = pick(res, "original_jpeg_b64", "before_jpeg_b64", "original_b64", "preview_jpeg_b64");
    const beforePath = pick(res, "original_path", "preview_path");
    $("beforeImg").src = before ? b64src(before) : bridge.fileSrc(beforePath || path);
    state.depthSrc = b64src(pick(res, "depth_jpeg_b64"));
    state.loaded = true;
    $("viewport").classList.add("loaded");
    setPhotoControls(true);
    updateTelemetry(res, performance.now() - t0);
    requestRender("preview", true);
  }

  function currentParams() {
    const p = {};
    for (const k of TUNE_KEYS) p[k] = state.params[k];
    return p;
  }

  /** Schedule renders. Dragging → immediate-ish draft; drag end (or 140 ms idle) → preview. */
  function requestRender(tier, immediate = false) {
    if (!state.loaded || !state.photoId) return;
    clearTimeout(state.previewTimer);
    if (tier === "draft") {
      clearTimeout(state.draftTimer);
      state.draftTimer = setTimeout(() => doRender("draft"), immediate ? 0 : DRAFT_DEBOUNCE_MS);
      state.previewTimer = setTimeout(() => doRender("preview"), PREVIEW_SETTLE_MS + DRAFT_DEBOUNCE_MS);
    } else {
      clearTimeout(state.draftTimer);
      state.previewTimer = setTimeout(() => doRender("preview"), immediate ? 0 : PREVIEW_SETTLE_MS);
    }
  }
  async function doRender(tier) {
    const seq = ++state.renderSeq;
    const photoId = state.photoId;
    const t0 = performance.now();
    let res;
    try {
      res = await invoke(CMD.RENDER_PHOTO, { photo_id: photoId, tier, params: currentParams() });
    } catch (e) {
      if (seq === state.renderSeq) { setBusy(false); toast(`render_photo 실패: ${errText(e)}`, true); }
      return;
    }
    // Stale-request guard: drop anything older than what is already on screen
    // (responses can arrive out of order when drafts and previews overlap).
    if (seq < state.paintedSeq || photoId !== state.photoId) return;
    state.paintedSeq = seq;
    const img = pick(res, "jpeg_b64", "image_jpeg_b64", "after_jpeg_b64", "restored_jpeg_b64", "image_b64");
    if (img) state.afterSrc = b64src(img);
    const depth = pick(res, "depth_jpeg_b64");
    if (depth) state.depthSrc = b64src(depth);
    paintAfter();
    setBusy(false);
    const ms = num(pick(res, "render_ms", "elapsed_ms", "timings.render_ms")) ?? (performance.now() - t0);
    const lb = $("latencyBadge");
    lb.hidden = false;
    lb.className = `latency ${tier}`;
    lb.textContent = `${Math.round(ms)} ms ${tier}`;
    $("telRender").textContent = `${Math.round(ms)} ms (${tier})`;
    const diag = pick(res, "diagnostics") || res;
    const gc = pick(diag, "gain_cap_fraction"); if (gc !== undefined) $("telGainCap").textContent = fmt(gc, 4);
    const wm = pick(diag, "water_mask_mean"); if (wm !== undefined) $("telWaterMask").textContent = fmt(wm, 4);
  }
  function paintAfter() {
    const after = $("afterImg"), label = $("afterLabel");
    if (state.depthView && state.depthSrc) {
      after.src = state.depthSrc; label.textContent = "Depth"; label.classList.add("depth");
    } else {
      if (state.afterSrc) after.src = state.afterSrc;
      label.textContent = "Sea-Thru"; label.classList.remove("depth");
    }
  }

  function updateTelemetry(res, clientMs) {
    const w = num(pick(res, "width", "full_width", "full_size.0", "size.width"));
    const h = num(pick(res, "height", "full_height", "full_size.1", "size.height"));
    const pw = num(pick(res, "preview_width", "preview_size.0")), ph = num(pick(res, "preview_height", "preview_size.1"));
    $("telResolution").textContent = w && h ? `${w}×${h}${pw && ph ? ` (preview ${pw}×${ph})` : ""}` : "–";
    $("telProvider").textContent = pick(res, "provider", "active_provider") || state.photoProvider;
    const t = pick(res, "timings", "timings_ms", "timings_sec") || {};
    const isSec = !!pick(res, "timings_sec");
    const asMs = (v) => (num(v) === undefined ? undefined : (isSec ? num(v) * 1000 : num(v)));
    const load = asMs(pick(t, "load_ms", "load", "decode_ms", "decode"));
    const depth = asMs(pick(t, "depth_ms", "depth"));
    const fit = asMs(pick(t, "fit_ms", "fit", "fit_total_ms"));
    $("telLoad").textContent = load !== undefined ? fmtMs(load) : fmtMs(clientMs);
    $("telFit").textContent = depth !== undefined || fit !== undefined ? `${fmtMs(depth)} / ${fmtMs(fit)}` : (pick(res, "cached") ? "cached" : "–");
    const diag = pick(res, "diagnostics") || res;
    $("telGainCap").textContent = fmt(pick(diag, "gain_cap_fraction"), 4);
    $("telWaterMask").textContent = fmt(pick(diag, "water_mask_mean"), 4);

    const body = $("telPhysics");
    const bs = toArray(pick(res, "backscatter_params", "backscatter", "telemetry.backscatter"));
    const at = toArray(pick(res, "atten_params", "attenuation", "telemetry.attenuation"));
    const names = ["R", "G", "B"];
    if (!bs.length && !at.length) { body.innerHTML = '<tr><td colspan="4" class="muted">물리 파라미터 없음</td></tr>'; return; }
    body.innerHTML = "";
    for (let i = 0; i < Math.max(bs.length, at.length, 3); i++) {
      const b = bs[i] || {}, a = at[i] || {};
      const ch = String(pick(b, "channel") || names[i] || String(i));
      const tr = document.createElement("tr");
      const tdCh = document.createElement("td");
      if (names.includes(ch)) tdCh.className = `ch-${ch}`;
      tdCh.textContent = ch;
      tr.appendChild(tdCh);
      for (const val of [fmt(pick(b, "B_inf", "b_inf"), 4), fmt(pick(b, "beta_B", "beta_b"), 3), fmt(pick(a, "rmse", "atten_rmse"), 4)]) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }
      body.appendChild(tr);
    }
  }

  // =====================================================================
  // Photo Studio — sliders
  // =====================================================================
  const SLIDERS = ["bluewater_protect", "far_desat_strength", "far_desat_start_frac", "max_gain", "z_clip",
    "contrast_strength", "camera_matrix_weight", "chroma_denoise_strength", "strength", "near_preserve_z"];
  function decimalsOf(step) { const s = String(step); return s.includes(".") ? s.split(".")[1].length : 0; }
  function syncControls() {
    const p = state.params;
    for (const k of SLIDERS) {
      const input = $(`p_${k}`), out = input.parentElement.querySelector("output");
      let v = p[k];
      if (k === "z_clip") {
        const on = typeof v === "number";
        $("p_z_clip_on").checked = on;
        input.disabled = !on;
        input.parentElement.classList.toggle("disabled", !on);
        v = on ? v : state.lastZClip;
        out.textContent = on ? (+v).toFixed(1) : "off";
        input.value = v;
        continue;
      }
      input.value = v;
      out.textContent = (+v).toFixed(decimalsOf(input.step));
    }
    $("p_auto_z_clip").checked = !!p.auto_z_clip;
    $("p_wb_mode").value = p.wb_mode;
  }
  function setParam(k, v, tier) {
    state.params[k] = v;
    store.set("aqua.params", state.params);
    syncControls();
    markPresetDirty();
    requestRender(tier);
  }
  function initSliders() {
    for (const k of SLIDERS) {
      const input = $(`p_${k}`);
      input.addEventListener("input", () => {
        const v = parseFloat(input.value);
        if (k === "z_clip") state.lastZClip = v;
        setParam(k, v, "draft");
      });
      // drag end → preview immediately
      input.addEventListener("change", () => requestRender("preview", true));
      input.addEventListener("dblclick", () => setParam(k, k === "z_clip" ? state.lastZClip : DEFAULT_PARAMS[k], "preview"));
    }
    $("p_z_clip_on").addEventListener("change", (e) => setParam("z_clip", e.target.checked ? state.lastZClip : null, "preview"));
    $("p_auto_z_clip").addEventListener("change", (e) => setParam("auto_z_clip", e.target.checked, "preview"));
    $("p_wb_mode").addEventListener("change", (e) => setParam("wb_mode", e.target.value, "preview"));
    $("resetBtn").addEventListener("click", () => {
      state.params = { ...DEFAULT_PARAMS };
      store.set("aqua.params", state.params);
      $("presetSelect").value = "";
      updatePresetButtons();
      syncControls();
      requestRender("preview", true);
    });
    syncControls();
  }

  // =====================================================================
  // Photo Studio — before/after curtain
  // =====================================================================
  function setSplit(pct) {
    state.split = Math.max(0, Math.min(100, pct));
    $("afterClip").style.clipPath = `inset(0 0 0 ${state.split}%)`;
    const d = $("curtainDivider");
    d.style.left = `${state.split}%`;
    d.setAttribute("aria-valuenow", String(Math.round(state.split)));
  }
  function initCurtain() {
    const vp = $("viewport"), stage = $("stage");
    let dragging = false;
    const fromEvent = (e) => {
      const r = stage.getBoundingClientRect();
      if (r.width > 0) setSplit(((e.clientX - r.left) / r.width) * 100);
    };
    vp.addEventListener("pointerdown", (e) => {
      if (!state.loaded || e.button !== 0) return;
      dragging = true;
      vp.setPointerCapture(e.pointerId);
      fromEvent(e);
      e.preventDefault();
    });
    vp.addEventListener("pointermove", (e) => { if (dragging) fromEvent(e); });
    const end = (e) => { if (dragging) { dragging = false; try { vp.releasePointerCapture(e.pointerId); } catch (_) { /* noop */ } } };
    vp.addEventListener("pointerup", end);
    vp.addEventListener("pointercancel", end);
    vp.addEventListener("dblclick", () => setSplit(50));
    vp.addEventListener("keydown", (e) => {
      if (!state.loaded) return;
      const step = e.shiftKey ? 10 : 2;
      if (e.key === "ArrowLeft") { setSplit(state.split - step); e.preventDefault(); }
      else if (e.key === "ArrowRight") { setSplit(state.split + step); e.preventDefault(); }
      else if (e.key === "Home") { setSplit(0); e.preventDefault(); }
      else if (e.key === "End") { setSplit(100); e.preventDefault(); }
    });
    setSplit(50);
  }

  function initPhotoToolbar() {
    $("openFilesBtn").addEventListener("click", openFiles);
    $("openFolderBtn").addEventListener("click", openFolder);
    $("photoSelect").addEventListener("change", (e) => {
      if (e.target.value) loadPhoto(e.target.value);
      else { clearActivePhoto(); renderPhotoList(); }
    });
    $("closePhotoBtn").addEventListener("click", () => closePhoto());
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "w" && !$("panel-photo").hidden && state.currentPath) {
        e.preventDefault();
        closePhoto();
      }
    });
    $("refitBtn").addEventListener("click", () => loadPhoto(state.currentPath, true));
    $("depthToggle").addEventListener("click", (e) => {
      state.depthView = !state.depthView;
      e.currentTarget.setAttribute("aria-pressed", String(state.depthView));
      if (state.depthView && !state.depthSrc) toast("깊이 맵이 아직 없습니다 — 다음 렌더 후 표시됩니다");
      paintAfter();
    });
    $("zoomToggle").addEventListener("click", (e) => {
      state.zoom = !state.zoom;
      e.currentTarget.setAttribute("aria-pressed", String(state.zoom));
      e.currentTarget.textContent = state.zoom ? "100%" : "맞춤";
      $("viewport").classList.toggle("fit", !state.zoom);
      $("viewport").classList.toggle("zoomed", state.zoom);
    });
    $("saveFullBtn").addEventListener("click", savePhoto);
  }

  async function savePhoto() {
    if (!state.photoId) return;
    let out;
    try {
      out = await invoke(CMD.PICK_SAVE_PATH, { default_name: `${stem(state.currentPath)}_seathru.jpg`, extension: "jpg" });
    } catch (e) { toast(errText(e), true); return; }
    out = asPaths(out)[0];
    if (!out) return;
    setBusy(true, "풀해상도 렌더링 & 저장 중…");
    try {
      const res = await invoke(CMD.SAVE_PHOTO, { photo_id: state.photoId, output_path: out, params: currentParams() });
      const saved = pick(res, "output_path", "path") || out;
      const ms = pick(res, "elapsed_ms", "render_ms");
      toast(`저장 완료: ${basename(saved)}${ms ? ` · ${Math.round(ms)} ms` : ""}`);
    } catch (e) { toast(`save_photo 실패: ${errText(e)}`, true); }
    finally { setBusy(false); }
  }

  // =====================================================================
  // Presets
  // =====================================================================
  function normalizePresets(res) {
    return toArray(res, "presets", "items").map((p) => {
      if (typeof p === "string") return { name: p, builtin: false, params: null };
      return { name: pick(p, "name"), builtin: !!pick(p, "builtin", "built_in", "is_builtin", "readonly"), params: pick(p, "params") || null };
    }).filter((p) => p.name);
  }
  async function refreshPresets(selectName) {
    try { state.presets = normalizePresets(await invoke(CMD.LIST_PRESETS)); }
    catch (e) { toast(`list_presets 실패: ${errText(e)}`, true); return; }
    const sel = $("presetSelect"), src = $("batchParamsSource");
    const prev = selectName !== undefined ? selectName : sel.value;
    sel.innerHTML = '<option value="">프리셋 선택…</option>';
    src.innerHTML = '<option value="__current__">현재 Photo Studio 값</option>';
    const groups = [["기본 제공 (Built-in)", state.presets.filter((p) => p.builtin)], ["사용자 (User)", state.presets.filter((p) => !p.builtin)]];
    for (const [label, items] of groups) {
      if (!items.length) continue;
      const og = document.createElement("optgroup"); og.label = label;
      const og2 = document.createElement("optgroup"); og2.label = label;
      for (const p of items) {
        const o = document.createElement("option"); o.value = p.name; o.textContent = p.name; og.appendChild(o);
        const o2 = document.createElement("option"); o2.value = p.name; o2.textContent = `프리셋: ${p.name}`; og2.appendChild(o2);
      }
      sel.appendChild(og); src.appendChild(og2);
    }
    if (state.presets.some((p) => p.name === prev)) sel.value = prev;
    updatePresetButtons();
  }
  function selectedPreset() { return state.presets.find((p) => p.name === $("presetSelect").value) || null; }
  function updatePresetButtons() {
    const p = selectedPreset();
    $("presetDeleteBtn").disabled = !p || p.builtin;
  }
  function markPresetDirty() {
    const sel = $("presetSelect");
    if (sel.value && !sel.selectedOptions[0].textContent.endsWith(" *")) sel.selectedOptions[0].textContent += " *";
  }
  function applyPresetParams(params) {
    const clean = {};
    for (const k of TUNE_KEYS) if (params && params[k] !== undefined) clean[k] = params[k];
    state.params = { ...DEFAULT_PARAMS, ...clean };
    if (typeof state.params.z_clip === "number") state.lastZClip = state.params.z_clip;
    store.set("aqua.params", state.params);
    syncControls();
    requestRender("preview", true);
  }
  function initPresets() {
    $("presetSelect").addEventListener("change", () => {
      updatePresetButtons();
      const p = selectedPreset();
      if (p && p.params) applyPresetParams(p.params);
      else if (p) toast("이 프리셋에는 파라미터가 없습니다", true);
    });
    $("presetSaveBtn").addEventListener("click", async () => {
      const cur = selectedPreset();
      const name = (window.prompt("프리셋 이름", cur && !cur.builtin ? cur.name : "My Preset") || "").trim();
      if (!name) return;
      try {
        await invoke(CMD.SAVE_PRESET, { name, params: currentParams() });
        toast(`프리셋 저장: ${name}`);
        await refreshPresets(name);
      } catch (e) { toast(`save_preset 실패: ${errText(e)}`, true); }
    });
    $("presetDeleteBtn").addEventListener("click", async () => {
      const p = selectedPreset();
      if (!p || p.builtin) return;
      if (!window.confirm(`프리셋 "${p.name}"을(를) 삭제할까요?`)) return;
      try {
        await invoke(CMD.DELETE_PRESET, { name: p.name });
        toast(`프리셋 삭제: ${p.name}`);
        await refreshPresets("");
      } catch (e) { toast(`delete_preset 실패: ${errText(e)}`, true); }
    });
  }

  // =====================================================================
  // Video Studio
  // =====================================================================
  const V_NUM = ["keyframe_interval", "ema_alpha", "depth_ema", "tone_ema", "depth_scale", "max_gain",
    "bluewater_protect", "contrast", "chroma_denoise", "crf"];
  const V_INT = new Set(["keyframe_interval", "crf"]);
  function videoSettings() {
    const s = { provider: $("v_provider").value, preset: $("v_preset").value, interpolate: $("v_interpolate").checked };
    for (const k of V_NUM) {
      const v = parseFloat($(`v_${k}`).value);
      s[k] = V_INT.has(k) ? Math.round(v) : v;
    }
    return s;
  }
  function restoreVideoSettings() {
    const s = store.get("aqua.videoSettings", null);
    if (!s) return;
    for (const k of V_NUM) if (s[k] !== undefined) $(`v_${k}`).value = s[k];
    if (s.provider) $("v_provider").value = s.provider;
    if (s.preset) $("v_preset").value = s.preset;
    if (s.interpolate !== undefined) $("v_interpolate").checked = !!s.interpolate;
  }
  function updateVideoButtons() {
    const v = state.video;
    const ready = !!v.input && !!$("videoOutputPath").value.trim() && !v.running;
    $("videoPreviewBtn").disabled = !ready;
    $("videoFullBtn").disabled = !ready;
    $("videoCancelBtn").disabled = !v.running;
    $("videoRevealBtn").disabled = !(v.lastOutput || $("videoOutputPath").value.trim());
  }
  function suggestOutput(input) {
    return `${dirname(input)}${sep(input)}${stem(input)}_seathru.mp4`;
  }
  function setVideoCaption(id, text) {
    const el = $(id);
    if (el) el.textContent = text;
  }
  async function prepareOriginalProxy(path, codecLabel, maxSeconds) {
    const seq = ++state.video.proxySeq;
    const tag = codecLabel ? codecLabel.toUpperCase() : "HEVC";
    setVideoCaption("videoOrigCaption", `Original · ${tag} 미리보기 변환 중…`);
    try {
      const res = await invoke(CMD.PREPARE_VIDEO_PREVIEW, { path, max_seconds: maxSeconds ?? null });
      if (seq !== state.video.proxySeq || state.video.input !== path) return;
      const proxyPath = pick(res, "proxy_path", "path") || path;
      const transcoded = !!pick(res, "transcoded");
      state.video.proxyPath = proxyPath;
      setVideoSource($("videoOriginal"), proxyPath);
      if (transcoded) {
        const capNote = maxSeconds ? `${Math.round(maxSeconds)}초 ` : "";
        setVideoCaption("videoOrigCaption", `Original (${capNote}H.264 미리보기)`);
      } else {
        setVideoCaption("videoOrigCaption", "Original");
      }
    } catch (e) {
      if (seq !== state.video.proxySeq || state.video.input !== path) return;
      setVideoCaption("videoOrigCaption", `Original (${tag} 미리보기 실패)`);
      toast(`원본 미리보기 변환 실패: ${errText(e)}`, true, 5000);
    }
  }
  async function pickVideo() {
    let res;
    try { res = await invoke(CMD.PICK_FILES, { kind: "video", multiple: false }); } catch (e) { toast(errText(e), true); return; }
    const path = asPaths(res)[0];
    if (!path) return;
    state.video.input = path;
    state.video.proxySeq++;
    state.video.proxyPath = "";
    $("videoInputPath").value = path;
    $("videoInputPath").title = path;
    $("videoOutputPath").value = suggestOutput(path);
    setVideoSource($("videoOriginal"), "");
    setVideoSource($("videoRestored"), "");
    setVideoCaption("videoOrigCaption", "Original");
    state.video.lastOutput = "";
    updateVideoButtons();
    try {
      const p = await invoke(CMD.PROBE_VIDEO, { path });
      state.video.probe = p;
      const w = pick(p, "width"), h = pick(p, "height");
      const fps = num(pick(p, "fps", "frame_rate", "avg_fps"));
      const frames = pick(p, "frame_count", "frames", "nb_frames");
      const dur = num(pick(p, "duration_sec", "duration", "duration_s"));
      const audio = pick(p, "has_audio", "audio");
      const color = pick(p, "color_space", "colorspace", "color_primaries") || "";
      const codec = String(pick(p, "codec_name", "codec") || "");
      const needsProxy = !!pick(p, "needs_preview_proxy");
      const codecBadge = codec && !/^h264$/i.test(codec) ? ` (${codec.toUpperCase()})` : "";
      $("probeRes").textContent = w && h ? `${w}×${h}${codecBadge}` : "–";
      $("probeFps").textContent = fps !== undefined ? fps.toFixed(3).replace(/\.?0+$/, "") : "–";
      $("probeFrames").textContent = frames ?? "–";
      $("probeDuration").textContent = dur !== undefined ? `${fmtClock(dur)} (${dur.toFixed(1)} s)` : "–";
      $("probeAudio").textContent = audio === undefined ? "–" : (typeof audio === "string" ? audio : (audio ? "있음 (copy)" : "없음"));
      $("probeColor").textContent = color ? `${color}${/709/.test(color) ? " ✓" : ""}` : "–";
      $("probeColor").title = /709/.test(color) ? "BT.709 색공간 유지" : "";
      if (needsProxy && !bridge.mock) {
        const capSecs = dur !== undefined && dur > 90 ? 15 : null;
        prepareOriginalProxy(path, codec, capSecs);
      } else {
        setVideoSource($("videoOriginal"), path);
      }
    } catch (e) {
      toast(`probe_video 실패: ${errText(e)}`, true);
      setVideoSource($("videoOriginal"), path);
    }
  }
  async function pickVideoOutput() {
    const cur = $("videoOutputPath").value.trim() || (state.video.input ? suggestOutput(state.video.input) : "output_seathru.mp4");
    let res;
    try { res = await invoke(CMD.PICK_SAVE_PATH, { default_name: basename(cur), extension: "mp4" }); } catch (e) { toast(errText(e), true); return; }
    const out = asPaths(res)[0];
    if (!out) return;
    $("videoOutputPath").value = out;
    updateVideoButtons();
  }
  async function startVideo(previewSeconds) {
    const v = state.video;
    const output = $("videoOutputPath").value.trim();
    if (!v.input || !output) return;
    const settings = videoSettings();
    store.set("aqua.videoSettings", settings);
    const req = {
      input_path: v.input,
      output_path: output,
      model_path: state.modelPath || null,
      mock_depth: !!state.mockDepth,
      ...settings,
      preview_clip_seconds: previewSeconds,
    };
    resetVideoProgress();
    setVideoStatus("running", previewSeconds ? "10초 미리보기" : "전체 복원");
    v.running = true;
    updateVideoButtons();
    try {
      const res = await invoke(CMD.START_VIDEO_JOB, { req });
      v.jobId = typeof res === "string" || typeof res === "number" ? res : pick(res, "job_id", "id");
      v.pendingOutput = pick(res, "output_path") || output;
      $("videoMessage").textContent = `job ${v.jobId} · ${basename(v.pendingOutput)}`;
    } catch (e) {
      v.running = false;
      setVideoStatus("error", "실패");
      $("videoMessage").textContent = errText(e);
      toast(`start_video_job 실패: ${errText(e)}`, true);
      updateVideoButtons();
    }
  }
  function resetVideoProgress() {
    $("videoBar").style.width = "0%";
    $("videoPct").textContent = "0%";
    $("videoProgress").setAttribute("aria-valuenow", "0");
    $("videoFrames").textContent = "0 / 0";
    $("videoFps").textContent = "– fps";
    $("videoElapsed").textContent = "–";
    $("videoEta").textContent = "–";
    $("videoMessage").textContent = "";
  }
  function setVideoStatus(cls, text) {
    const s = $("videoStatus");
    s.className = `status ${cls}`;
    s.textContent = text;
  }
  function onVideoProgress(p) {
    const v = state.video;
    const jid = pick(p, "job_id", "id");
    if (v.jobId !== null && v.jobId !== undefined && jid !== undefined && String(jid) !== String(v.jobId)) return;
    const processed = num(pick(p, "processed", "processed_frames", "frame", "done")) ?? 0;
    const total = num(pick(p, "total", "total_frames", "frames")) ?? 0;
    let pct = num(pick(p, "pct", "percent", "progress"));
    if (pct === undefined) pct = total ? (processed / total) * 100 : 0;
    if (pct <= 1 && pick(p, "progress") !== undefined && pick(p, "pct", "percent") === undefined) pct *= 100;
    pct = Math.max(0, Math.min(100, pct));
    $("videoBar").style.width = `${pct}%`;
    $("videoPct").textContent = `${pct.toFixed(1)}%`;
    $("videoProgress").setAttribute("aria-valuenow", String(Math.round(pct)));
    $("videoFrames").textContent = `${processed} / ${total || "?"}`;
    $("videoFps").textContent = `${fmt(pick(p, "fps"), 1)} fps`;
    $("videoElapsed").textContent = fmtClock(pick(p, "elapsed_sec", "elapsed"));
    $("videoEta").textContent = fmtClock(pick(p, "eta_sec", "eta"));
    const msg = pick(p, "message", "stage");
    if (msg) $("videoMessage").textContent = String(msg);
    const status = String(pick(p, "status", "state") || "running").toLowerCase();
    if (/^(done|finished|complete|completed|success|succeeded)$/.test(status)) {
      v.running = false; v.jobId = null;
      v.lastOutput = pick(p, "output_path", "output") || v.pendingOutput || $("videoOutputPath").value;
      setVideoStatus("done", "완료");
      $("videoBar").style.width = "100%"; $("videoPct").textContent = "100%";
      $("videoOriginal").pause();
      setVideoSource($("videoRestored"), v.lastOutput, true);
      toast(`영상 복원 완료: ${basename(v.lastOutput)}`);
    } else if (/^(error|failed|failure)$/.test(status)) {
      v.running = false; v.jobId = null;
      setVideoStatus("error", "오류");
      toast(`영상 복원 오류: ${pick(p, "error", "message") || "unknown"}`, true);
    } else if (/^(cancel|cancelled|canceled)$/.test(status)) {
      v.running = false; v.jobId = null;
      setVideoStatus("cancelled", "취소됨");
    } else {
      setVideoStatus("running", status === "running" ? "처리 중" : status);
    }
    updateVideoButtons();
  }
  async function cancelJob(jobId, label) {
    if (jobId === null || jobId === undefined) return;
    try { await invoke(CMD.CANCEL_JOB, { job_id: jobId }); toast(`${label} 취소 요청됨`); }
    catch (e) { toast(`cancel_job 실패: ${errText(e)}`, true); }
  }

  // --- synchronized comparison player ---
  function isPlayableVideo(el) {
    return !!(
      el &&
      (el.currentSrc || el.getAttribute("src")) &&
      el.readyState >= 1 &&
      isFinite(el.duration) &&
      el.duration > 0 &&
      el.videoWidth > 0 &&
      el.videoHeight > 0
    );
  }
  function setVideoSource(el, path) {
    if (!path) { el.pause(); el.removeAttribute("src"); el.load(); syncVideoPlayers(); return; }
    // Strip Windows extended-length UNC prefix if present before convertFileSrc
    const cleanPath = String(path).replace(/^\\\\\?\\/, "");
    const src = bridge.fileSrc(cleanPath);
    el.pause();
    el.removeAttribute("src");
    el.load();
    el.src = src;
    el.load();
    syncVideoPlayers();
  }
  function getVideoRoles() {
    const a = $("videoOriginal"), b = $("videoRestored");
    const aOk = isPlayableVideo(a), bOk = isPlayableVideo(b);
    // Prefer restored clip as master so a 10s preview compares cleanly over 0:00-0:10.
    const master = bOk ? b : (aOk ? a : null);
    const slave = aOk && bOk ? a : null;
    return { a, b, aOk, bOk, master, slave };
  }
  function syncVideoPlayers() {
    const { a, b, master } = getVideoRoles();
    const hasSrc = !!(a.getAttribute("src") || b.getAttribute("src"));
    $("videoPlayBtn").disabled = !hasSrc;
    $("videoScrub").disabled = !master;
    if (!master) {
      $("videoScrub").value = "0";
      $("videoTime").textContent = "0:00 / 0:00";
      return;
    }
    if (master.duration > 0) {
      $("videoScrub").value = String(Math.round((master.currentTime / master.duration) * 1000));
    }
    $("videoTime").textContent = `${fmtClock(master.currentTime)} / ${fmtClock(master.duration)}`;
  }
  function initVideoPlayer() {
    const a = $("videoOriginal"), b = $("videoRestored"), play = $("videoPlayBtn"), scrub = $("videoScrub");
    let scrubbing = false;

    play.addEventListener("click", async () => {
      const { master: m, slave: s } = getVideoRoles();
      if (!m) {
        toast("영상을 아직 불러오지 못했습니다. 미리보기 변환이 진행 중이면 잠시 기다려 주세요.", true);
        return;
      }
      if (m.paused) {
        if (m.duration && m.currentTime >= m.duration - 0.05) m.currentTime = 0;
        if (s && Math.abs(s.currentTime - m.currentTime) > 0.05) {
          s.currentTime = Math.min(m.currentTime, s.duration || m.currentTime);
        }
        try {
          await m.play();
          if (s && m.currentTime < (s.duration || 0) - 0.05) s.play().catch(() => {});
        } catch (e) { toast(`재생 실패: ${errText(e)}`, true); }
      } else {
        a.pause(); b.pause();
      }
    });

    for (const el of [a, b]) {
      el.addEventListener("play", () => { if (el === getVideoRoles().master) play.textContent = "❚❚ 일시정지"; });
      el.addEventListener("pause", () => {
        const { master: m, slave: s } = getVideoRoles();
        if (el === m) {
          play.textContent = "▶ 재생";
          if (s && !s.paused) s.pause();
        }
      });
      el.addEventListener("ended", () => {
        const { master: m, slave: s } = getVideoRoles();
        if (el === m) {
          play.textContent = "▶ 재생";
          if (s) s.pause();
        }
      });
      const onLoaded = () => {
        // Fallback: if Original loaded audio-only (videoWidth === 0, e.g. HEVC without extension), auto-proxy it.
        if (el === a && !bridge.mock && el.readyState >= 1 && el.videoWidth === 0 && state.video.input && !state.video.proxyPath) {
          const dur = num(pick(state.video.probe, "duration_sec", "duration"));
          prepareOriginalProxy(state.video.input, pick(state.video.probe, "codec_name") || "HEVC", dur && dur > 90 ? 15 : null);
          syncVideoPlayers();
          return;
        }
        const { master: m, slave: s } = getVideoRoles();
        if (m && s) {
          const target = Math.min(m.currentTime || 0, s.duration || 0);
          if (Math.abs(s.currentTime - target) > 0.05) s.currentTime = target;
          if (!m.paused && s.paused && m.currentTime < (s.duration || 0) - 0.05) s.play().catch(() => {});
        }
        syncVideoPlayers();
      };
      el.addEventListener("loadedmetadata", onLoaded);
      el.addEventListener("loadeddata", onLoaded);
      el.addEventListener("timeupdate", () => {
        const { master: m, slave: s } = getVideoRoles();
        if (el !== m) return;
        if (!scrubbing && m.duration) scrub.value = String(Math.round((m.currentTime / m.duration) * 1000));
        if (s) {
          if (m.currentTime >= (s.duration || 0) - 0.04) {
            if (!s.paused) s.pause();
          } else if (!m.paused && Math.abs(s.currentTime - m.currentTime) > 0.12) {
            s.currentTime = Math.min(m.currentTime, s.duration || m.currentTime);
          }
        }
        syncVideoPlayers();
      });
      el.addEventListener("error", () => {
        if (!el.getAttribute("src")) return;
        if (el === a && !bridge.mock && state.video.input && !state.video.proxyPath) {
          const dur = num(pick(state.video.probe, "duration_sec", "duration"));
          prepareOriginalProxy(state.video.input, pick(state.video.probe, "codec_name") || "HEVC", dur && dur > 90 ? 15 : null);
          syncVideoPlayers();
          return;
        }
        const label = el === a ? "원본 영상" : "복원 영상";
        const code = el.error ? el.error.code : 0;
        if (code === 3 || code === 4) {
          toast(`${label} 코덱/경로를 내장 플레이어에서 재생할 수 없습니다. '폴더에서 열기'를 이용하세요.`, true, 5500);
        }
        syncVideoPlayers();
      });
    }

    scrub.addEventListener("input", () => {
      scrubbing = true;
      const { a: va, b: vb, master: m } = getVideoRoles();
      if (!m || !m.duration) return;
      const t = (parseInt(scrub.value, 10) / 1000) * m.duration;
      if (isFinite(t)) {
        if (isPlayableVideo(va)) va.currentTime = Math.min(t, va.duration || t);
        if (isPlayableVideo(vb)) vb.currentTime = Math.min(t, vb.duration || t);
      }
      syncVideoPlayers();
    });
    scrub.addEventListener("change", () => { scrubbing = false; });
  }

  function initVideo() {
    restoreVideoSettings();
    $("videoPickBtn").addEventListener("click", pickVideo);
    $("videoOutBtn").addEventListener("click", pickVideoOutput);
    $("videoOutputPath").addEventListener("input", updateVideoButtons);
    $("videoPreviewBtn").addEventListener("click", () => startVideo(10));
    $("videoFullBtn").addEventListener("click", () => startVideo(null));
    $("videoCancelBtn").addEventListener("click", () => cancelJob(state.video.jobId, "영상 작업"));
    $("videoRevealBtn").addEventListener("click", () => openInShell(state.video.lastOutput || $("videoOutputPath").value.trim()));
    for (const el of document.querySelectorAll("#panel-video .grid-form input, #panel-video .grid-form select")) {
      el.addEventListener("change", () => store.set("aqua.videoSettings", videoSettings()));
    }
    initVideoPlayer();
    updateVideoButtons();
  }

  // =====================================================================
  // Batch & Settings
  // =====================================================================
  function renderBatchQueue() {
    const q = $("batchQueue");
    q.innerHTML = "";
    if (!state.batch.files.length) { q.innerHTML = '<li class="muted">대기열이 비어 있습니다</li>'; }
    for (const f of state.batch.files) {
      const li = document.createElement("li");
      li.textContent = basename(f); li.title = f; li.dataset.path = f;
      q.appendChild(li);
    }
    $("batchOutDir").value = state.batch.outDir || "";
    $("batchOutDir").title = state.batch.outDir || "";
    updateBatchButtons();
  }
  function updateBatchButtons() {
    const b = state.batch;
    $("batchStartBtn").disabled = b.running || !b.files.length || !b.outDir;
    $("batchCancelBtn").disabled = !b.running;
    $("batchRevealBtn").disabled = !b.outDir;
    $("batchAddBtn").disabled = b.running;
    $("batchClearBtn").disabled = b.running || !b.files.length;
  }
  function batchParams() {
    const src = $("batchParamsSource").value;
    if (src !== "__current__") {
      const p = state.presets.find((x) => x.name === src);
      if (p && p.params) {
        const out = { ...DEFAULT_PARAMS };
        for (const k of TUNE_KEYS) if (p.params[k] !== undefined) out[k] = p.params[k];
        return out;
      }
    }
    return currentParams();
  }
  function batchLog(text, cls = "") {
    const li = document.createElement("li");
    li.textContent = text; if (cls) li.className = cls;
    const log = $("batchLog");
    log.appendChild(li);
    log.scrollTop = log.scrollHeight;
  }
  async function startBatch() {
    const b = state.batch;
    if (!b.files.length || !b.outDir) return;
    const src = $("batchParamsSource").value;
    const req = {
      inputs: b.files.slice(),
      output_dir: b.outDir,
      format: $("batchFormat").value,
      params: batchParams(),
      preset: src === "__current__" ? null : src,
      model_path: state.modelPath || null,
      provider: state.photoProvider,
      mock_depth: !!state.mockDepth,
    };
    $("batchLog").innerHTML = "";
    for (const li of $("batchQueue").children) li.className = "";
    setBatchProgress(0, b.files.length);
    b.running = true; b.done = 0;
    updateBatchButtons();
    try {
      const res = await invoke(CMD.START_BATCH_PHOTOS, { req });
      b.jobId = typeof res === "string" || typeof res === "number" ? res : pick(res, "job_id", "id");
      batchLog(`▶ job ${b.jobId} · ${b.files.length}장 · ${req.format}${req.preset ? ` · ${req.preset}` : ""}`);
    } catch (e) {
      b.running = false;
      updateBatchButtons();
      batchLog(`start_batch_photos 실패: ${errText(e)}`, "error");
      toast(`start_batch_photos 실패: ${errText(e)}`, true);
    }
  }
  function setBatchProgress(done, total, pctOverride) {
    const pct = pctOverride !== undefined ? pctOverride : (total ? (done / total) * 100 : 0);
    $("batchBar").style.width = `${pct}%`;
    $("batchPct").textContent = `${Math.round(pct)}% · ${done}/${total}`;
    $("batchProgress").setAttribute("aria-valuenow", String(Math.round(pct)));
  }
  function onBatchProgress(p) {
    const b = state.batch;
    const jid = pick(p, "job_id", "id");
    if (b.jobId !== null && b.jobId !== undefined && jid !== undefined && String(jid) !== String(b.jobId)) return;
    const total = num(pick(p, "total", "total_files")) ?? b.files.length;
    const done = num(pick(p, "done", "completed", "processed")) ?? b.done;
    b.done = done;
    const pct = num(pick(p, "pct", "percent"));
    setBatchProgress(done, total, pct);
    const file = pick(p, "current_file", "file", "input", "input_path", "current");
    const status = String(pick(p, "status", "state") || "").toLowerCase();
    if (file) {
      const li = [...$("batchQueue").children].find((x) => x.dataset.path === file);
      const fileStatus = String(pick(p, "file_status") || status);
      if (li) li.className = /error|fail/.test(fileStatus) ? "error" : (/run|start|processing/.test(fileStatus) ? "active" : "done");
      if (/error|fail/.test(fileStatus)) batchLog(`✗ ${basename(file)} — ${pick(p, "error", "message") || "error"}`, "error");
      else if (!/run|start|processing/.test(fileStatus)) {
        const out = pick(p, "output", "output_path");
        const ms = pick(p, "elapsed_ms");
        batchLog(`✓ ${basename(file)}${out ? ` → ${basename(out)}` : ""}${ms ? ` (${Math.round(ms)} ms)` : ""}`, "ok");
      }
    }
    if (/^(done|finished|complete|completed|success|succeeded)$/.test(status) && (!file || done >= total)) {
      b.running = false; b.jobId = null;
      setBatchProgress(total, total, 100);
      batchLog(`■ 완료: ${done}/${total}`);
      toast(`일괄 복원 완료 (${done}/${total})`);
    } else if (/^(cancel|cancelled|canceled)$/.test(status)) {
      b.running = false; b.jobId = null; batchLog("■ 취소됨", "error");
    } else if (/^(error|failed)$/.test(status) && !file) {
      b.running = false; b.jobId = null; batchLog(`■ 오류: ${pick(p, "error", "message") || ""}`, "error");
    }
    updateBatchButtons();
  }
  async function openInShell(path) {
    if (!path) return;
    try { await invoke(CMD.OPEN_IN_SHELL, { path }); } catch (e) { toast(`open_in_shell 실패: ${errText(e)}`, true); }
  }
  function initBatch() {
    $("batchAddBtn").addEventListener("click", async () => {
      let res;
      try { res = await invoke(CMD.PICK_FILES, { kind: "photo", multiple: true }); } catch (e) { toast(errText(e), true); return; }
      const paths = asPaths(res);
      const set = new Set(state.batch.files);
      for (const p of paths) set.add(p);
      state.batch.files = [...set];
      store.set("aqua.batchFiles", state.batch.files);
      renderBatchQueue();
    });
    $("batchClearBtn").addEventListener("click", () => { state.batch.files = []; store.set("aqua.batchFiles", []); renderBatchQueue(); });
    $("batchOutBtn").addEventListener("click", async () => {
      let res;
      try { res = await invoke(CMD.PICK_FILES, { kind: "folder", multiple: false }); } catch (e) { toast(errText(e), true); return; }
      const dir = asPaths(res)[0];
      if (!dir) return;
      state.batch.outDir = dir;
      store.set("aqua.batchOut", dir);
      renderBatchQueue();
    });
    $("batchStartBtn").addEventListener("click", startBatch);
    $("batchCancelBtn").addEventListener("click", () => cancelJob(state.batch.jobId, "일괄 작업"));
    $("batchRevealBtn").addEventListener("click", () => openInShell(state.batch.outDir));
    renderBatchQueue();
  }
  function initSettings() {
    $("mockDepth").checked = !!state.mockDepth;
    $("photoProvider").value = state.photoProvider;
    $("modelPickBtn").addEventListener("click", async () => {
      let res;
      try { res = await invoke(CMD.PICK_FILES, { kind: "model", multiple: false }); } catch (e) { toast(errText(e), true); return; }
      const p = asPaths(res)[0];
      if (!p) return;
      state.modelPath = p;
      store.set("aqua.modelPath", p);
      toast(`모델 선택: ${basename(p)}`);
      refreshAppInfo();
    });
    $("mockDepth").addEventListener("change", (e) => { state.mockDepth = e.target.checked; store.set("aqua.mockDepth", state.mockDepth); refreshAppInfo(); });
    $("photoProvider").addEventListener("change", (e) => { state.photoProvider = e.target.value; store.set("aqua.photoProvider", state.photoProvider); });
    $("openPresetsBtn").addEventListener("click", () => openInShell(pick(state.info, "presets_dir", "preset_dir")));
    $("refreshInfoBtn").addEventListener("click", refreshAppInfo);
  }

  // =====================================================================
  // Boot
  // =====================================================================
  async function boot() {
    if (bridge.mock) $("bridgeBadge").hidden = false;
    initTabs();
    initPhotoToolbar();
    initCurtain();
    initSliders();
    initPresets();
    initVideo();
    initBatch();
    initSettings();
    try {
      await bridge.listen(EVT.VIDEO_PROGRESS, onVideoProgress);
      await bridge.listen(EVT.BATCH_PROGRESS, onBatchProgress);
    } catch (e) { toast(`이벤트 구독 실패: ${errText(e)}`, true); }
    await refreshAppInfo();
    await refreshPresets();
    if (state.dirs.length) await discoverDirs(state.dirs);
    // Browser preview helpers: index.html#demo auto-opens sample data, #video / #batch pick a tab.
    if (bridge.mock) {
      const hash = location.hash.slice(1).split(",");
      if (hash.includes("demo")) { await openFiles(); }
      for (const t of TAB_IDS) if (hash.includes(t)) selectTab(t);
      if (hash.includes("demo") && hash.includes("video")) { await pickVideo(); startVideo(10); }
      if (hash.includes("demo") && hash.includes("batch")) {
        state.batch.files = await invoke(CMD.PICK_FILES, { kind: "photo", multiple: true });
        state.batch.outDir = "C:\\Dive\\Okinawa\\out";
        renderBatchQueue(); startBatch();
      }
    }
  }

  // =====================================================================
  // Browser Preview Mock Bridge (no Tauri runtime)
  // =====================================================================
  function createMockBridge() {
    const listeners = {};
    const emit = (evt, payload) => (listeners[evt] || []).forEach((cb) => { try { cb(payload); } catch (e) { console.error(e); } });
    const delay = (ms) => new Promise((r) => setTimeout(r, ms));
    const jobs = {};
    let jobCounter = 0;
    const photos = {};
    const userPresets = {};
    const BUILTINS = {
      "Deep Reef": { ...DEFAULT_PARAMS, max_gain: 10, bluewater_protect: 0.5, far_desat_strength: 0.35, contrast_strength: 0.4 },
      "Open Bluewater": { ...DEFAULT_PARAMS, max_gain: 5, bluewater_protect: 0.75, far_desat_strength: 0.5, far_desat_start_frac: 0.5, auto_z_clip: true },
      "Close-up Coral": { ...DEFAULT_PARAMS, max_gain: 6, bluewater_protect: 0.2, near_preserve_z: 0.3, chroma_denoise_strength: 4, contrast_strength: 0.45 },
    };
    const W = 960, H = 640;

    function scene() {
      const c = document.createElement("canvas"); c.width = W; c.height = H;
      const g = c.getContext("2d");
      const sky = g.createLinearGradient(0, 0, 0, H);
      sky.addColorStop(0, "#5fd4c8"); sky.addColorStop(0.45, "#1d8c8f"); sky.addColorStop(1, "#0c4a52");
      g.fillStyle = sky; g.fillRect(0, 0, W, H);
      let s = 7; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
      for (let i = 0; i < 70; i++) {
        const y = H * (0.55 + 0.45 * rnd()), x = W * rnd(), r = 12 + 50 * rnd() * (y / H);
        const hue = [8, 20, 35, 300, 140][i % 5];
        g.fillStyle = `hsl(${hue} ${55 + 30 * rnd()}% ${30 + 25 * rnd()}%)`;
        g.beginPath(); g.ellipse(x, y, r * 1.3, r, 0, 0, Math.PI * 2); g.fill();
      }
      for (let i = 0; i < 14; i++) {
        const x = W * rnd(), y = H * (0.2 + 0.4 * rnd());
        g.fillStyle = "#f9b04a"; g.beginPath(); g.ellipse(x, y, 16, 7, 0, 0, Math.PI * 2); g.fill();
      }
      // underwater cast: crush red, add haze
      const img = g.getImageData(0, 0, W, H), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        const y = (i / 4 / W) / H, haze = 0.15 + 0.5 * (1 - y);
        d[i] = d[i] * 0.35 + 40 * haze; d[i + 1] = d[i + 1] * 0.8 + 120 * haze; d[i + 2] = d[i + 2] * 0.85 + 125 * haze;
      }
      g.putImageData(img, 0, 0);
      return c;
    }
    function depthMap() {
      const c = document.createElement("canvas"); c.width = W; c.height = H;
      const g = c.getContext("2d"), gr = g.createLinearGradient(0, 0, 0, H);
      gr.addColorStop(0, "#fde68a"); gr.addColorStop(0.5, "#c2410c"); gr.addColorStop(1, "#1e1b4b");
      g.fillStyle = gr; g.fillRect(0, 0, W, H);
      return c.toDataURL("image/jpeg", 0.85).split(",")[1];
    }
    function restore(src, p, draft) {
      const scale = draft ? 0.5 : 1, w = Math.round(W * scale), h = Math.round(H * scale);
      const c = document.createElement("canvas"); c.width = w; c.height = h;
      const g = c.getContext("2d"); g.drawImage(src, 0, 0, w, h);
      const img = g.getImageData(0, 0, w, h), d = img.data;
      const gain = Math.min(p.max_gain, 20) / 8, st = p.strength, con = 1 + p.contrast_strength * 0.6;
      for (let i = 0; i < d.length; i += 4) {
        const y = (i / 4 / w) / h, far = 1 - y;
        const prot = far > p.far_desat_start_frac ? p.bluewater_protect * (far - p.far_desat_start_frac) / (1 - p.far_desat_start_frac) : 0;
        let r = d[i] - 40 * (0.15 + 0.5 * far), gg = d[i + 1] - 110 * (0.15 + 0.5 * far), b = d[i + 2] - 110 * (0.15 + 0.5 * far);
        r = r * 2.6 * gain; gg = gg * 1.25; b = b * 1.15;
        const k = st * (1 - prot);
        r = d[i] * (1 - k) + r * k; gg = d[i + 1] * (1 - k) + gg * k; b = d[i + 2] * (1 - k) + b * k;
        const m = (r + gg + b) / 3, sat = 1 - p.far_desat_strength * prot;
        r = m + (r - m) * sat; gg = m + (gg - m) * sat; b = m + (b - m) * sat;
        d[i] = (r - 128) * con + 128; d[i + 1] = (gg - 128) * con + 128; d[i + 2] = (b - 128) * con + 128;
      }
      g.putImageData(img, 0, 0);
      return c.toDataURL("image/jpeg", draft ? 0.7 : 0.9).split(",")[1];
    }
    function runJob(kind, req, total, fps) {
      const id = `mock-${kind}-${++jobCounter}`;
      const job = jobs[id] = { cancelled: false };
      const t0 = Date.now();
      (async () => {
        for (let i = 1; i <= total; i++) {
          await delay(kind === "video" ? 40 : 450);
          if (job.cancelled) {
            emit(kind === "video" ? EVT.VIDEO_PROGRESS : EVT.BATCH_PROGRESS, { job_id: id, status: "cancelled", processed: i - 1, done: i - 1, total });
            return;
          }
          const el = (Date.now() - t0) / 1000;
          if (kind === "video") {
            emit(EVT.VIDEO_PROGRESS, { job_id: id, status: i === total ? "done" : "running", processed: i, total,
              pct: (i / total) * 100, fps, elapsed_sec: el, eta_sec: (el / i) * (total - i), output_path: req.output_path });
          } else {
            const file = req.inputs[i - 1];
            emit(EVT.BATCH_PROGRESS, { job_id: id, status: i === total ? "done" : "running", file, file_status: "done",
              output: `${req.output_dir}${sep(req.output_dir)}${stem(file)}_seathru.${req.format}`, done: i, total, pct: (i / total) * 100, elapsed_ms: 420 });
          }
        }
      })();
      return id;
    }
    const handlers = {
      async get_app_info() {
        return { version: "0.2.0-preview", provider: "cpu", directml_available: false, model_path: "", model_ok: false,
          ffmpeg: null, ffmpeg_ok: false, presets_dir: "%APPDATA%\\aqua-studio\\presets", mock: true };
      },
      async discover_photos({ dirs }) {
        return { photos: dirs.flatMap((d) => ["P1010001.ORF", "P1010002.ORF", "P1010007.JPG"].map((n) => ({ path: `${d}\\${n}`, name: n, dir: d }))) };
      },
      async pick_files({ kind, multiple }) {
        await delay(120);
        if (kind === "folder") return "C:\\Dive\\Okinawa";
        if (kind === "model") return "C:\\Aqua\\models\\depth_anything_v2_small.onnx";
        if (kind === "video") return "C:\\Dive\\Okinawa\\reef_pass.mp4";
        const files = ["C:\\Dive\\Okinawa\\P1010012.ORF", "C:\\Dive\\Okinawa\\P1010013.ORF", "C:\\Dive\\Okinawa\\P1010021.ORF"];
        return multiple ? files : files[0];
      },
      async pick_save_path({ default_name }) { await delay(80); return `C:\\Dive\\Okinawa\\out\\${default_name}`; },
      async load_photo({ path, refit }) {
        await delay(refit ? 900 : 700);
        const id = `mock-photo-${path}`;
        photos[id] = photos[id] || scene();
        return {
          photo_id: id, width: 5184, height: 3888, preview_width: W, preview_height: H, provider: "cpu (mock)",
          original_jpeg_b64: photos[id].toDataURL("image/jpeg", 0.9).split(",")[1], depth_jpeg_b64: depthMap(),
          timings: { load_ms: 180, depth_ms: 420, fit_ms: 310 },
          backscatter_params: [{ channel: "R", B_inf: 0.0412, beta_B: 1.82 }, { channel: "G", B_inf: 0.3051, beta_B: 0.93 }, { channel: "B", B_inf: 0.3388, beta_B: 0.88 }],
          atten_params: [{ rmse: 0.0213 }, { rmse: 0.0141 }, { rmse: 0.0127 }],
          diagnostics: { gain_cap_fraction: 0.0184, water_mask_mean: 0.2731 },
        };
      },
      async render_photo({ photo_id, tier, params }) {
        const t0 = performance.now();
        await delay(tier === "draft" ? 15 + Math.random() * 40 : 90 + Math.random() * 80);
        const src = photos[photo_id];
        if (!src) throw new Error("unknown photo_id");
        const b64 = restore(src, params, tier === "draft");
        return { jpeg_b64: b64, tier, render_ms: performance.now() - t0, diagnostics: { gain_cap_fraction: 0.01 * params.max_gain / 4, water_mask_mean: 0.2731 } };
      },
      async close_photo({ photo_id }) {
        if (photo_id) delete photos[photo_id];
        else for (const k of Object.keys(photos)) delete photos[k];
        return true;
      },
      async save_photo({ output_path }) { await delay(900); return { output_path, elapsed_ms: 880 }; },
      async list_presets() {
        return [...Object.entries(BUILTINS).map(([name, params]) => ({ name, builtin: true, params })),
          ...Object.entries(userPresets).map(([name, params]) => ({ name, builtin: false, params }))];
      },
      async save_preset({ name, params }) { if (BUILTINS[name]) throw new Error("기본 프리셋은 덮어쓸 수 없습니다"); userPresets[name] = params; return { ok: true }; },
      async delete_preset({ name }) { delete userPresets[name]; return { ok: true }; },
      async probe_video() {
        return { width: 3840, height: 2160, fps: 29.97, frame_count: 1798, duration_sec: 59.99, has_audio: true, color_space: "bt709", codec_name: "h264", pix_fmt: "yuv420p", needs_preview_proxy: false };
      },
      async prepare_video_preview({ path, max_seconds }) {
        return { proxy_path: path, transcoded: false, codec_name: "h264", max_seconds: max_seconds ?? null };
      },
      async start_video_job({ req }) {
        const fps = req.provider === "cpu" ? 6.2 : 24.8;
        const total = req.preview_clip_seconds ? Math.round(req.preview_clip_seconds * 29.97) : 1798;
        return { job_id: runJob("video", req, Math.min(total, 300), fps) };
      },
      async start_batch_photos({ req }) { return { job_id: runJob("batch", req, req.inputs.length, 0) }; },
      async cancel_job({ job_id }) { if (jobs[job_id]) jobs[job_id].cancelled = true; return { ok: true }; },
      async open_in_shell({ path }) { toast(`(mock) 탐색기에서 열기: ${path}`); return { ok: true }; },
    };
    return {
      mock: true,
      async invoke(cmd, args = {}) {
        const h = handlers[cmd];
        if (!h) throw new Error(`mock: unknown command ${cmd}`);
        return h(args);
      },
      async listen(evt, cb) { (listeners[evt] = listeners[evt] || []).push(cb); return () => {}; },
      fileSrc: () => "",
    };
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
