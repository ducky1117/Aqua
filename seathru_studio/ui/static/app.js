/* Aqua Sea-Thru Studio — local preview UI (vanilla JS, no build step). */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const els = {
    photo: $("photoSelect"), badge: $("statusBadge"), refit: $("refitBtn"), depth: $("depthToggle"),
    zoom: $("zoomToggle"), saveFull: $("saveFullBtn"), presetSel: $("presetSelect"),
    presetSave: $("presetSaveBtn"), presetExport: $("presetExportBtn"), presetImport: $("presetImport"),
    viewport: $("viewport"), stage: $("stage"), before: $("beforeImg"), after: $("afterImg"),
    divider: $("divider"), afterLabel: $("afterLabel"), empty: $("emptyState"), busy: $("busyOverlay"),
    busyText: $("busyText"), toast: $("toast"), groups: $("sliderGroups"), reset: $("resetBtn"),
    telBody: $("telemetryBody"), renderMs: $("renderMs"), previewSize: $("previewSize"),
    fullSize: $("fullSize"), fitTime: $("fitTime"), depthRange: $("depthRange"),
  };

  const DEBOUNCE_MS = 80;   // draft re-render while dragging
  const SETTLE_MS = 220;    // full-preview re-render once the slider rests
  const state = {
    caps: null, params: {}, photoId: "", loaded: false, split: 50, zoom: false, depthView: false,
    natural: { w: 0, h: 0 }, renderCtrl: null, renderSeq: 0, debounce: null, settle: null, afterUrl: null, controls: {},
  };

  // ---------- helpers ----------
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (_) { /* ignore */ } },
  };

  async function api(path, opts = {}) {
    const init = { ...opts };
    if (opts.json !== undefined) {
      init.method = init.method || "POST";
      init.headers = { "Content-Type": "application/json", ...(init.headers || {}) };
      init.body = JSON.stringify(opts.json);
      delete init.json;
    }
    const res = await fetch(path, init);
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) { /* not json */ }
      throw new Error(`${res.status}: ${detail}`);
    }
    return res;
  }

  function setBadge(cls, text) {
    els.badge.className = `badge ${cls}`;
    els.badge.textContent = text;
  }

  let toastTimer = null;
  function toast(msg, isError = false, ms = 4000) {
    els.toast.textContent = msg;
    els.toast.className = isError ? "toast error" : "toast";
    els.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { els.toast.hidden = true; }, ms);
  }

  function decimals(step) {
    const s = String(step);
    return s.includes(".") ? s.split(".")[1].length : 0;
  }

  function fmt(v, d = 3) {
    return typeof v === "number" && isFinite(v) ? v.toFixed(d) : "–";
  }

  // ---------- sliders ----------
  function buildControls() {
    const caps = state.caps;
    els.groups.innerHTML = "";
    state.controls = {};
    for (const group of caps.groups) {
      const det = document.createElement("details");
      det.className = "group";
      det.open = store.get(`aqua.group.${group}`) !== "closed";
      det.addEventListener("toggle", () => store.set(`aqua.group.${group}`, det.open ? "open" : "closed"));
      const sum = document.createElement("summary");
      sum.textContent = group;
      det.appendChild(sum);
      const rows = document.createElement("div");
      rows.className = "rows";
      det.appendChild(rows);
      for (const spec of caps.params.filter((p) => p.group === group)) rows.appendChild(buildRow(spec));
      els.groups.appendChild(det);
    }
  }

  function buildRow(spec) {
    const row = document.createElement("div");
    row.className = "row";
    const head = document.createElement("div");
    head.className = "row-head";
    const label = document.createElement("label");
    label.textContent = spec.label;
    label.htmlFor = `p_${spec.name}`;
    if (spec.help) label.title = spec.help;
    head.appendChild(label);
    const ctl = { spec, row };

    if (!spec.supported) {
      row.classList.add("disabled");
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "Phase 1A";
      tag.title = "Not yet accepted by recover_scene/photo_finish; enables automatically once the core supports it.";
      label.appendChild(tag);
    }

    if (spec.kind === "choice") {
      const sel = document.createElement("select");
      sel.id = `p_${spec.name}`;
      for (const c of spec.choices) {
        const o = document.createElement("option");
        o.value = c; o.textContent = c.replace(/_/g, " ");
        sel.appendChild(o);
      }
      sel.disabled = !spec.supported;
      sel.addEventListener("change", () => { state.params[spec.name] = sel.value; scheduleRender(0); });
      row.appendChild(head);
      row.appendChild(sel);
      ctl.input = sel;
      ctl.sync = () => { sel.value = state.params[spec.name]; };
    } else {
      const val = document.createElement("span");
      val.className = "val";
      const range = document.createElement("input");
      range.type = "range";
      range.id = `p_${spec.name}`;
      range.min = spec.min; range.max = spec.max; range.step = spec.step;
      range.disabled = !spec.supported;
      const d = decimals(spec.step);
      let enable = null;

      if (spec.kind === "optional_float") {
        const opt = document.createElement("label");
        opt.className = "opt";
        enable = document.createElement("input");
        enable.type = "checkbox";
        enable.disabled = !spec.supported;
        enable.setAttribute("aria-label", `Enable ${spec.label}`);
        opt.appendChild(enable);
        opt.appendChild(document.createTextNode("on"));
        head.appendChild(opt);
        enable.addEventListener("change", () => {
          state.params[spec.name] = enable.checked ? parseFloat(range.value) : null;
          ctl.sync();
          scheduleRender(0);
        });
      }
      head.appendChild(val);
      row.appendChild(head);
      row.appendChild(range);

      range.addEventListener("input", () => {
        const v = parseFloat(range.value);
        if (enable && !enable.checked) { enable.checked = true; }
        state.params[spec.name] = v;
        val.textContent = v.toFixed(d);
        scheduleRender();
      });
      range.addEventListener("dblclick", () => {
        state.params[spec.name] = spec.default;
        ctl.sync();
        scheduleRender(0);
      });

      ctl.input = range;
      ctl.sync = () => {
        const v = state.params[spec.name];
        if (enable) {
          const on = v !== null && v !== undefined;
          enable.checked = on;
          range.value = on ? v : (spec.default ?? (spec.min + spec.max) / 2);
          range.classList.toggle("off", !on);
          val.textContent = on ? Number(v).toFixed(d) : "off";
        } else {
          range.value = v;
          val.textContent = Number(v).toFixed(d);
        }
      };
    }
    state.controls[spec.name] = ctl;
    return row;
  }

  function applyParams(p, render = true) {
    state.params = { ...state.caps.defaults, ...p };
    for (const c of Object.values(state.controls)) c.sync();
    store.set("aqua.params", JSON.stringify(state.params));
    if (render) scheduleRender(0);
  }

  // ---------- photos & loading ----------
  async function refreshPhotos(selectId) {
    const data = await (await api("/api/photos")).json();
    els.photo.innerHTML = "";
    const ph = document.createElement("option");
    ph.value = ""; ph.textContent = data.photos.length ? "— choose a photo —" : "No photos found in media dirs";
    els.photo.appendChild(ph);
    const byDir = {};
    for (const p of data.photos) (byDir[p.dir] = byDir[p.dir] || []).push(p);
    for (const [dir, list] of Object.entries(byDir)) {
      const og = document.createElement("optgroup");
      og.label = dir;
      for (const p of list) {
        const o = document.createElement("option");
        o.value = p.id;
        o.textContent = `${p.name}  ·  ${p.kind}${p.cached ? "  ✓" : ""}`;
        og.appendChild(o);
      }
      els.photo.appendChild(og);
    }
    if (selectId && data.photos.some((p) => p.id === selectId)) els.photo.value = selectId;
    return data.photos;
  }

  function setBusy(on, text) {
    els.busy.hidden = !on;
    if (text) els.busyText.textContent = text;
    for (const b of [els.refit, els.saveFull, els.photo]) b.disabled = on;
  }

  async function loadPhoto(id, refit = false) {
    if (!id) return;
    if (state.renderCtrl) state.renderCtrl.abort();
    state.photoId = id;
    state.loaded = false;
    store.set("aqua.photo", id);
    setBusy(true, refit ? "Refitting depth & physics…" : "Loading photo, estimating depth & fitting physics…");
    setBadge("fitting", refit ? "refitting…" : "fitting…");
    try {
      const tel = await (await api("/api/load", { json: { photo_id: id, refit } })).json();
      if (state.photoId !== id) return;
      showTelemetry(tel);
      state.natural = { w: tel.preview_width, h: tel.preview_height };
      await setImage(els.before, `/api/photos/${id}/original.jpg?v=${tel.fit_count}`);
      state.loaded = true;
      els.empty.hidden = true;
      els.stage.classList.add("ready");
      layout();
      setBadge("cached", tel.cache_hit ? "cached" : `fitted ${fmt(sumTimings(tel.timings_sec), 1)}s`);
      if (state.depthView) await showDepth(); else await doRender("preview");
      refreshPhotos(id).catch(() => {});
    } catch (e) {
      setBadge("error", "error");
      toast(`Load failed: ${e.message}`, true, 7000);
    } finally {
      setBusy(false);
    }
  }

  function sumTimings(t) { return Object.values(t || {}).reduce((a, b) => a + b, 0); }

  function setImage(img, src) {
    return new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(`image failed: ${src}`));
      img.src = src;
    });
  }

  function showTelemetry(t) {
    const rows = t.backscatter.map((bs, i) => {
      const at = t.attenuation[i];
      return `<tr><td class="ch-${bs.channel}">${bs.channel}</td><td>${fmt(bs.B_inf, 4)}</td>` +
        `<td>${fmt(bs.beta_B, 3)}</td><td>${fmt(at.rmse, 4)}</td></tr>`;
    });
    els.telBody.innerHTML = rows.join("");
    els.previewSize.textContent = `${t.preview_width}×${t.preview_height}`;
    els.fullSize.textContent = `${t.width}×${t.height}${t.has_color_matrix ? " · RAW matrix" : ""}`;
    els.fitTime.textContent = `${fmt(sumTimings(t.timings_sec), 2)} s (fit #${t.fit_count})`;
    els.depthRange.textContent = `${fmt(t.depth_range[0], 2)} – ${fmt(t.depth_range[1], 2)} m`;
  }

  // ---------- rendering ----------
  // delay === 0: discrete change (select, toggle, reset) -> one full-preview render.
  // Otherwise (slider drag): debounced fast "draft" renders, then one "preview" render on settle.
  function scheduleRender(delay = DEBOUNCE_MS) {
    store.set("aqua.params", JSON.stringify(state.params));
    if (!state.loaded || state.depthView) return;
    clearTimeout(state.debounce);
    clearTimeout(state.settle);
    if (delay === 0) { doRender("preview"); return; }
    state.debounce = setTimeout(() => doRender("draft"), delay);
    state.settle = setTimeout(() => doRender("preview"), SETTLE_MS);
  }

  async function doRender(tier = "preview") {
    if (!state.loaded || !state.photoId) return;
    if (state.renderCtrl) state.renderCtrl.abort();
    const ctrl = new AbortController();
    state.renderCtrl = ctrl;
    const seq = ++state.renderSeq;
    setBadge("rendering", "rendering…");
    const t0 = performance.now();
    try {
      const res = await api("/api/render", {
        json: { photo_id: state.photoId, params: state.params, tier }, signal: ctrl.signal,
      });
      const serverMs = parseFloat(res.headers.get("X-Render-Ms") || "NaN");
      const blob = await res.blob();
      if (seq !== state.renderSeq || state.depthView) return;
      const url = URL.createObjectURL(blob);
      await setImage(els.after, url);
      if (state.afterUrl) URL.revokeObjectURL(state.afterUrl);
      state.afterUrl = url;
      const rtt = performance.now() - t0;
      els.renderMs.textContent = `${fmt(serverMs, 0)} ms ${tier} · ${fmt(rtt, 0)} ms total`;
      setBadge("cached", `${tier === "draft" ? "draft" : "cached"} · ${fmt(serverMs, 0)} ms`);
    } catch (e) {
      if (e.name === "AbortError") return;
      setBadge("error", "render error");
      toast(`Render failed: ${e.message}`, true);
    } finally {
      if (state.renderCtrl === ctrl) state.renderCtrl = null;
    }
  }

  async function showDepth() {
    if (!state.loaded) return;
    try {
      await setImage(els.after, `/api/photos/${state.photoId}/depth.jpg?t=${Date.now()}`);
      if (state.afterUrl) { URL.revokeObjectURL(state.afterUrl); state.afterUrl = null; }
      setBadge("cached", "depth map");
    } catch (e) { toast(e.message, true); }
  }

  // ---------- curtain ----------
  function setSplit(pct) {
    state.split = Math.max(0, Math.min(100, pct));
    els.stage.style.setProperty("--split", `${state.split}%`);
    els.divider.setAttribute("aria-valuenow", state.split.toFixed(0));
  }

  function splitFromEvent(ev) {
    const r = els.stage.getBoundingClientRect();
    return ((ev.clientX - r.left) / Math.max(r.width, 1)) * 100;
  }

  let dragging = false;
  els.stage.addEventListener("pointerdown", (ev) => {
    if (ev.button !== undefined && ev.button !== 0) return;
    dragging = true;
    els.stage.classList.add("dragging");
    els.stage.setPointerCapture(ev.pointerId);
    setSplit(splitFromEvent(ev));
    els.viewport.focus({ preventScroll: true });
    ev.preventDefault();
  });
  els.stage.addEventListener("pointermove", (ev) => { if (dragging) setSplit(splitFromEvent(ev)); });
  const endDrag = (ev) => {
    if (!dragging) return;
    dragging = false;
    els.stage.classList.remove("dragging");
    try { els.stage.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
  };
  els.stage.addEventListener("pointerup", endDrag);
  els.stage.addEventListener("pointercancel", endDrag);

  els.viewport.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 10 : 2;
    if (ev.key === "ArrowLeft") setSplit(state.split - step);
    else if (ev.key === "ArrowRight") setSplit(state.split + step);
    else if (ev.key === "Home") setSplit(0);
    else if (ev.key === "End") setSplit(100);
    else if (ev.key === " " || ev.key === "Enter") setSplit(state.split > 50 ? 0 : 100);
    else return;
    ev.preventDefault();
  });

  function layout() {
    const { w, h } = state.natural;
    if (!w || !h) return;
    let sw = w, sh = h;
    if (!state.zoom) {
      const aw = els.viewport.clientWidth - 8, ah = els.viewport.clientHeight - 8;
      const s = Math.min(aw / w, ah / h);
      sw = Math.max(1, Math.floor(w * s));
      sh = Math.max(1, Math.floor(h * s));
    }
    els.stage.style.width = `${sw}px`;
    els.stage.style.height = `${sh}px`;
  }
  new ResizeObserver(layout).observe(els.viewport);

  // ---------- toolbar ----------
  els.photo.addEventListener("change", () => loadPhoto(els.photo.value));
  els.refit.addEventListener("click", () => loadPhoto(state.photoId, true));

  els.depth.addEventListener("click", () => {
    state.depthView = !state.depthView;
    els.depth.setAttribute("aria-pressed", String(state.depthView));
    els.afterLabel.textContent = state.depthView ? "Depth" : "Sea-Thru";
    if (state.depthView) showDepth(); else scheduleRender(0);
  });

  els.zoom.addEventListener("click", () => {
    state.zoom = !state.zoom;
    els.zoom.setAttribute("aria-pressed", String(state.zoom));
    els.zoom.textContent = state.zoom ? "100%" : "Fit";
    els.viewport.classList.toggle("zoom", state.zoom);
    els.viewport.classList.toggle("fit", !state.zoom);
    layout();
  });

  els.saveFull.addEventListener("click", async () => {
    if (!state.photoId) return toast("Select a photo first", true);
    setBusy(true, "Rendering full resolution…");
    try {
      const r = await (await api("/api/save_full", { json: { photo_id: state.photoId, params: state.params } })).json();
      toast(`Saved ${r.width}×${r.height} → ${r.path} (${fmt(r.elapsed_ms / 1000, 1)} s)`, false, 7000);
    } catch (e) { toast(`Save failed: ${e.message}`, true); } finally { setBusy(false); }
  });

  els.reset.addEventListener("click", () => applyParams({}));

  // ---------- presets ----------
  async function refreshPresets(select) {
    try {
      const data = await (await api("/api/presets")).json();
      els.presetSel.innerHTML = '<option value="">Presets…</option>';
      for (const n of data.presets) {
        const o = document.createElement("option");
        o.value = n; o.textContent = n;
        els.presetSel.appendChild(o);
      }
      els.presetSel.title = `Presets in ${data.dir}`;
      if (select) els.presetSel.value = select;
    } catch (_) { /* non-fatal */ }
  }

  els.presetSel.addEventListener("change", async () => {
    const n = els.presetSel.value;
    if (!n) return;
    try {
      const p = await (await api(`/api/presets/${encodeURIComponent(n)}`)).json();
      applyParams(p.params);
      toast(`Preset “${p.name}” loaded`);
    } catch (e) { toast(`Preset load failed: ${e.message}`, true); }
  });

  els.presetSave.addEventListener("click", async () => {
    const name = prompt("Preset name:", els.presetSel.value || "my_preset");
    if (!name) return;
    try {
      const r = await (await api("/api/presets", { json: { name, params: state.params } })).json();
      await refreshPresets(r.name);
      toast(`Saved preset → ${r.path}`);
    } catch (e) { toast(`Preset save failed: ${e.message}`, true); }
  });

  els.presetExport.addEventListener("click", () => {
    const name = els.presetSel.value || "aqua_preset";
    const doc = { app: "aqua-preview", version: 1, name, params: state.params };
    const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url; a.download = `${name}.json`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  els.presetImport.addEventListener("change", async () => {
    const f = els.presetImport.files && els.presetImport.files[0];
    els.presetImport.value = "";
    if (!f) return;
    try {
      const doc = JSON.parse(await f.text());
      const raw = doc && typeof doc === "object" && doc.params ? doc.params : doc;
      const r = await (await api("/api/params/sanitize", { json: { params: raw } })).json();
      applyParams(r.params);
      toast(`Imported ${f.name}`);
    } catch (e) { toast(`Import failed: ${e.message}`, true); }
  });

  // ---------- boot ----------
  async function init() {
    try {
      state.caps = await (await api("/api/capabilities")).json();
      buildControls();
      let saved = {};
      try { saved = JSON.parse(store.get("aqua.params") || "{}") || {}; } catch (_) { saved = {}; }
      applyParams(saved, false);
      setSplit(50);
      await refreshPresets();
      const photos = await refreshPhotos();
      const last = store.get("aqua.photo");
      if (last && photos.some((p) => p.id === last)) {
        els.photo.value = last;
        loadPhoto(last);
      }
      if (state.caps.unsupported.length) {
        console.info("[aqua] params awaiting core support:", state.caps.unsupported.join(", "));
      }
    } catch (e) {
      setBadge("error", "offline");
      toast(`Init failed: ${e.message}`, true, 10000);
    }
  }
  init();
})();
