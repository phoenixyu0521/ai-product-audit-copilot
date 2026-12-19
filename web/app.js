/* Step 4b 前端交互逻辑：联动 Step 4a FastAPI 接口 + 归一化 bbox Canvas + 折叠人工改判抽屉 + 只读反事实预览 */
(function () {
  "use strict";

  const LABEL_TEXT = {
    pass: "通过 (pass)",
    reject: "驳回 (reject)",
    ambiguous: "待人工复核 (ambiguous)",
  };

  const APP_TEXT = {
    applicable: "适用规则",
    not_applicable: "明确不适用",
    unknown: "适用性未知",
  };

  const FIELD_LABELS = {
    package_image: "包装实拍图",
    certificate_image: "关联证明文件",
    rule_id: "规则 ID",
    rule_version: "规则版本",
    market: "市场",
    category: "品类",
    power_mode: "供电方式",
    declared_model: "申报型号",
    package_longest_edge_mm: "包装最长边 (mm)",
    review_date: "审核基准日",
    override_label: "改判结论",
    operator: "操作人",
    reason: "改判理由",
  };

  function formatApiError(detail, status) {
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      return detail
        .map((item) => {
          if (typeof item === "string") return item;
          const loc = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : "";
          const fieldName = FIELD_LABELS[loc] || loc || "表单字段";
          const msg = item.msg || "格式不正确";
          if (/field required/i.test(msg)) return `${fieldName} 不能为空`;
          if (/valid number/i.test(msg)) return `${fieldName} 必须为有效数字`;
          return `${fieldName}：${msg}`;
        })
        .join("；");
    }
    return `请求失败 (HTTP ${status})`;
  }

  const state = {
    packageFile: null,
    certFile: null,
    packagePreviewUrl: null,
    certPreviewUrl: null,
    currentRun: null,
    activeTab: "package_photos", // "package_photos" | "certificate_pages"
    selectedEvidenceIdx: -1,
    showBoxes: true,
    zoomMode: "fit", // "fit" | "100"
    demoPresets: [],
    cfTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function badgeClass(label) {
    if (label === "pass") return "badge badge-pass";
    if (label === "reject") return "badge badge-reject";
    if (label === "ambiguous") return "badge badge-ambiguous";
    return "badge badge-idle";
  }

  function boxColor(label, isSelected) {
    if (isSelected) return "#00288e";
    if (label === "pass") return "#15803d";
    if (label === "reject") return "#ba1a1a";
    if (label === "ambiguous") return "#b45309";
    return "#316bf3";
  }

  function showError(el, msg) {
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  /* 1. 健康检查与示例加载 */
  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const h = await res.json();
      const shaShort = (h.rules_sha256 || "").slice(0, 8);
      $("health-pill").textContent = `${h.allowed_rule_keys.join(" / ")} · #${shaShort}`;
    } catch (err) {
      $("health-pill").textContent = "后端离线";
    }
  }

  async function loadDemoPresets() {
    try {
      const res = await fetch("/api/demo-samples");
      if (!res.ok) return;
      const data = await res.json();
      state.demoPresets = data.presets || [];
      $("demo-source-badge").textContent =
        data.source === "local_o2_public" ? "本地 O2 真图" : "合成占位图";
    } catch {
      $("demo-source-badge").textContent = "示例不可用";
    }
  }

  function setRuleVersionUI(ver) {
    $("input-version").value = ver;
    document.querySelectorAll(".seg-btn[data-version]").forEach((btn) => {
      const active = btn.dataset.version === String(ver);
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function setFileSlot(kind, file) {
    const isPkg = kind === "package";
    const keyFile = isPkg ? "packageFile" : "certFile";
    const keyUrl = isPkg ? "packagePreviewUrl" : "certPreviewUrl";
    if (state[keyUrl]) URL.revokeObjectURL(state[keyUrl]);

    state[keyFile] = file || null;
    state[keyUrl] = file ? URL.createObjectURL(file) : null;

    const emptyEl = $(isPkg ? "dz-package-empty" : "dz-cert-empty");
    const prevEl = $(isPkg ? "dz-package-preview" : "dz-cert-preview");
    const imgEl = $(isPkg ? "thumb-package" : "thumb-cert");
    const nameEl = $(isPkg ? "name-package" : "name-cert");

    if (file) {
      imgEl.src = state[keyUrl];
      nameEl.textContent = `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
      emptyEl.classList.add("hidden");
      prevEl.classList.remove("hidden");
    } else {
      imgEl.removeAttribute("src");
      nameEl.textContent = "";
      emptyEl.classList.remove("hidden");
      prevEl.classList.add("hidden");
    }
  }

  async function applyDemoPreset(presetId) {
    const tip = $("demo-tip");
    showError($("form-error"), "");
    if (!state.demoPresets.length) await loadDemoPresets();
    const preset = state.demoPresets.find((p) => p.preset_id === presetId);
    if (!preset) {
      showError($("form-error"), "未找到示例配置");
      return;
    }

    tip.textContent = "正在加载示例图片与表单…";
    tip.classList.remove("hidden");

    const f = preset.form;
    setRuleVersionUI(f.rule_version);
    $("input-model").value = f.declared_model;
    $("input-edge").value = String(f.package_longest_edge_mm);
    $("input-date").value = f.review_date;
    $("input-market").value = f.market;
    $("input-category").value = f.category;
    $("input-power").value = f.power_mode;

    try {
      const [pkgRes, certRes] = await Promise.all([
        fetch(preset.package_image_url),
        fetch(preset.certificate_image_url),
      ]);
      if (!pkgRes.ok || !certRes.ok) throw new Error("示例图片加载失败");
      const [pkgBlob, certBlob] = await Promise.all([pkgRes.blob(), certRes.blob()]);
      setFileSlot("package", new File([pkgBlob], `${presetId}_package.png`, { type: "image/png" }));
      setFileSlot("certificate", new File([certBlob], `${presetId}_cert.png`, { type: "image/png" }));
      tip.textContent = `已填入「${preset.title}」，点击下方「开始审核」即可验证。`;
    } catch (err) {
      tip.classList.add("hidden");
      showError($("form-error"), err.message || "加载示例失败");
    }
  }

  /* 2. 拖拽上传绑定 */
  function wireDropzone(dzId, inputId, clearId, kind) {
    const dz = $(dzId);
    const input = $(inputId);
    const clearBtn = $(clearId);

    dz.addEventListener("click", (e) => {
      if (e.target === clearBtn) return;
      input.click();
    });
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) {
        setFileSlot(kind, input.files[0]);
        $("demo-tip").classList.add("hidden");
      }
    });
    ["dragenter", "dragover"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
      })
    );
    dz.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) {
        setFileSlot(kind, f);
        $("demo-tip").classList.add("hidden");
      }
    });
    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      input.value = "";
      setFileSlot(kind, null);
    });
  }

  /* 3. 证据映射与 Canvas 归一化 bbox 绘制 */
  function getRoleForEvidence(ev, run) {
    if (!run || !run.uploaded_files) return "package_photos";
    const match = run.uploaded_files.find((u) => u.material_id === ev.material_id);
    if (!match) return "package_photos";
    return match.role === "certificate_pages" ? "certificate_pages" : "package_photos";
  }

  function getImageMetaForTab(tabRole, run) {
    if (!run || !run.uploaded_files) return null;
    if (tabRole === "certificate_pages") {
      return run.uploaded_files.find((u) => u.role === "certificate_pages") || null;
    }
    return run.uploaded_files.find((u) => u.role !== "certificate_pages") || null;
  }

  function getIndexedEvidenceForTab(tabRole, run) {
    if (!run || !run.evidence) return [];
    return run.evidence
      .map((ev, idx) => ({ ev, idx, role: getRoleForEvidence(ev, run) }))
      .filter((x) => x.role === tabRole);
  }

  function drawBboxOverlay() {
    const img = $("canvas-img");
    const canvas = $("bbox-canvas");
    const run = state.currentRun;
    if (!run || !img.complete || !img.naturalWidth) return;

    const dispW = img.clientWidth;
    const dispH = img.clientHeight;
    if (!dispW || !dispH) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(dispW * dpr);
    canvas.height = Math.round(dispH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, dispW, dispH);

    if (!state.showBoxes) return;

    const items = getIndexedEvidenceForTab(state.activeTab, run);
    for (const { ev, idx } of items) {
      if (!Array.isArray(ev.bbox) || ev.bbox.length !== 4) continue;
      const [x1, y1, x2, y2] = ev.bbox;
      const px = x1 * dispW;
      const py = y1 * dispH;
      const pw = (x2 - x1) * dispW;
      const ph = (y2 - y1) * dispH;
      const isSelected = idx === state.selectedEvidenceIdx;
      const color = boxColor(run.label, isSelected);

      ctx.fillStyle = isSelected ? "rgba(0, 40, 142, 0.16)" : "rgba(49, 107, 243, 0.08)";
      ctx.fillRect(px, py, pw, ph);

      ctx.lineWidth = isSelected ? 2.5 : 1.75;
      ctx.strokeStyle = color;
      ctx.strokeRect(px, py, pw, ph);

      const tag = `#${idx + 1}`;
      ctx.font = "600 11px ui-monospace, Consolas, monospace";
      const tw = ctx.measureText(tag).width + 8;
      const ty = Math.max(0, py - 18);
      ctx.fillStyle = color;
      ctx.fillRect(px, ty, tw, 17);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, px + 4, ty + 12);
    }
  }

  function renderCanvasForActiveTab() {
    const run = state.currentRun;
    const emptyEl = $("canvas-empty");
    const wrapEl = $("canvas-wrap");
    const imgEl = $("canvas-img");

    const pkgCount = getIndexedEvidenceForTab("package_photos", run).length;
    const certCount = getIndexedEvidenceForTab("certificate_pages", run).length;
    $("count-package").textContent = String(pkgCount);
    $("count-cert").textContent = String(certCount);

    document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
      const active = btn.dataset.tab === state.activeTab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    wrapEl.classList.toggle("zoom-fit", state.zoomMode === "fit");
    wrapEl.classList.toggle("zoom-100", state.zoomMode === "100");
    $("btn-zoom").textContent = state.zoomMode === "fit" ? "缩放：适配" : "缩放：100%";

    const meta = getImageMetaForTab(state.activeTab, run);
    const subEl = emptyEl.querySelector(".canvas-empty-sub");
    if (!run || !meta) {
      wrapEl.classList.add("hidden");
      emptyEl.classList.remove("hidden");
      if (run && state.activeTab === "certificate_pages") {
        emptyEl.querySelector(".canvas-empty-title").textContent = "本单未上传关联证明页";
        if (subEl) subEl.textContent = "本单未上传关联证明页";
      } else {
        emptyEl.querySelector(".canvas-empty-title").textContent = "暂无审核图像";
        if (subEl) subEl.textContent = "提交审单或点击历史记录后，此处将按归一化 xyxy 坐标绘制 OCR 证据框。";
      }
      return;
    }

    emptyEl.classList.add("hidden");
    wrapEl.classList.remove("hidden");
    if (imgEl.getAttribute("src") !== meta.url) {
      imgEl.onload = () => {
        emptyEl.classList.add("hidden");
        wrapEl.classList.remove("hidden");
        drawBboxOverlay();
      };
      imgEl.onerror = () => {
        wrapEl.classList.add("hidden");
        emptyEl.classList.remove("hidden");
        emptyEl.querySelector(".canvas-empty-title").textContent = "图像加载失败（可能已过期清理）";
        if (subEl) subEl.textContent = "上传图片默认保留 7 天并在服务启动时自动清理，请重新上传审单。";
      };
      imgEl.src = meta.url;
    } else if (imgEl.complete && !imgEl.naturalWidth) {
      wrapEl.classList.add("hidden");
      emptyEl.classList.remove("hidden");
      emptyEl.querySelector(".canvas-empty-title").textContent = "图像加载失败（可能已过期清理）";
      if (subEl) subEl.textContent = "上传图片默认保留 7 天并在服务启动时自动清理，请重新上传审单。";
    } else {
      drawBboxOverlay();
    }
  }

  function renderEvidenceList(run) {
    const listEl = $("evidence-list");
    const evs = (run && run.evidence) || [];
    $("evidence-total").textContent = `${evs.length} 项`;
    if (!evs.length) {
      listEl.innerHTML = `<div class="list-empty">当前审单未提取到视觉证据框。</div>`;
      return;
    }

    listEl.innerHTML = evs
      .map((ev, idx) => {
        const role = getRoleForEvidence(ev, run);
        const roleBadge = role === "certificate_pages" ? "证明页" : "包装图";
        const activeClass = idx === state.selectedEvidenceIdx ? " active" : "";
        const bboxText = Array.isArray(ev.bbox)
          ? `[${ev.bbox.map((v) => Number(v).toFixed(3)).join(", ")}]`
          : "无坐标";
        return `
          <button type="button" class="ev-item${activeClass}" data-ev-idx="${idx}">
            <div class="ev-top">
              <span class="ev-idx">#${idx + 1}</span>
              <span class="pill pill-muted">${roleBadge}</span>
            </div>
            <div class="ev-fact">${escapeHtml(ev.fact)}</div>
            <div class="ev-bbox">norm_xyxy: ${bboxText}</div>
          </button>
        `;
      })
      .join("");

    listEl.querySelectorAll(".ev-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.evIdx);
        state.selectedEvidenceIdx = idx;
        const targetRole = getRoleForEvidence(run.evidence[idx], run);
        if (state.activeTab !== targetRole) {
          state.activeTab = targetRole;
        }
        renderEvidenceList(run);
        renderCanvasForActiveTab();
      });
    });
  }

  function renderTraceSteps(run) {
    const el = $("trace-list");
    const steps = (run && run.trace_steps) || [];
    if (!steps.length) {
      el.innerHTML = `<div class="list-empty">暂无判定轨迹</div>`;
      return;
    }
    el.innerHTML = steps
      .map(
        (s) =>
          `<div class="trace-row"><strong>${escapeHtml(s.step)}</strong><span class="mono">[${escapeHtml(
            s.result
          )}]</span> ${escapeHtml(s.detail)}</div>`
      )
      .join("");
  }

  function renderOverrides(run) {
    const list = (run && run.overrides) || [];
    $("override-count-pill").textContent = `已记录 ${list.length} 条`;
    $("btn-override-submit").disabled = !run;

    const effEl = $("effective-badge");
    if (run && list.length > 0) {
      effEl.textContent = `人工生效结论：${LABEL_TEXT[run.effective_label] || run.effective_label}`;
      effEl.classList.remove("hidden");
    } else {
      effEl.classList.add("hidden");
    }

    const timeline = $("override-history");
    if (!list.length) {
      timeline.innerHTML = `<div class="list-empty">当前审单暂无人工改判记录。</div>`;
      return;
    }
    timeline.innerHTML = list
      .map(
        (ov) => `
          <div class="timeline-item">
            <div>
              <span class="mono">${escapeHtml(ov.original_label)}</span>
              → <strong>${escapeHtml(ov.override_label)}</strong>
              · ${escapeHtml(ov.operator)}
            </div>
            <div>${escapeHtml(ov.reason)}</div>
            <div class="timeline-meta">
              <span>${escapeHtml(ov.created_at)}</span>
              <span>v${escapeHtml(ov.rule_version)} · #${escapeHtml((ov.rules_sha256 || "").slice(0, 8))}</span>
            </div>
          </div>
        `
      )
      .join("");
  }

  function renderRun(run) {
    state.currentRun = run;
    state.selectedEvidenceIdx = run && run.evidence && run.evidence.length ? 0 : -1;

    const badge = $("verdict-badge");
    badge.className = badgeClass(run.label);
    badge.textContent = LABEL_TEXT[run.label] || run.label;

    const appBadge = $("app-badge");
    appBadge.textContent = APP_TEXT[run.applicability] || run.applicability;
    appBadge.classList.remove("hidden");

    $("verdict-reason").textContent = run.reason || "";
    $("meta-code").textContent = run.reason_code || "—";
    $("meta-version").textContent = `${run.rule_id}@${run.rule_version}`;
    $("meta-latency").textContent = `${Number(run.latency_ms || 0).toFixed(1)} ms`;
    $("meta-sha").textContent = (run.rules_sha256 || "").slice(0, 12);

    // 默认停留在包装实拍图标签；若只有证明页有图则切过去
    const hasPkg = Boolean(getImageMetaForTab("package_photos", run));
    state.activeTab = hasPkg ? "package_photos" : "certificate_pages";

    renderCanvasForActiveTab();
    renderEvidenceList(run);
    renderTraceSteps(run);
    renderOverrides(run);
    $("ov-reason").value = "";
    showError($("override-error"), "");
    $("override-ok").classList.add("hidden");
  }

  /* 4. 历史记录与只读反事实预览 */
  async function loadHistory() {
    const tbody = $("history-tbody");
    try {
      const res = await fetch("/api/audits?limit=30");
      if (!res.ok) return;
      const data = await res.json();
      const items = data.items || [];
      if (!items.length) {
        tbody.innerHTML = `<tr><td colspan="7" class="td-empty">暂无审核记录</td></tr>`;
        return;
      }
      if (!state.currentRun && items.length > 0) {
        const latestRes = await fetch(`/api/audits/${encodeURIComponent(items[0].run_id)}`);
        if (latestRes.ok) {
          renderRun(await latestRes.json());
        }
      }

      tbody.innerHTML = items
        .map((it) => {
          const isActive = state.currentRun && state.currentRun.run_id === it.run_id;
          const ovLabelText = LABEL_TEXT[it.latest_override_label] || it.latest_override_label;
          const ovText =
            it.override_count > 0
              ? `${it.override_count} 条 (最新: ${escapeHtml(ovLabelText)})`
              : "无";
          return `
            <tr class="clickable${isActive ? " row-active" : ""}" data-run-id="${escapeHtml(it.run_id)}">
              <td class="mono tabular">${escapeHtml((it.created_at || "").replace("T", " ").replace("Z", ""))}</td>
              <td class="mono">${escapeHtml(it.run_id)}</td>
              <td class="mono">${escapeHtml(it.form_meta?.declared_model || "—")} · ${escapeHtml(it.form_meta?.package_longest_edge_mm ?? "—")}mm</td>
              <td class="mono">${escapeHtml(it.rule_id)}@${escapeHtml(it.rule_version)}</td>
              <td><span class="${badgeClass(it.label)}">${escapeHtml(LABEL_TEXT[it.label] || it.label)}</span></td>
              <td>${ovText}</td>
              <td class="mono tabular">${Number(it.latency_ms || 0).toFixed(1)} ms</td>
            </tr>
          `;
        })
        .join("");

      tbody.querySelectorAll("tr.clickable").forEach((tr) => {
        tr.addEventListener("click", async () => {
          const r = await fetch(`/api/audits/${encodeURIComponent(tr.dataset.runId)}`);
          if (r.ok) {
            const detail = await r.json();
            renderRun(detail);
            tbody.querySelectorAll("tr.clickable").forEach((row) => {
              row.classList.toggle("row-active", row === tr);
            });
          }
        });
      });
    } catch {
      tbody.innerHTML = `<tr><td colspan="7" class="td-empty">历史记录加载失败</td></tr>`;
    }
  }

  async function refreshCounterfactual(thresholdMm) {
    try {
      const res = await fetch(
        `/api/preview/threshold?threshold_mm=${encodeURIComponent(thresholdMm)}&baseline_threshold_mm=100`
      );
      if (!res.ok) return;
      const pv = await res.json();
      $("cf-stats").innerHTML =
        `当前阈值：<strong>${pv.threshold_mm} mm</strong>（对比基线 ${pv.baseline_threshold_mm} mm） · ` +
        `影响区间 <strong>[${pv.delta_band_mm[0]}, ${pv.delta_band_mm[1]}) mm</strong> · ` +
        `受影响记录 <strong>${pv.affected_count}</strong> / ${pv.total_b001_runs} 条`;

      const tbody = $("cf-tbody");
      const items = pv.items || [];
      if (!items.length) {
        tbody.innerHTML = `<tr><td colspan="6" class="td-empty">暂无 B001 历史审单可供反事实预览</td></tr>`;
        return;
      }
      tbody.innerHTML = items
        .map((it) => {
          const flip = it.impact_direction !== "unchanged";
          const dirText =
            it.impact_direction === "pass_to_reject"
              ? `基线 ${pv.baseline_threshold_mm}mm(pass) → ${pv.threshold_mm}mm(reject)`
              : it.impact_direction === "reject_to_pass"
              ? `基线 ${pv.baseline_threshold_mm}mm(reject) → ${pv.threshold_mm}mm(pass)`
              : "不变";
          return `
            <tr class="${flip ? "row-flip" : ""}">
              <td class="mono">${escapeHtml(it.run_id)}</td>
              <td class="mono">${escapeHtml(it.declared_model || "—")}</td>
              <td class="mono tabular">${it.package_longest_edge_mm}</td>
              <td>${it.is_hang_tag ? "附签" : "外包装"}</td>
              <td class="mono">v${escapeHtml(it.saved_rule_version)} / ${escapeHtml(it.saved_label)}</td>
              <td><span class="${flip ? "pill pill-cf" : "pill pill-muted"}">${dirText}</span></td>
            </tr>
          `;
        })
        .join("");
    } catch {
      /* keep previous preview silently */
    }
  }

  /* 5. 事件绑定 */
  function init() {
    document.querySelectorAll(".seg-btn[data-version]").forEach((btn) => {
      btn.addEventListener("click", () => setRuleVersionUI(btn.dataset.version));
    });

    document.querySelectorAll(".seg-btn[data-ov]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("ov-label").value = btn.dataset.ov;
        document.querySelectorAll(".seg-btn[data-ov]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
      });
    });

    wireDropzone("dz-package", "file-package", "clear-package", "package");
    wireDropzone("dz-cert", "file-cert", "clear-cert", "certificate");

    $("btn-demo-pass").addEventListener("click", () => applyDemoPreset("pass_standard"));
    $("btn-demo-90").addEventListener("click", () => applyDemoPreset("hangtag_90mm_v30_pass"));

    // 画布切图标签与工具栏
    document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        renderCanvasForActiveTab();
      });
    });

    $("toggle-boxes").addEventListener("change", (e) => {
      state.showBoxes = Boolean(e.target.checked);
      drawBboxOverlay();
    });

    $("btn-zoom").addEventListener("click", () => {
      state.zoomMode = state.zoomMode === "fit" ? "100" : "fit";
      renderCanvasForActiveTab();
    });

    // 点击 Canvas 上的证据框反向选中清单项
    $("bbox-canvas").addEventListener("click", (e) => {
      const run = state.currentRun;
      if (!run || !state.showBoxes) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width;
      const ny = (e.clientY - rect.top) / rect.height;
      const items = getIndexedEvidenceForTab(state.activeTab, run);
      const hit = items.find(({ ev }) => {
        if (!Array.isArray(ev.bbox) || ev.bbox.length !== 4) return false;
        const [x1, y1, x2, y2] = ev.bbox;
        return nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2;
      });
      if (hit) {
        state.selectedEvidenceIdx = hit.idx;
        renderEvidenceList(run);
        drawBboxOverlay();
        const activeItem = $("evidence-list").querySelector(`.ev-item[data-ev-idx="${hit.idx}"]`);
        if (activeItem) activeItem.scrollIntoView({ block: "nearest" });
      }
    });

    // 响应式重绘 bbox
    if (window.ResizeObserver) {
      new ResizeObserver(() => drawBboxOverlay()).observe($("canvas-img"));
    }
    window.addEventListener("resize", drawBboxOverlay);

    // 折叠式人工改判抽屉开关（默认收起）
    $("override-toggle").addEventListener("click", () => {
      const body = $("override-body");
      const expanded = !body.classList.contains("hidden");
      body.classList.toggle("hidden", expanded);
      $("override-toggle").setAttribute("aria-expanded", String(!expanded));
      $("override-toggle-label").textContent = expanded ? "展开改判抽屉 ▾" : "收起改判抽屉 ▴";
    });

    // 提交审核
    $("audit-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showError($("form-error"), "");
      if (!state.packageFile) {
        showError($("form-error"), "请先上传包装实拍图，或点击上方快捷示例按钮。");
        return;
      }

      const fd = new FormData();
      fd.append("package_image", state.packageFile);
      if (state.certFile) fd.append("certificate_image", state.certFile);
      fd.append("rule_id", "B001");
      fd.append("rule_version", $("input-version").value);
      fd.append("market", $("input-market").value.trim());
      fd.append("category", $("input-category").value.trim());
      fd.append("power_mode", $("input-power").value.trim());
      fd.append("declared_model", $("input-model").value.trim());
      fd.append("package_longest_edge_mm", $("input-edge").value);
      fd.append("review_date", $("input-date").value);

      const submitBtn = $("btn-submit");
      submitBtn.disabled = true;
      submitBtn.textContent = "正在预审…";
      try {
        const res = await fetch("/api/audit", { method: "POST", body: fd });
        const payload = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(formatApiError(payload.detail, res.status));
        renderRun(payload);
        await Promise.all([loadHistory(), refreshCounterfactual($("cf-slider").value)]);
      } catch (err) {
        showError($("form-error"), err.message || "网络错误");
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "开始审核";
      }
    });

    // 提交只追加人工改判
    $("override-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showError($("override-error"), "");
      $("override-ok").classList.add("hidden");
      if (!state.currentRun) return;

      const body = {
        override_label: $("ov-label").value,
        operator: $("ov-operator").value.trim(),
        reason: $("ov-reason").value.trim(),
      };
      if (!body.operator || !body.reason) {
        showError($("override-error"), "操作人与改判理由均不能为空。");
        return;
      }

      const btn = $("btn-override-submit");
      btn.disabled = true;
      try {
        const res = await fetch(
          `/api/audits/${encodeURIComponent(state.currentRun.run_id)}/override`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }
        );
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(formatApiError(data.detail, res.status));
        $("ov-reason").value = "";
        $("override-ok").textContent = `已追加改判记录 ${data.override_id}（原始机审结论保持 ${data.original_label} 不变）`;
        $("override-ok").classList.remove("hidden");

        const detailRes = await fetch(`/api/audits/${encodeURIComponent(state.currentRun.run_id)}`);
        if (detailRes.ok) {
          state.currentRun = await detailRes.json();
          renderOverrides(state.currentRun);
        }
        await loadHistory();
      } catch (err) {
        showError($("override-error"), err.message || "提交改判失败");
      } finally {
        btn.disabled = !state.currentRun;
      }
    });

    $("btn-refresh-history").addEventListener("click", loadHistory);

    // 反事实灰度阈值滑块（立即更新显示值，防抖 120ms 拉接口）
    $("cf-slider").addEventListener("input", (e) => {
      const val = e.target.value;
      const strongEl = $("cf-stats").querySelector("strong");
      if (strongEl) strongEl.textContent = `${val} mm`;
      clearTimeout(state.cfTimer);
      state.cfTimer = setTimeout(() => refreshCounterfactual(val), 120);
    });

    loadHealth();
    loadDemoPresets();
    loadHistory();
    refreshCounterfactual($("cf-slider").value);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
