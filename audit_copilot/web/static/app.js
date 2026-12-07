const state = {
  overview: null,
  queue: [],
  selectedUnitId: null,
  unitDetail: null,
  activeMaterialIndex: 0,
  activeEvidenceIndex: 0,
};

const LABEL_TEXT = {
  pass: "通过 pass",
  reject: "驳回 reject",
  ambiguous: "转人工 ambiguous",
};

const ROUTING_TEXT = {
  auto_pass: "自动放行",
  auto_reject: "自动驳回",
  human_review: "需人工复核",
};

function pct(val) {
  return val == null ? "N/A" : `${(val * 100).toFixed(1)}%`;
}

function pillClass(label) {
  return label === "pass" ? "pill-pass" : label === "reject" ? "pill-reject" : "pill-ambiguous";
}

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function loadOverview() {
  const data = await api("/api/overview");
  state.overview = data;
  const stratName = data.active_strategy === "v1_hybrid" ? "V1 增强版" : "V0 朴素基线";
  document.getElementById("active-strategy-badge").textContent = `活动策略: ${stratName}`;
  document.getElementById("reviewed-counter").textContent = `人工复核: ${data.human_reviewed_count}`;

  const v0 = data.v0;
  const v1 = data.v1;
  const accDelta = ((v1.accuracy - v0.accuracy) * 100).toFixed(1);

  document.getElementById("kpi-strip").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">V1 全量联合准确率 (A)</div>
      <div class="kpi-value">${pct(v1.accuracy)}</div>
      <div class="kpi-delta">较 V0 (${pct(v0.accuracy)}) 提升 +${accDelta} pp</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">机审率 (Automation Rate M)</div>
      <div class="kpi-value">${pct(v1.machine_review_rate)}</div>
      <div class="kpi-delta">自动消化 ${v1.roi_per_1k_units.human_workload_reduced_pct}% 人工审核量</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">机审准确率 (Precision)</div>
      <div class="kpi-value">${pct(v1.machine_precision)}</div>
      <div class="kpi-delta">P0 误放/误杀：${v0.auto_error_count} 例 → ${v1.auto_error_count} 例</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">视觉定位达标 (IoU ≥ 0.5)</div>
      <div class="kpi-value">${data.annotations.passed}/${data.annotations.total}</div>
      <div class="kpi-delta">不可读防胡猜 100% 生效</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">千单综合降本 (ROI)</div>
      <div class="kpi-value">¥${v1.roi_per_1k_units.saving_cny}</div>
      <div class="kpi-delta">较纯人工节省 ${v1.roi_per_1k_units.saving_pct}%</div>
    </div>
  `;
}

async function loadQueue() {
  const strategy = document.getElementById("filter-strategy").value;
  const routing = document.getElementById("filter-routing").value;
  const rule_id = document.getElementById("filter-rule").value;
  const only_badcase = document.getElementById("filter-badcase").checked;

  const data = await api(
    `/api/queue?strategy=${strategy}&routing=${routing}&rule_id=${rule_id}&only_badcase=${only_badcase}`
  );
  state.queue = data.items;
  document.getElementById("queue-count").textContent = `当前命中 ${data.total} 条商品记录`;

  const listEl = document.getElementById("queue-list");
  if (!data.items.length) {
    listEl.innerHTML = `<div class="empty-state">当前筛选条件下无记录</div>`;
    return;
  }

  listEl.innerHTML = data.items
    .map(
      (item) => `
    <div class="queue-item ${item.audit_unit_id === state.selectedUnitId ? "selected" : ""}" data-uid="${item.audit_unit_id}">
      <div class="queue-item-head">
        <span class="queue-rule">${item.rule_id} v${item.rule_version} · ${escapeHtml(item.rule_title)}</span>
        <span class="pill ${pillClass(item.label)}">${ROUTING_TEXT[item.routing]}</span>
      </div>
      <div class="queue-reason">${escapeHtml(item.reason)}</div>
      <div class="evidence-meta" style="margin-top:4px;">
        ID: ${item.audit_unit_id.slice(0, 10)} · 证据 ${item.evidence_count} 条
        ${item.is_correct ? "· <span style='color:var(--green)'>符合真值</span>" : "· <span style='color:var(--red);font-weight:600'>Badcase</span>"}
        ${item.human_review ? "· <span style='color:var(--primary);font-weight:600'>已人工复核</span>" : ""}
      </div>
    </div>
  `
    )
    .join("");

  listEl.querySelectorAll(".queue-item").forEach((el) => {
    el.addEventListener("click", () => selectUnit(el.dataset.uid));
  });

  if (!state.selectedUnitId || !data.items.some((x) => x.audit_unit_id === state.selectedUnitId)) {
    selectUnit(data.items[0].audit_unit_id);
  }
}

async function selectUnit(uid) {
  state.selectedUnitId = uid;
  state.activeMaterialIndex = 0;
  state.activeEvidenceIndex = 0;
  document.querySelectorAll(".queue-item").forEach((el) => {
    el.classList.toggle("selected", el.dataset.uid === uid);
  });
  const detail = await api(`/api/units/${uid}`);
  state.unitDetail = detail;
  renderUnitDetail();
}

function renderUnitDetail() {
  const d = state.unitDetail;
  if (!d) return;
  const strategy = document.getElementById("filter-strategy").value;
  const curPred = strategy === "v0_naive" ? d.pred_v0 : d.pred_v1;
  const mats = d.materials;
  const activeMat = mats[state.activeMaterialIndex] || mats[0];
  const matEvidences = (curPred.evidence || []).filter((e) => activeMat && e.material_id === activeMat.material_id);

  const pane = document.getElementById("detail-pane");
  pane.innerHTML = `
    <div class="card-header" style="margin-bottom:12px;">
      <div>
        <h3 style="margin:0;">${d.rule.rule_id} v${d.rule.version} · ${escapeHtml(d.rule.title)}</h3>
        <div class="evidence-meta">审核单元 ${d.task.audit_unit_id} ｜ 审核基准日 ${d.task.review_date}</div>
      </div>
      <span class="pill ${pillClass(curPred.label)}">${LABEL_TEXT[curPred.label]} (${curPred.applicability})</span>
    </div>

    <div class="verdict-compare">
      <div class="verdict-box">
        <div class="evidence-meta">V0 朴素基线结论</div>
        <div style="margin:4px 0;"><span class="pill ${pillClass(d.pred_v0.label)}">${LABEL_TEXT[d.pred_v0.label]}</span></div>
        <div style="font-size:12.5px;color:var(--muted);">${escapeHtml(d.pred_v0.reason)}</div>
      </div>
      <div class="verdict-box highlight">
        <div class="evidence-meta">V1 SOP+工具增强版结论（耗时 ${d.pred_v1.latency_ms} ms）</div>
        <div style="margin:4px 0;"><span class="pill ${pillClass(d.pred_v1.label)}">${LABEL_TEXT[d.pred_v1.label]}</span></div>
        <div style="font-size:12.5px;">${escapeHtml(d.pred_v1.reason)}</div>
      </div>
    </div>

    <div class="detail-grid">
      <div>
        <div class="mat-tabs">
          ${mats
            .map(
              (m, i) =>
                `<button class="mat-tab ${i === state.activeMaterialIndex ? "active" : ""}" data-mi="${i}">${m.role} (页${m.page_index})</button>`
            )
            .join("")}
        </div>
        <div class="canvas-wrapper">
          <canvas id="evidence-canvas"></canvas>
        </div>
        <div style="margin-top:10px;">
          <div style="font-weight:600;font-size:13px;margin-bottom:6px;">视觉证据列表（点击高亮对应红框）</div>
          ${
            matEvidences.length
              ? matEvidences
                  .map(
                    (ev, idx) => `
              <div class="evidence-item ${idx === state.activeEvidenceIndex ? "active" : ""}" data-ei="${idx}">
                <div><strong>E${idx + 1}</strong> ${escapeHtml(ev.fact)}</div>
                <div class="evidence-meta">材料 ${ev.material_id.slice(0, 10)} · bbox: ${ev.bbox ? ev.bbox.map((n) => n.toFixed(2)).join(", ") : "整页"}</div>
              </div>`
                  )
                  .join("")
              : `<div class="muted">本图无特定局部框证据（可能由元数据短路判定）</div>`
          }
        </div>
      </div>

      <div>
        <div style="font-weight:600;font-size:13px;margin-bottom:6px;">Agent 结构化推理链路</div>
        ${
          (curPred.trace_steps || []).length
            ? curPred.trace_steps
                .map(
                  (s) => `
            <div class="trace-step">
              <span class="pill ${pillClass(s.result === "applicable" ? "pass" : s.result)}">${escapeHtml(s.result)}</span>
              <div><strong>${escapeHtml(s.step)}</strong><div class="evidence-meta">${escapeHtml(s.detail)}</div></div>
            </div>`
                )
                .join("")
            : `<div class="muted">V0 基线无结构化推理步骤留痕</div>`
        }

        <div style="font-weight:600;font-size:13px;margin:12px 0 6px;">申报元数据与规则原文片段</div>
        <div class="code-inline" style="display:block;padding:8px;white-space:pre-wrap;margin-bottom:8px;">${escapeHtml(
          JSON.stringify(d.task.metadata, null, 2)
        )}</div>
        <div class="muted" style="font-size:12px;max-height:110px;overflow-y:auto;border:1px solid var(--border);padding:8px;border-radius:6px;">${escapeHtml(
          d.rule.rule_text
        )}</div>

        <form id="human-review-form" class="review-form">
          <div style="font-weight:600;font-size:13px;">人工复核确认 / Badcase 归因回流（写入 SQLite）</div>
          <div class="review-row">
            <select id="hr-label">
              <option value="pass" ${d.human_review?.reviewer_label === "pass" ? "selected" : ""}>人工终判：通过 (pass)</option>
              <option value="reject" ${d.human_review?.reviewer_label === "reject" ? "selected" : ""}>人工终判：驳回 (reject)</option>
              <option value="ambiguous" ${d.human_review?.reviewer_label === "ambiguous" ? "selected" : ""}>人工终判：需补充材料 (ambiguous)</option>
            </select>
            <select id="hr-cat">
              <option value="confirmed_ok" ${d.human_review?.badcase_category === "confirmed_ok" ? "selected" : ""}>AI 判定准确（无 Badcase）</option>
              <option value="visual_perception" ${d.human_review?.badcase_category === "visual_perception" ? "selected" : ""}>归因：视觉/OCR/结构漏识</option>
              <option value="rule_logic" ${d.human_review?.badcase_category === "rule_logic" ? "selected" : ""}>归因：规则版本与逻辑偏差</option>
              <option value="semantic_gap" ${d.human_review?.badcase_category === "semantic_gap" ? "selected" : ""}>归因：语义缺口越权脑补</option>
              <option value="evidence_hallucination" ${d.human_review?.badcase_category === "evidence_hallucination" ? "selected" : ""}>归因：证据幻觉/跨源缺失</option>
            </select>
          </div>
          <input type="text" id="hr-comment" value="${escapeHtml(d.human_review?.comment || "")}" placeholder="填写人工复核说明或优化建议..." />
          <div style="display:flex;align-items:center;gap:10px;">
            <button type="submit" class="btn btn-primary">保存复核结果</button>
            <span id="hr-status" class="evidence-meta"></span>
          </div>
        </form>
      </div>
    </div>
  `;

  if (activeMat) {
    window.BBoxCanvas.render(
      document.getElementById("evidence-canvas"),
      activeMat.image_url,
      matEvidences,
      state.activeEvidenceIndex
    );
  }

  pane.querySelectorAll(".mat-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeMaterialIndex = Number(btn.dataset.mi);
      state.activeEvidenceIndex = 0;
      renderUnitDetail();
    });
  });

  pane.querySelectorAll(".evidence-item").forEach((el) => {
    el.addEventListener("click", () => {
      state.activeEvidenceIndex = Number(el.dataset.ei);
      renderUnitDetail();
    });
  });

  document.getElementById("human-review-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      reviewer_label: document.getElementById("hr-label").value,
      badcase_category: document.getElementById("hr-cat").value,
      comment: document.getElementById("hr-comment").value,
    };
    await api(`/api/units/${d.task.audit_unit_id}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    document.getElementById("hr-status").textContent = "已持久化保存（重启服务不丢失）";
    await loadOverview();
    await loadQueue();
    await loadBadcases();
  });
}

async function loadRules() {
  const data = await api("/api/rules");
  // 填充队列规则筛选器
  const sel = document.getElementById("filter-rule");
  const uniqueIds = [...new Set(data.rules.map((r) => r.rule_id))];
  sel.innerHTML = `<option value="all">全部规则 (${uniqueIds.length} 条)</option>` +
    uniqueIds.map((id) => `<option value="${id}">${id}</option>`).join("");

  const diff = data.b001_version_diff;
  const c90 = data.b001_90mm_contrast;
  document.getElementById("version-diff-card").innerHTML = `
    <h3>B001 规则版本灰度对比（v3.0 → v3.1）</h3>
    <p class="muted">${escapeHtml(diff.impact_summary)}</p>
    ${
      c90
        ? `<div class="verdict-compare">
        <div class="verdict-box">
          <strong>实测对照样本（90mm 附签件）@ B001 v3.0（阈值 &lt;100mm）</strong>
          <div style="margin:6px 0;"><span class="pill ${pillClass(c90.v3_0.label)}">${LABEL_TEXT[c90.v3_0.label]}</span></div>
          <div class="evidence-meta">${escapeHtml(c90.v3_0.reason)}</div>
        </div>
        <div class="verdict-box highlight">
          <strong>实测对照样本（90mm 附签件）@ B001 v3.1（阈值 &lt;80mm）</strong>
          <div style="margin:6px 0;"><span class="pill ${pillClass(c90.v3_1.label)}">${LABEL_TEXT[c90.v3_1.label]}</span></div>
          <div class="evidence-meta">${escapeHtml(c90.v3_1.reason)}</div>
        </div>
      </div>`
        : ""
    }
    <div class="evidence-meta">复用未变更能力：${diff.reused_capabilities.join(" / ")}</div>
  `;

  document.getElementById("rules-grid").innerHTML = data.rules
    .map(
      (r) => `
    <div class="rule-card">
      <div class="queue-item-head">
        <strong>${r.rule_id} v${r.version} · ${escapeHtml(r.title)}</strong>
        <span class="pill pill-muted">${r.family_id} ${escapeHtml(r.family_name)}</span>
      </div>
      <div class="evidence-meta" style="margin:6px 0;">适用边界：${escapeHtml(r.applicability_desc)}</div>
      <div class="code-inline">外置参数: ${escapeHtml(JSON.stringify(r.parameters))}</div>
      <ul>${r.checkpoints.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>
      <div class="evidence-meta">转人工触发：${escapeHtml(r.escalation_triggers.join("；"))}</div>
      ${r.clarification_gap ? `<div class="gap-alert"><strong>语义缺口红线：</strong>${escapeHtml(r.clarification_gap)}</div>` : ""}
    </div>
  `
    )
    .join("");
}

async function loadROI() {
  const humanCost = Number(document.getElementById("slider-human-cost").value);
  const v1Cost = Number(document.getElementById("slider-v1-cost").value);
  document.getElementById("val-human-cost").textContent = `¥${humanCost.toFixed(2)}`;
  document.getElementById("val-v1-cost").textContent = `¥${v1Cost.toFixed(3)}`;

  const data = await api(`/api/roi?human_cost=${humanCost}&v1_ai_cost=${v1Cost}`);
  const r0 = data.v0.roi_per_1k_units;
  const r1 = data.v1.roi_per_1k_units;

  document.getElementById("roi-cards").innerHTML = `
    <div class="roi-box">
      <div class="kpi-label">纯人工审核（1,000 单）</div>
      <div class="kpi-value">¥${r1.pure_human_cny}</div>
      <div class="evidence-meta">100% 人工耗时，人力瓶颈显著</div>
    </div>
    <div class="roi-box">
      <div class="kpi-label">V0 基线方案（1,000 单）</div>
      <div class="kpi-value">¥${r0.ai_hitl_cny}</div>
      <div class="evidence-meta" style="color:var(--red);">但伴随 ${data.v0.auto_error_count} 例 P0 线上误放/误杀</div>
    </div>
    <div class="roi-box accent">
      <div class="kpi-label">V1 人机协同增强版（1,000 单）</div>
      <div class="kpi-value">¥${r1.ai_hitl_cny}</div>
      <div class="evidence-meta">净省 ¥${r1.saving_cny}（降本 ${r1.saving_pct}%）</div>
    </div>
    <div class="roi-box">
      <div class="kpi-label">人工审核负载削减</div>
      <div class="kpi-value">${r1.human_workload_reduced_pct}%</div>
      <div class="evidence-meta">机审准确率 ${pct(data.v1.machine_precision)}</div>
    </div>
  `;

  const v0Map = Object.fromEntries(data.v0.rule_breakdown.map((x) => [x.rule_key, x]));
  document.getElementById("rule-breakdown-table").innerHTML = `
    <table>
      <thead><tr><th>规则版本</th><th class="num">样本数</th><th class="num">V0 准确率</th><th class="num">V1 准确率</th><th class="num">V1 机审率</th></tr></thead>
      <tbody>
        ${data.v1.rule_breakdown
          .map(
            (r) => `
          <tr>
            <td><span class="code-inline">${r.rule_key}</span></td>
            <td class="num">${r.total}</td>
            <td class="num">${pct(v0Map[r.rule_key]?.accuracy)}</td>
            <td class="num" style="font-weight:700;color:var(--green);">${pct(r.accuracy)}</td>
            <td class="num">${pct(r.machine_review_rate)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  const an = state.overview.annotations;
  document.getElementById("annotation-table").innerHTML = `
    <table>
      <thead><tr><th>标注目标</th><th>提取文本</th><th>状态</th><th class="num">IoU</th><th>结果</th></tr></thead>
      <tbody>
        ${an.details
          .map(
            (d) => `
          <tr>
            <td><span class="code-inline">${d.annotation_id}</span></td>
            <td>${escapeHtml(d.pred_value === null ? "null (防胡猜)" : d.pred_value)}</td>
            <td>${d.pred_status}</td>
            <td class="num">${d.iou.toFixed(3)}</td>
            <td><span class="pill ${d.passed ? "pill-pass" : "pill-reject"}">${d.passed ? "PASS" : "FAIL"}</span></td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

async function loadBadcases() {
  const data = await api("/api/badcases");
  const v1Map = Object.fromEntries(data.v1.summary_by_category.map((x) => [x.category, x.count]));

  document.getElementById("badcase-taxonomy-table").innerHTML = `
    <table>
      <thead><tr><th>Badcase 归因类别</th><th class="num">V0 错例</th><th class="num">占比</th><th class="num">V1 剩余</th><th>责任模块</th></tr></thead>
      <tbody>
        ${data.v0.summary_by_category
          .map(
            (r) => `
          <tr>
            <td><strong>${escapeHtml(r.label)}</strong></td>
            <td class="num" style="color:var(--red);font-weight:600;">${r.count}</td>
            <td class="num">${r.pct}%</td>
            <td class="num" style="color:var(--green);font-weight:700;">${v1Map[r.category] ?? 0}</td>
            <td class="evidence-meta">${escapeHtml(r.owner)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  document.getElementById("release-history-list").innerHTML = data.release_history.length
    ? data.release_history
        .map(
          (ev) => `
      <div class="history-item">
        <div class="queue-item-head">
          <strong>#${ev.id} ${escapeHtml(ev.proposal_title)}</strong>
          <span class="pill ${ev.verdict === "PROMOTE" || ev.verdict === "ACTIVATED" ? "pill-pass" : "pill-reject"}">${ev.verdict}</span>
        </div>
        <div class="evidence-meta">${escapeHtml(ev.summary)}</div>
        <div class="evidence-meta">活动策略: ${ev.active_strategy} · ${ev.created_at.slice(0, 19).replace("T", " ")}</div>
      </div>`
        )
        .join("")
    : `<div class="muted">暂无发布记录，点击上方演练按钮触发一次安全回归验证。</div>`;

  document.getElementById("human-review-log").innerHTML = data.human_reviews.length
    ? data.human_reviews
        .map(
          (r) => `
      <div class="history-item">
        <div class="queue-item-head">
          <span class="code-inline">${r.audit_unit_id.slice(0, 14)}</span>
          <span class="pill ${pillClass(r.reviewer_label)}">人工: ${r.reviewer_label}</span>
        </div>
        <div class="evidence-meta">归因标签: ${r.badcase_category} · ${escapeHtml(r.comment || "无备注")}</div>
      </div>`
        )
        .join("")
    : `<div class="muted">暂无人工复核记录，可在「1. 人机审核队列」中提交复核确认。</div>`;
}

async function runGateScenario(scenario, ruleId = "B001", proposalText = "") {
  const box = document.getElementById("gate-result-box");
  box.className = "gate-result-box";
  box.textContent = "正在运行前置红线校验与保护集回归验证...";
  const res = await api("/api/gate/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, rule_id: ruleId, proposal_text: proposalText }),
  });
  const ok = res.event.verdict === "PROMOTE" || res.event.verdict === "POLICY_PASSED";
  box.classList.add(ok ? "promote" : "block");
  box.innerHTML = `
    <div><strong>裁决结果：${res.event.verdict}</strong></div>
    <div style="margin-top:4px;">${escapeHtml(res.event.summary)}</div>
  `;
  await loadOverview();
  await loadBadcases();
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`view-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

async function bootstrap() {
  initTabs();
  await loadOverview();
  await loadRules();
  await loadQueue();
  await loadROI();
  await loadBadcases();

  ["filter-strategy", "filter-routing", "filter-rule", "filter-badcase"].forEach((id) => {
    document.getElementById(id).addEventListener("change", loadQueue);
  });
  ["slider-human-cost", "slider-v1-cost"].forEach((id) => {
    document.getElementById(id).addEventListener("input", loadROI);
  });

  document.querySelectorAll("[data-gate]").forEach((btn) => {
    btn.addEventListener("click", () => runGateScenario(btn.dataset.gate));
  });
  document.getElementById("btn-custom-gate").addEventListener("click", () => {
    const rid = document.getElementById("custom-rule-id").value;
    const text = document.getElementById("custom-proposal-text").value.trim();
    if (!text) return;
    runGateScenario("custom", rid, text);
  });
  document.getElementById("btn-rollback-v0").addEventListener("click", async () => {
    await api("/api/release/rollback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_strategy: "v0_naive", reason: "手动回滚至 V0 基线版本" }),
    });
    await loadOverview();
    await loadBadcases();
  });
  document.getElementById("btn-activate-v1").addEventListener("click", async () => {
    await api("/api/release/rollback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_strategy: "v1_hybrid", reason: "手动激活 V1 增强版策略" }),
    });
    await loadOverview();
    await loadBadcases();
  });
}

bootstrap().catch((err) => {
  console.error(err);
  document.getElementById("kpi-strip").innerHTML = `<div class="card">初始化失败：${escapeHtml(err.message)}</div>`;
});
