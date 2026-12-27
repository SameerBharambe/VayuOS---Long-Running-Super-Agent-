(() => {
  "use strict";

  const stateUrl = "/agent-console/state";
  const timelineEl = document.getElementById("trace-timeline");
  const approvalEl = document.getElementById("approval-queue");
  const pluginGridEl = document.getElementById("plugin-registry-grid");
  const policyFilterEl = document.getElementById("trace-policy-filter");
  const pluginFilterEl = document.getElementById("trace-plugin-filter");
  const approvalCountEl = document.getElementById("approval-count");
  const pluginCountEl = document.getElementById("plugin-registry-count");

  let consoleState = null;
  const expandedSteps = new Set();

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function policyClass(decision) {
    if (decision === "ALLOW") return "is-allow";
    if (decision === "DENY") return "is-deny";
    return "is-await";
  }

  function breakerClass(state) {
    if (state === "CLOSED") return "is-allow";
    if (state === "OPEN") return "is-deny";
    return "is-await";
  }

  function meterWidth(used, max) {
    if (!max || max <= 0) return "0%";
    return `${Math.min(100, Math.round((used / max) * 100))}%`;
  }

  function citationHref(ref) {
    const sourceId = String((ref && ref.source_id) || "");
    return /^https?:\/\//i.test(sourceId) ? sourceId : "";
  }

  function renderCitation(ref) {
    const sourceId = escapeHtml((ref && ref.source_id) || "");
    const href = citationHref(ref);
    const link = href
      ? `<a class="citation-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer" title="Open citation source">${sourceId}</a>`
      : `<button type="button" class="citation-link citation-copy" data-citation="${sourceId}" title="Copy citation reference">${sourceId}</button>`;
    const meta = `${escapeHtml((ref && ref.source_type) || "entry")}${ref && ref.page ? ` · page ${escapeHtml(ref.page)}` : ""}${ref && ref.bbox ? ` · bbox [${ref.bbox.map((n) => Number(n).toFixed(2)).join(", ")}]` : ""}`;
    return `<li class="citation-item">${link}<span class="mono-mini">${meta}</span></li>`;
  }

  function renderRouter(router, identity) {
    if (!router) return;
    const provider = router.active_provider;
    const providerLabel = provider
      ? `${provider.name} / ${provider.model} (local)`
      : "no local provider";
    const providerEl = document.getElementById("agent-router-provider");
    const activeEl = document.getElementById("agent-active-provider");
    const localBadge = document.getElementById("agent-local-only-badge");
    const localIndicator = document.getElementById("agent-local-only-indicator");
    const cloudEl = document.getElementById("agent-cloud-fallback");
    const identityEl = document.getElementById("agent-identity-badge");
    const toggleBtn = document.getElementById("agent-toggle-local-only");

    if (providerEl) providerEl.textContent = `provider: ${provider ? provider.name : "local"}`;
    if (activeEl) activeEl.textContent = `active: ${providerLabel}`;
    const localText = router.local_only ? "local_only: ON" : "local_only: OFF";
    if (localBadge) localBadge.textContent = localText;
    if (localIndicator) localIndicator.textContent = localText;
    if (toggleBtn) toggleBtn.setAttribute("aria-pressed", String(Boolean(router.local_only)));
    if (cloudEl) {
      cloudEl.textContent = router.cloud_fallback_configured && router.cloud_fallback
        ? `cloud fallback: ${router.cloud_fallback.name} / ${router.cloud_fallback.model}`
        : "cloud fallback: disabled";
    }
    if (identityEl && identity) {
      identityEl.textContent = `agent: ${identity.agent_id} @ ${identity.tenant_id}`;
    }

    const budget = router.budget || {};
    const tokenLabel = document.getElementById("agent-token-meter-label");
    const tokenMeter = document.getElementById("agent-token-meter");
    const costLabel = document.getElementById("agent-cost-meter-label");
    const costMeter = document.getElementById("agent-cost-meter");
    if (tokenLabel) tokenLabel.textContent = `${budget.used_tokens || 0} / ${budget.max_tokens || 0} tokens`;
    if (tokenMeter) tokenMeter.style.width = meterWidth(budget.used_tokens || 0, budget.max_tokens || 0);
    if (costLabel) {
      costLabel.textContent = `$${Number(budget.used_cost_usd || 0).toFixed(4)} / $${Number(budget.max_cost_usd || 0).toFixed(4)}`;
    }
    if (costMeter) {
      costMeter.style.width = meterWidth(budget.used_cost_usd || 0, budget.max_cost_usd || 0);
    }
  }

  function renderTraces() {
    if (!timelineEl || !consoleState) return;
    const policy = policyFilterEl ? policyFilterEl.value : "ALL";
    const pluginQuery = (pluginFilterEl ? pluginFilterEl.value : "").trim().toLowerCase();
    const traces = consoleState.traces || [];
    const rows = [];

    for (const trace of traces) {
      const matchingSteps = (trace.steps || []).filter((step) => {
        const policyOk = policy === "ALL" || step.policy_decision === policy;
        const pluginOk = !pluginQuery || step.plugin_name.toLowerCase().includes(pluginQuery);
        return policyOk && pluginOk;
      });
      if (matchingSteps.length === 0) continue;
      rows.push(`
        <article class="trace-card">
          <header class="trace-card-head">
            <div>
              <strong class="trace-id">${escapeHtml(trace.trace_id)}</strong>
              <span class="mono-mini">${trace.step_count} steps · ${trace.total_tokens} tokens · $${Number(trace.total_cost_usd || 0).toFixed(4)}</span>
            </div>
            <div class="trace-policy-pills">
              ${(trace.policies || []).map((p) => `<span class="policy-badge ${policyClass(p)}">${escapeHtml(p)}</span>`).join("")}
            </div>
          </header>
          <div class="trace-steps">
            ${matchingSteps.map((step) => renderStep(trace.trace_id, step)).join("")}
          </div>
        </article>
      `);
    }

    timelineEl.innerHTML = rows.length
      ? rows.join("")
      : '<p class="console-empty">No execution traces match the current filter.</p>';

    timelineEl.querySelectorAll(".trace-step-toggle").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-step-key") || "";
        if (expandedSteps.has(key)) expandedSteps.delete(key);
        else expandedSteps.add(key);
        renderTraces();
      });
    });

    timelineEl.querySelectorAll(".citation-copy").forEach((btn) => {
      btn.addEventListener("click", () => {
        const value = btn.getAttribute("data-citation") || "";
        if (!value || !navigator.clipboard) return;
        navigator.clipboard
          .writeText(value)
          .then(() => {
            btn.textContent = "Copied";
          })
          .catch(() => {});
      });
    });
  }

  function renderStep(traceId, step) {
    const key = `${traceId}:${step.step}`;
    const expanded = expandedSteps.has(key);
    const citations = (step.citation_refs || []).length;
    const mcpLabel = step.mcp
      ? `<span class="mono-mini">mcp: ${escapeHtml(step.mcp.method_name || "tools/call")} · session ${escapeHtml(step.mcp.session_id || "n/a")} · ${escapeHtml(step.mcp.protocol_version || "n/a")}</span>`
      : "";
    const details = expanded
      ? `
        <div class="trace-step-details">
          <div class="trace-detail-col">
            <p class="trace-detail-label">INPUT (REDACTED)</p>
            <pre class="trace-json">${escapeHtml(JSON.stringify(step.input || {}, null, 2))}</pre>
          </div>
          <div class="trace-detail-col">
            <p class="trace-detail-label">OUTPUT (REDACTED)</p>
            <pre class="trace-json">${escapeHtml(JSON.stringify(step.output || {}, null, 2))}</pre>
          </div>
          ${citations ? `
            <div class="trace-detail-col trace-citations">
              <p class="trace-detail-label">CITATION REFS</p>
              <ul class="citation-list">
                ${(step.citation_refs || []).map((ref) => renderCitation(ref)).join("")}
              </ul>
            </div>` : ""}
          ${step.error ? `<div class="trace-detail-col"><p class="trace-detail-label">ERROR</p><pre class="trace-json">${escapeHtml(step.error)}</pre></div>` : ""}
        </div>`
      : "";
    return `
      <div class="trace-step-row ${policyClass(step.policy_decision)}">
        <button type="button" class="trace-step-toggle" data-step-key="${escapeHtml(key)}" aria-expanded="${expanded}">
          <span class="trace-step-index">#${escapeHtml(step.step)}</span>
          <span class="trace-step-plugin">${escapeHtml(step.plugin_name)}</span>
          <span class="policy-badge ${policyClass(step.policy_decision)}">${escapeHtml(step.policy_decision)}</span>
          <span class="mono-mini">${Number(step.duration_ms || 0).toFixed(2)} ms</span>
          <span class="mono-mini">${escapeHtml(step.read_only ? "read-only" : "write")}</span>
          <span class="mono-mini">tokens ${escapeHtml((step.token_usage || {}).total_tokens || 0)}</span>
          ${citations ? `<span class="mono-mini">citations ${citations}</span>` : ""}
          ${mcpLabel}
        </button>
        ${details}
      </div>
    `;
  }

  function renderApprovals() {
    if (!approvalEl || !consoleState) return;
    const entries = consoleState.approvals || [];
    const pendingCount = entries.filter((entry) => entry.status === "PENDING").length;
    if (approvalCountEl) approvalCountEl.textContent = `${pendingCount} pending`;
    if (entries.length === 0) {
      approvalEl.innerHTML = '<p class="console-empty">No paused write actions.</p>';
      return;
    }
    approvalEl.innerHTML = entries
      .slice()
      .reverse()
      .map((entry) => {
        const statusClass = entry.status === "APPROVED" ? "is-allow" : entry.status === "DENIED" ? "is-deny" : "is-await";
        const controls = entry.status === "PENDING"
          ? `
            <div class="approval-controls">
              <button type="button" class="swipe-btn swipe-right approval-approve" data-trace="${escapeHtml(entry.trace_id)}" data-step="${escapeHtml(entry.step)}">Approve Once</button>
              <button type="button" class="swipe-btn swipe-left approval-deny" data-trace="${escapeHtml(entry.trace_id)}" data-step="${escapeHtml(entry.step)}">Deny</button>
            </div>`
          : `<p class="mono-mini">decided by ${escapeHtml(entry.decided_by || "operator")} (${entry.consumed ? "consumed" : "single-use"})</p>`;
        return `
          <article class="approval-card">
            <header class="approval-card-head">
              <strong>${escapeHtml(entry.plugin_name)}</strong>
              <span class="policy-badge ${statusClass}">${escapeHtml(entry.status)}</span>
            </header>
            <p class="mono-mini">action: ${escapeHtml(entry.action)} · trace ${escapeHtml(entry.trace_id)} · step ${escapeHtml(entry.step)}</p>
            <p class="approval-reason">${escapeHtml(entry.reason)}</p>
            <pre class="trace-json approval-payload">${escapeHtml(JSON.stringify(entry.payload_preview || {}, null, 2))}</pre>
            ${controls}
          </article>
        `;
      })
      .join("");

    approvalEl.querySelectorAll(".approval-approve, .approval-deny").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const approved = btn.classList.contains("approval-approve");
        await fetch("/agent-console/approvals/decide", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            trace_id: btn.getAttribute("data-trace"),
            step: Number(btn.getAttribute("data-step")),
            approved,
            decided_by: "console-operator",
          }),
        });
        await refreshState();
      });
    });
  }

  function renderPlugins() {
    if (!pluginGridEl || !consoleState) return;
    const plugins = consoleState.plugins || [];
    if (pluginCountEl) pluginCountEl.textContent = `${plugins.length} plugins`;
    pluginGridEl.innerHTML = plugins
      .map((plugin) => `
        <article class="plugin-card ${plugin.enabled ? "" : "is-disabled"}">
          <div class="plugin-card-head">
            <strong class="plugin-name">${escapeHtml(plugin.name)}</strong>
            <span class="mono-mini">v${escapeHtml(plugin.version)}</span>
          </div>
          <div class="plugin-badges">
            <span class="policy-badge ${plugin.read_only ? "is-allow" : "is-await"}">${escapeHtml(plugin.capability_badge)}</span>
            <span class="policy-badge breaker-badge ${breakerClass(plugin.breaker_state)}" aria-label="Circuit breaker state ${escapeHtml(plugin.breaker_state)}">BREAKER ${escapeHtml(plugin.breaker_state)}</span>
            ${plugin.is_mcp ? '<span class="policy-badge is-mcp">MCP</span>' : ""}
            <span class="mono-mini">${escapeHtml((plugin.capabilities || []).join(", "))}</span>
          </div>
          <p class="mono-mini">failures ${escapeHtml(plugin.consecutive_failures)} / ${escapeHtml(plugin.failure_threshold)} · action ${escapeHtml(plugin.action)}</p>
          <details class="plugin-schema">
            <summary>Schema preview</summary>
            <pre class="trace-json">${escapeHtml(JSON.stringify(plugin.input_schema || {}, null, 2))}</pre>
          </details>
          <button type="button" class="cmd-btn plugin-toggle-btn" data-plugin="${escapeHtml(plugin.name)}" data-enabled="${plugin.enabled ? "false" : "true"}">
            ${plugin.enabled ? "Disable" : "Enable"}
          </button>
        </article>
      `)
      .join("");

    pluginGridEl.querySelectorAll(".plugin-toggle-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const name = encodeURIComponent(btn.getAttribute("data-plugin") || "");
        await fetch(`/agent-console/plugins/${name}/toggle`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: btn.getAttribute("data-enabled") === "true" }),
        });
        await refreshState();
      });
    });
  }

  function renderAll() {
    if (!consoleState) return;
    renderRouter(consoleState.router, consoleState.identity);
    renderTraces();
    renderApprovals();
    renderPlugins();
  }

  async function refreshState() {
    try {
      const res = await fetch(stateUrl);
      if (!res.ok) return;
      consoleState = await res.json();
      renderAll();
    } catch (_err) {
      // Offline preview keeps existing DOM intact.
    }
  }

  async function postAction(url, body) {
    try {
      const options = { method: "POST", headers: { "Content-Type": "application/json" } };
      if (body !== undefined) options.body = JSON.stringify(body);
      const res = await fetch(url, options);
      if (res.ok) {
        const data = await res.json();
        if (data && data.traces) {
          consoleState = data;
          renderAll();
        } else {
          await refreshState();
        }
      }
    } catch (_err) {
      // Offline preview safe.
    }
  }

  policyFilterEl?.addEventListener("change", renderTraces);
  pluginFilterEl?.addEventListener("input", renderTraces);
  document.getElementById("agent-refresh-btn")?.addEventListener("click", refreshState);
  document.getElementById("agent-demo-run-btn")?.addEventListener("click", () => {
    void postAction("/agent-console/demo/run", {});
  });
  document.getElementById("agent-demo-approval-btn")?.addEventListener("click", () => {
    void postAction("/agent-console/demo/approval", {});
  });
  document.getElementById("agent-toggle-local-only")?.addEventListener("click", () => {
    const next = !(consoleState && consoleState.router && consoleState.router.local_only);
    void postAction("/agent-console/router/local-only", { local_only: next });
  });

  void refreshState();
})();
