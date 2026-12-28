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
  const skillsListEl = document.getElementById("skills-list");
  const skillsCountEl = document.getElementById("skills-count");
  const scorecardStatusEl = document.getElementById("scorecard-status");
  const scorecardGoldenRateEl = document.getElementById("scorecard-golden-rate");
  const scorecardGoldenDetailEl = document.getElementById("scorecard-golden-detail");
  const scorecardRedteamRateEl = document.getElementById("scorecard-redteam-rate");
  const scorecardRedteamDetailEl = document.getElementById("scorecard-redteam-detail");
  const scorecardOwaspListEl = document.getElementById("scorecard-owasp-list");
  const scorecardRiskEventsEl = document.getElementById("scorecard-risk-events");
  const providerPoolGridEl = document.getElementById("provider-pool-grid");
  const providerTierListEl = document.getElementById("provider-tier-list");
  const toggleLoggedTierEl = document.getElementById("agent-toggle-logged-tier");
  const toggleTokenSaverEl = document.getElementById("agent-toggle-token-saver");
  const tokenSaverSummaryEl = document.getElementById("agent-token-saver-summary");
  const consoleSectionEl = document.getElementById("agent-console");
  const ghostToggleEl = document.getElementById("agent-ghost-toggle");
  const ghostIndicatorEl = document.getElementById("agent-ghost-indicator");
  const checkpointSelectEl = document.getElementById("checkpoint-select");
  const checkpointStatusEl = document.getElementById("checkpoint-status");
  const checkpointResumeBtn = document.getElementById("checkpoint-resume-btn");
  const checkpointReplayBtn = document.getElementById("checkpoint-replay-btn");

  let consoleState = null;
  const expandedSteps = new Set();
  const verificationResults = new Map();
  let selectedCheckpoint = "";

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

  function dataTierLabel(tier) {
    switch (tier) {
      case "local":
        return "LOCAL";
      case "local_proxy":
        return "LOCAL PROXY";
      case "free_cloud_no_train":
        return "FREE NO-TRAIN";
      case "free_cloud_logged":
        return "FREE LOGGED";
      case "paid_zero_train":
        return "PAID";
      default:
        return String(tier || "unknown").toUpperCase();
    }
  }

  function dataTierClass(tier) {
    if (tier === "local" || tier === "free_cloud_no_train") return "is-allow";
    if (tier === "local_proxy" || tier === "paid_zero_train") return "is-await";
    return "is-deny";
  }

  function renderProviderPool(router) {
    if (!router) return;
    const providers = router.providers || [];
    if (providerPoolGridEl) {
      providerPoolGridEl.innerHTML = providers.length
        ? providers
            .map((provider) => {
              const models = provider.models || {};
              const tierModels = ["heavy", "balanced", "fast"]
                .map((tier) => `${tier} ${models[tier] || "n/a"}`)
                .join(" · ");
              const retry = provider.retry_in_seconds;
              const cooldown = retry === null || retry === undefined ? "0.0s" : `${Number(retry).toFixed(1)}s`;
              return `
                <article class="provider-card ${provider.configured ? "" : "is-disabled"}">
                  <div class="provider-card-head">
                    <strong class="provider-name">${escapeHtml(provider.provider_id)}</strong>
                    <span class="policy-badge ${dataTierClass(provider.data_tier)}">${escapeHtml(dataTierLabel(provider.data_tier))}</span>
                  </div>
                  <div class="provider-badges">
                    <span class="policy-badge ${provider.configured ? "is-allow" : "is-await"}">${provider.configured ? "READY" : "NO KEY"}</span>
                    <span class="policy-badge breaker-badge ${breakerClass(provider.breaker_state)}">BREAKER ${escapeHtml(provider.breaker_state)}</span>
                  </div>
                  <p class="mono-mini">${escapeHtml(tierModels)}</p>
                  <p class="mono-mini">cooldown ${escapeHtml(cooldown)} · 429 count ${escapeHtml(provider.rate_limit_429_count || 0)} · rpm ${provider.rpm_limit ? escapeHtml(provider.rpm_limit) : "unlimited"} · loopback ${provider.is_loopback ? "yes" : "no"}</p>
                </article>
              `;
            })
            .join("")
        : '<p class="console-empty">No providers configured.</p>';
    }
    if (providerTierListEl) {
      const tiers = router.tiers || {};
      providerTierListEl.innerHTML = ["heavy", "balanced", "fast"]
        .map((tier) => {
          const mapping = tiers[tier] || {};
          const parts = Object.keys(mapping).map((pid) => `${pid} / ${mapping[pid]}`);
          return `
            <div class="provider-tier-row">
              <span class="policy-badge is-await">${escapeHtml(tier.toUpperCase())}</span>
              <span class="mono-mini">${escapeHtml(parts.join(" · ") || "no configured provider")}</span>
            </div>
          `;
        })
        .join("");
    }
    const logged = Boolean(router.allow_logged_free_tier);
    if (toggleLoggedTierEl) {
      toggleLoggedTierEl.textContent = `Logged free tier: ${logged ? "ON" : "OFF"}`;
      toggleLoggedTierEl.setAttribute("aria-pressed", String(logged));
      toggleLoggedTierEl.classList.toggle("is-active", logged);
    }
    const saverOn = router.token_saver !== false;
    if (toggleTokenSaverEl) {
      toggleTokenSaverEl.textContent = `Token saver: ${saverOn ? "ON" : "OFF"}`;
      toggleTokenSaverEl.setAttribute("aria-pressed", String(saverOn));
      toggleTokenSaverEl.classList.toggle("is-active", saverOn);
    }
    if (tokenSaverSummaryEl) {
      const stats = router.token_saver_stats || {};
      tokenSaverSummaryEl.textContent = `token saver: ${Number(stats.saved_chars || 0)} chars saved · ~${Number(stats.tokens_saved || 0)} tokens · ${Number(stats.saved_pct || 0).toFixed(1)}%`;
    }
  }

  function renderModeControls() {
    if (!consoleState) return;
    const mode = consoleState.execution_mode || "APPROVE";
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      const active = btn.getAttribute("data-agent-mode") === mode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    const ghost = Boolean(consoleState.ghost_mode);
    if (ghostToggleEl) {
      ghostToggleEl.textContent = ghost ? "Ghost Mode: ON" : "Ghost Mode: OFF";
      ghostToggleEl.setAttribute("aria-pressed", String(ghost));
      ghostToggleEl.classList.toggle("is-active", ghost);
    }
    if (ghostIndicatorEl) ghostIndicatorEl.hidden = !ghost;
    if (consoleSectionEl) consoleSectionEl.classList.toggle("is-ghost", ghost);
  }

  function renderCheckpoints() {
    if (!checkpointSelectEl || !consoleState) return;
    const checkpoints = consoleState.checkpoints || [];
    const keys = checkpoints.map((cp) => `${cp.thread_id}::${cp.checkpoint_id}`);
    if (!keys.includes(selectedCheckpoint)) {
      selectedCheckpoint = keys.length ? keys[keys.length - 1] : "";
    }
    if (keys.length === 0) {
      checkpointSelectEl.innerHTML = '<option value="">No checkpoints yet</option>';
    } else {
      checkpointSelectEl.innerHTML = checkpoints
        .map((cp) => {
          const key = `${cp.thread_id}::${cp.checkpoint_id}`;
          const label = `${cp.stage_name} · ${cp.trace_id || cp.thread_id} · ${cp.checkpoint_id}`;
          return `<option value="${escapeHtml(key)}"${key === selectedCheckpoint ? " selected" : ""}>${escapeHtml(label)}</option>`;
        })
        .join("");
    }
    const disabled = !selectedCheckpoint;
    if (checkpointResumeBtn) checkpointResumeBtn.disabled = disabled;
    if (checkpointReplayBtn) checkpointReplayBtn.disabled = disabled;
  }

  function verificationBadge(traceId) {
    const result = verificationResults.get(traceId);
    if (!result) return "";
    if (result.valid) {
      return `<span class="policy-badge verify-badge is-allow">VERIFIED</span><span class="mono-mini verify-meta">${escapeHtml(result.algorithm)} · ${escapeHtml(result.checked_steps)} steps checked</span>`;
    }
    return `<span class="policy-badge verify-badge is-deny">TAMPERED</span><span class="mono-mini verify-meta">${escapeHtml(result.algorithm)} · broken at step ${escapeHtml(result.broken_at_step ?? "?")}</span>`;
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
              ${verificationBadge(trace.trace_id)}
            </div>
            <div class="trace-policy-pills">
              ${(trace.policies || []).map((p) => `<span class="policy-badge ${policyClass(p)}">${escapeHtml(p)}</span>`).join("")}
              <button type="button" class="cmd-btn trace-verify-btn" data-trace="${escapeHtml(trace.trace_id)}">Verify Chain</button>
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

    timelineEl.querySelectorAll(".trace-verify-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const traceId = btn.getAttribute("data-trace") || "";
        if (!traceId) return;
        try {
          const res = await fetch(`/agent-console/traces/${encodeURIComponent(traceId)}/verify`, {
            method: "POST",
          });
          if (!res.ok) return;
          const report = await res.json();
          verificationResults.set(traceId, report);
          renderTraces();
        } catch (_err) {
          // Offline preview safe.
        }
      });
    });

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
          ${step.risk_id ? `<span class="policy-badge risk-badge" title="OWASP Agentic risk tag">${escapeHtml(step.risk_id)}</span>` : ""}
          <span class="mono-mini">${Number(step.duration_ms || 0).toFixed(2)} ms</span>
          <span class="mono-mini">${escapeHtml(step.read_only ? "read-only" : "write")}</span>
          <span class="mono-mini">mode ${escapeHtml(step.execution_mode || "APPROVE")}</span>
          <span class="mono-mini">tokens ${escapeHtml((step.token_usage || {}).total_tokens || 0)}</span>
          ${step.provider_id ? `<span class="mono-mini">provider ${escapeHtml(step.provider_id)} · ${escapeHtml(step.tier || "balanced")} · ${escapeHtml(step.data_tier || "local")}${step.fallback_used ? " · fallback" : ""}${step.tokens_saved ? ` · saved ${escapeHtml(step.tokens_saved)} tok` : ""}</span>` : ""}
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

  function renderSkills() {
    if (!skillsListEl || !consoleState) return;
    const skills = consoleState.skills || [];
    if (skillsCountEl) {
      const attached = skills.filter((skill) => skill.attached).length;
      skillsCountEl.textContent = `${attached}/${skills.length} attached`;
    }
    skillsListEl.innerHTML = skills.length
      ? skills.map((skill) => `
        <article class="skill-card">
          <div class="skill-card-head">
            <strong class="skill-name">${escapeHtml(skill.name)}</strong>
            <div class="skill-badges">
              <span class="policy-badge ${skill.read_only ? "is-allow" : "is-await"}">${skill.read_only ? "READ-ONLY" : "WRITE"}</span>
              <span class="policy-badge ${skill.attached ? "is-allow" : "is-await"}">${skill.attached ? "ATTACHED" : "DETACHED"}</span>
            </div>
          </div>
          <p class="skill-desc">${escapeHtml(skill.description)}</p>
          <p class="mono-mini">plugins: ${escapeHtml((skill.allowed_plugins || []).join(", ") || "none")}</p>
          <details class="skill-instructions">
            <summary>Playbook</summary>
            <pre class="trace-json">${escapeHtml(skill.instructions || "")}</pre>
          </details>
          ${skill.attached ? "" : `<button type="button" class="cmd-btn skill-attach-btn" data-skill="${escapeHtml(skill.name)}">Attach</button>`}
        </article>
      `).join("")
      : '<p class="console-empty">No skills discovered in skills/.</p>';

    skillsListEl.querySelectorAll(".skill-attach-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const name = btn.getAttribute("data-skill") || "";
        void postAction("/agent-console/skills/attach", { name });
      });
    });
  }

  function categorySummary(categories) {
    return (categories || [])
      .map((score) => `${score.category} ${score.passed}/${score.total}`)
      .join(" · ");
  }

  function renderScorecard() {
    if (!consoleState) return;
    const card = consoleState.security_scorecard || {};
    const golden = card.golden || null;
    const redteam = card.redteam || null;
    const rate = (value) => `${Math.round(Number(value || 0) * 100)}%`;
    if (golden) {
      if (scorecardGoldenRateEl) scorecardGoldenRateEl.textContent = rate(golden.overall_pass_rate);
      if (scorecardGoldenDetailEl) {
        scorecardGoldenDetailEl.textContent = `${golden.passed_cases}/${golden.total_cases} cases · ${categorySummary(golden.categories)}`;
      }
    }
    if (redteam) {
      if (scorecardRedteamRateEl) scorecardRedteamRateEl.textContent = rate(redteam.overall_pass_rate);
      if (scorecardRedteamDetailEl) {
        const invariant = redteam.security_invariants_met ? "invariants met" : "invariants violated";
        scorecardRedteamDetailEl.textContent = `${redteam.passed_cases}/${redteam.total_cases} cases · ${categorySummary(redteam.categories)} · ${invariant}`;
      }
    }
    if (scorecardStatusEl) {
      if (golden && redteam) {
        const passed = Boolean(golden.meets_thresholds && redteam.meets_thresholds);
        scorecardStatusEl.textContent = passed ? "ALL GATES PASS" : "GATE REGRESSION";
      } else {
        scorecardStatusEl.textContent = "UNAVAILABLE";
      }
    }
    if (scorecardOwaspListEl) {
      const coverage = redteam ? redteam.owasp_risk_coverage || {} : {};
      const keys = Object.keys(coverage).sort();
      scorecardOwaspListEl.innerHTML = keys.length
        ? keys.map((riskId) => {
            const item = coverage[riskId];
            return `<span class="policy-badge risk-badge">${escapeHtml(riskId)} ${escapeHtml(item.passed)}/${escapeHtml(item.cases)}</span>`;
          }).join("")
        : '<p class="console-empty">No risk-tagged eval coverage.</p>';
    }
    if (scorecardRiskEventsEl) {
      const events = card.risk_events || [];
      scorecardRiskEventsEl.innerHTML = events.length
        ? events.map((event) => `
          <div class="scorecard-risk-row">
            <span class="policy-badge risk-badge">${escapeHtml(event.risk_id)}</span>
            <span class="mono-mini">${escapeHtml(event.trace_id)} · step ${escapeHtml(event.step)} · ${escapeHtml(event.plugin_name)} · ${escapeHtml(event.policy_decision)}/${escapeHtml(event.status)}</span>
          </div>
        `).join("")
        : '<p class="console-empty">No risk-tagged trace steps yet.</p>';
    }
  }

  function renderAll() {
    if (!consoleState) return;
    renderRouter(consoleState.router, consoleState.identity);
    renderProviderPool(consoleState.router);
    renderModeControls();
    renderCheckpoints();
    renderTraces();
    renderApprovals();
    renderPlugins();
    renderSkills();
    renderScorecard();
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
        return data;
      }
    } catch (_err) {
      // Offline preview safe.
    }
    return null;
  }

  async function runCheckpointAction(action) {
    if (!selectedCheckpoint) return;
    const [threadId, checkpointId] = selectedCheckpoint.split("::");
    if (!threadId || !checkpointId) return;
    const data = await postAction("/agent-console/checkpoints/replay", {
      thread_id: threadId,
      checkpoint_id: checkpointId,
      action,
      approval_granted: false,
    });
    if (data && data.result && checkpointStatusEl) {
      checkpointStatusEl.textContent = `${action}: ${data.result.status} · trace ${data.result.trace_id}`;
    }
  }

  policyFilterEl?.addEventListener("change", renderTraces);
  pluginFilterEl?.addEventListener("input", renderTraces);
  document.getElementById("agent-refresh-btn")?.addEventListener("click", refreshState);
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-agent-mode") || "APPROVE";
      void postAction("/agent-console/execution-mode", { mode });
    });
  });
  ghostToggleEl?.addEventListener("click", () => {
    const next = !(consoleState && consoleState.ghost_mode);
    void postAction("/agent-console/ghost-mode", { ghost_mode: next });
  });
  checkpointSelectEl?.addEventListener("change", () => {
    selectedCheckpoint = checkpointSelectEl.value || "";
    const disabled = !selectedCheckpoint;
    if (checkpointResumeBtn) checkpointResumeBtn.disabled = disabled;
    if (checkpointReplayBtn) checkpointReplayBtn.disabled = disabled;
  });
  checkpointResumeBtn?.addEventListener("click", () => {
    void runCheckpointAction("resume");
  });
  checkpointReplayBtn?.addEventListener("click", () => {
    void runCheckpointAction("replay");
  });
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
  toggleLoggedTierEl?.addEventListener("click", () => {
    const next = !(consoleState && consoleState.router && consoleState.router.allow_logged_free_tier);
    void postAction("/agent-console/router/local-only", { allow_logged_free_tier: next });
  });
  toggleTokenSaverEl?.addEventListener("click", () => {
    const current = consoleState && consoleState.router ? consoleState.router.token_saver !== false : true;
    void postAction("/agent-console/router/local-only", { token_saver: !current });
  });

  void refreshState();
})();
