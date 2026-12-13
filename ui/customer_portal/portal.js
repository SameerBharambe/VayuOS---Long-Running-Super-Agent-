(() => {
  "use strict";

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const goalForm = document.getElementById("goal-form");
  const goalInput = document.getElementById("goal-input");
  const scopePills = Array.from(document.querySelectorAll(".scope-pill"));
  const scopeSummary = document.getElementById("scope-summary");
  const cardsContainer = document.getElementById("approval-cards");
  const pendingCountEl = document.getElementById("pending-count");
  const outcomeFeedEl = document.getElementById("outcome-feed");
  const outcomeCountEl = document.getElementById("outcome-count");

  const TENANT_ID = "tenant-acme";
  const SESSION_ID = "sess-07";

  const state = {
    scopes: new Set(["read:ledger", "write:drafts"]),
    approvals: [
      {
        request_id: "req-ledger-401",
        workflow_id: "wf-reconcile-401",
        tool_name: "ledger.stage_payout_batch",
        args: { batch_id: "Q4-2026-09", currency: "USD", max_items: 14 },
        risk_tier: "high",
        nonce: "9f2a4c8e110b7d31",
        ttl_seconds: 300,
        status: "pending",
        registered: false,
        summary_bullets: [
          "Read 14 verified vendor invoices from the Q4 ledger.",
          "Match each invoice against signed purchase order hashes.",
          "Write one draft payout batch inside the staging schema.",
          "Make zero external bank transfers during this step.",
          "Expire this approval token automatically after 300 seconds.",
        ],
      },
      {
        request_id: "req-notify-402",
        workflow_id: "wf-reconcile-402",
        tool_name: "erp.export_audit_digest",
        args: { quarter: "2026-Q4", format: "csv", redact_pii: true },
        risk_tier: "medium",
        nonce: "3c81f09a4412e6b0",
        ttl_seconds: 600,
        status: "pending",
        registered: false,
        summary_bullets: [
          "Collect closed reconciliation records for quarter 2026-Q4.",
          "Mask personal tax identifiers before building the file.",
          "Export one read-only CSV digest to the audit bucket.",
          "Keep source accounting records unchanged and locked.",
          "Bind this export to tenant-acme and session sess-07.",
        ],
      },
    ],
    outcomes: [
      {
        id: "out-100",
        tool_name: "ledger.verify_hashes",
        status: "approved",
        summary: "Verified 48 ledger merkle proofs without mismatch.",
        proof: "sig:71d8a4e9 :: wf-reconcile-399",
        fresh: false,
      },
      {
        id: "out-101",
        tool_name: "sandbox.lint_policy",
        status: "approved",
        summary: "Confirmed OAuth scope read:ledger passes least-privilege check.",
        proof: "sig:49c0b211 :: wf-policy-388",
        fresh: false,
      },
    ],
  };

  function renderScopes() {
    for (const pill of scopePills) {
      const scope = pill.dataset.scope || "";
      const active = state.scopes.has(scope);
      pill.classList.toggle("is-selected", active);
      pill.setAttribute("aria-pressed", active ? "true" : "false");
    }
    if (scopeSummary) {
      const activeList = Array.from(state.scopes);
      scopeSummary.textContent = activeList.length
        ? `Active mask: ${activeList.join(", ")}`
        : "Active mask: none (read-only)";
    }
  }

  async function ensureRegistered(card) {
    if (card.registered) {
      return;
    }
    try {
      const res = await fetch("/approvals/request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: card.request_id,
          tenant_id: TENANT_ID,
          session_id: SESSION_ID,
          workflow_id: card.workflow_id,
          tool_name: card.tool_name,
          args: card.args,
          risk_tier: card.risk_tier,
          summary_bullets: card.summary_bullets,
          nonce: card.nonce,
          ttl_seconds: card.ttl_seconds,
        }),
      });
      if (res.ok || res.status === 409) {
        card.registered = true;
      }
    } catch (_err) {
      // Offline preview fallback remains deterministic without crashing UI.
    }
  }

  async function decideCard(cardId, approved) {
    const card = state.approvals.find((item) => item.request_id === cardId);
    if (!card || card.status !== "pending") {
      return;
    }

    await ensureRegistered(card);

    let proofText = `nonce:${card.nonce.slice(0, 10)} :: ${card.workflow_id}`;
    try {
      const res = await fetch("/approvals/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: card.request_id,
          approved,
          decided_by: "customer-operator",
          reason: approved ? "Verified 5-bullet ASD-STE100 summary" : "Rejected in portal",
        }),
      });
      if (res.ok) {
        const data = await res.json();
        const tokenSnippet = data.approval_token
          ? `tok:${String(data.approval_token).slice(0, 18)}...`
          : "tok:none";
        const signalId = data.signal_record ? data.signal_record.signal_id : card.workflow_id;
        proofText = `${tokenSnippet} :: sig:${signalId}`;
      }
    } catch (_err) {
      // Local state update still completes when previewed without HITL gateway.
    }

    card.status = approved ? "approved" : "rejected";
    state.outcomes.unshift({
      id: `out-${Date.now()}`,
      tool_name: card.tool_name,
      status: card.status,
      summary: approved
        ? `Signed anti-TOCTOU approval for ${card.tool_name}.`
        : `Blocked execution for ${card.tool_name}.`,
      proof: proofText,
      fresh: !reducedMotionQuery.matches,
    });

    renderApprovals();
    renderOutcomes();
  }

  function renderApprovals() {
    if (!cardsContainer) {
      return;
    }
    cardsContainer.innerHTML = "";
    const pendingCount = state.approvals.filter((item) => item.status === "pending").length;
    if (pendingCountEl) {
      pendingCountEl.textContent = `${pendingCount} pending`;
    }

    for (const card of state.approvals) {
      const article = document.createElement("article");
      article.className = "approval-card";
      if (card.status === "approved") {
        article.classList.add("is-decided");
      } else if (card.status === "rejected") {
        article.classList.add("is-rejected");
      }

      const top = document.createElement("div");
      top.className = "card-top";

      const toolEl = document.createElement("span");
      toolEl.className = "tool-tag";
      toolEl.textContent = card.tool_name;

      const statusEl = document.createElement("span");
      statusEl.className = "risk-tag";
      if (card.status === "approved") {
        statusEl.classList.add("is-approved");
        statusEl.textContent = "SIGNED";
      } else if (card.status === "rejected") {
        statusEl.classList.add("is-rejected");
        statusEl.textContent = "REJECTED";
      } else {
        statusEl.textContent = `RISK: ${card.risk_tier.toUpperCase()}`;
      }

      top.append(toolEl, statusEl);

      const bullets = document.createElement("ol");
      bullets.className = "ste-bullets";
      for (const line of card.summary_bullets.slice(0, 5)) {
        const li = document.createElement("li");
        li.textContent = line;
        bullets.appendChild(li);
      }

      const meta = document.createElement("div");
      meta.className = "token-meta";
      meta.innerHTML = `<span>req:${card.request_id}</span><span>nonce:${card.nonce.slice(0, 12)}</span><span>ttl:${card.ttl_seconds}s</span>`;

      const actions = document.createElement("div");
      actions.className = "card-actions";

      const approveBtn = document.createElement("button");
      approveBtn.type = "button";
      approveBtn.className = "btn-approve";
      approveBtn.textContent = card.status === "approved" ? "Approved & Signed" : "Approve & Sign";
      approveBtn.disabled = card.status !== "pending";
      approveBtn.addEventListener("click", () => decideCard(card.request_id, true));

      const rejectBtn = document.createElement("button");
      rejectBtn.type = "button";
      rejectBtn.className = "btn-reject";
      rejectBtn.textContent = card.status === "rejected" ? "Rejected" : "Reject";
      rejectBtn.disabled = card.status !== "pending";
      rejectBtn.addEventListener("click", () => decideCard(card.request_id, false));

      actions.append(approveBtn, rejectBtn);
      article.append(top, bullets, meta, actions);
      cardsContainer.appendChild(article);
    }
  }

  function renderOutcomes() {
    if (!outcomeFeedEl) {
      return;
    }
    outcomeFeedEl.innerHTML = "";
    if (outcomeCountEl) {
      outcomeCountEl.textContent = `${state.outcomes.length} verified`;
    }

    for (const item of state.outcomes) {
      const li = document.createElement("li");
      li.className = "outcome-item";
      if (item.fresh) {
        li.classList.add("is-fresh");
      }
      if (item.status === "rejected") {
        li.classList.add("is-rejected");
      }

      const head = document.createElement("div");
      head.className = "outcome-head";
      head.innerHTML = `<span>${item.tool_name}</span><span>${item.status.toUpperCase()}</span>`;

      const title = document.createElement("p");
      title.className = "outcome-title";
      title.textContent = item.summary;

      const proof = document.createElement("p");
      proof.className = "outcome-proof";
      proof.textContent = item.proof;

      li.append(head, title, proof);
      outcomeFeedEl.appendChild(li);

      if (item.fresh) {
        window.setTimeout(() => {
          item.fresh = false;
          li.classList.remove("is-fresh");
        }, 500);
      }
    }
  }

  for (const pill of scopePills) {
    pill.addEventListener("click", () => {
      const scope = pill.dataset.scope || "";
      if (state.scopes.has(scope)) {
        state.scopes.delete(scope);
      } else {
        state.scopes.add(scope);
      }
      renderScopes();
    });
  }

  if (goalForm && goalInput) {
    goalForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const goalText = goalInput.value.trim();
      if (!goalText) {
        return;
      }
      const idSuffix = String(Date.now()).slice(-4);
      const scopes = Array.from(state.scopes);
      const newCard = {
        request_id: `req-goal-${idSuffix}`,
        workflow_id: `wf-goal-${idSuffix}`,
        tool_name: scopes.includes("hitl:remittance")
          ? "remittance.prepare_transfer"
          : "workspace.execute_goal",
        args: { goal: goalText, scopes },
        risk_tier: scopes.includes("hitl:remittance") ? "high" : "medium",
        nonce: `n${idSuffix}${Math.random().toString(16).slice(2, 12)}`,
        ttl_seconds: 300,
        status: "pending",
        registered: false,
        summary_bullets: [
          `Run coworker task: ${goalText.slice(0, 72)}.`,
          `Restrict tool access to scopes: ${scopes.join(", ") || "read-only"}.`,
          "Bind arguments to canonical HMAC-SHA256 approval claims.",
          "Pause workflow on Temporal signal until operator signs.",
          "Expire unsigned request automatically after 300 seconds.",
        ],
      };
      await ensureRegistered(newCard);
      state.approvals.unshift(newCard);
      renderApprovals();
    });
  }

  renderScopes();
  renderApprovals();
  renderOutcomes();
})();
