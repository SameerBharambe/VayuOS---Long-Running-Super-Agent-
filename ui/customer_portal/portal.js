(() => {
  "use strict";

  if (window.location.search.includes("embed=1")) {
    document.body.classList.add("is-embedded");
  }

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const orgSelectEl = document.getElementById("org-select");
  const usecaseLabelEl = document.getElementById("org-usecase-label");
  const goalHeadingEl = document.getElementById("goal-heading");
  const goalForm = document.getElementById("goal-form");
  const goalInput = document.getElementById("goal-input");
  const orgAppsOwnerEl = document.getElementById("org-apps-owner");
  const connectedAppsEl = document.getElementById("org-connected-apps");
  const cardsContainer = document.getElementById("approval-cards");
  const pendingCountEl = document.getElementById("pending-count");
  const outcomeFeedEl = document.getElementById("outcome-feed");
  const outcomeCountEl = document.getElementById("outcome-count");

  const ORG_CONFIGS = {
    "acme-finance": {
      orgId: "acme-finance",
      name: "Acme Ledger",
      useCase: "FINANCE & VENDOR PAYMENTS",
      headline: "Review vendor invoices and calm payment drafts.",
      placeholder: "Prepare this week's unpaid vendor bills for review...",
      apps: [
        { id: "quickbooks", name: "QuickBooks", permission: "Read-only" },
        { id: "stripe", name: "Stripe", permission: "Drafts only" },
        { id: "google-workspace", name: "Google Drive", permission: "Read-only" },
      ],
      initialCards: [
        {
          request_id: "fin-401",
          workflow_id: "wf-fin-401",
          tool_name: "quickbooks.prepare_batch",
          app: "QuickBooks + Stripe",
          title: "Prepare Q4 vendor payments for approval",
          confidence: "96% match across 14 signed purchase orders",
          before: "14 unpaid bills queued ($18,420.00)",
          after: "Draft batch Q4-09 ready; zero funds moved yet",
          status: "pending",
          registered: false,
          bullets: [
            "Matched all 14 invoices against signed vendor quotes.",
            "Confirmed no duplicate invoice numbers exist.",
            "Prepared draft payout batch inside QuickBooks.",
            "Spending cap stays fixed at $18,420.00.",
            "Zero money transfers until you approve.",
          ],
          undoNote: "Cancel draft anytime before bank settlement",
        },
      ],
      initialOutcomes: [
        {
          id: "out-fin-1",
          app: "QuickBooks",
          status: "completed",
          summary: "Checked 48 November supplier receipts with zero mismatches.",
          time: "14m ago",
          undone: false,
          fresh: false,
        },
        {
          id: "out-fin-2",
          app: "Google Drive",
          status: "completed",
          summary: "Organized W-9 PDFs into the 2026 Audit folder.",
          time: "1h ago",
          undone: false,
          fresh: false,
        },
      ],
    },
    "nova-engineering": {
      orgId: "nova-engineering",
      name: "Nova Cloud",
      useCase: "PRODUCT & ENGINEERING DEPLOYS",
      headline: "Ship verified updates and preview sites calmly.",
      placeholder: "Verify release notes and stage a Netlify deploy preview...",
      apps: [
        { id: "github", name: "GitHub", permission: "Draft PRs only" },
        { id: "netlify", name: "Netlify", permission: "Preview deploys" },
        { id: "figma_figma", name: "Figma", permission: "Design inspect" },
      ],
      initialCards: [
        {
          request_id: "eng-208",
          workflow_id: "wf-eng-208",
          tool_name: "netlify.stage_preview",
          app: "GitHub + Netlify",
          title: "Publish staging preview #84 on Netlify",
          confidence: "98% — all 161 automated checks passed",
          before: "Production v2.14.0 live on app.novacloud.dev",
          after: "Isolated preview deploy-84--novacloud.netlify.app",
          status: "pending",
          registered: false,
          bullets: [
            "Built release branch cleanly without warnings.",
            "All product quality checks passed before packaging.",
            "Deploys to staging preview only, leaving production live.",
            "Team credentials remain hidden from logs.",
            "One click restores the previous preview anytime.",
          ],
          undoNote: "Instant rollback to build v2.14.0",
        },
      ],
      initialOutcomes: [
        {
          id: "out-eng-1",
          app: "GitHub",
          status: "completed",
          summary: "Prepared clean changelog from 12 merged product updates.",
          time: "22m ago",
          undone: false,
          fresh: false,
        },
        {
          id: "out-eng-2",
          app: "Figma",
          status: "completed",
          summary: "Synced button spacing tokens from VayuOS Foundations.",
          time: "2h ago",
          undone: false,
          fresh: false,
        },
      ],
    },
    "beacon-ops": {
      orgId: "beacon-ops",
      name: "Beacon Studio",
      useCase: "CLIENT & CAMPAIGN OPERATIONS",
      headline: "Keep Monday.com client boards and briefs aligned.",
      placeholder: "Update Monday.com launch board dates from client feedback...",
      apps: [
        { id: "monday", name: "Monday.com", permission: "Draft board edits" },
        { id: "google-workspace", name: "Google Drive", permission: "Read-only" },
      ],
      initialCards: [
        {
          request_id: "ops-315",
          workflow_id: "wf-ops-315",
          tool_name: "monday.update_timeline",
          app: "Monday.com",
          title: "Shift 6 launch dates on Monday.com Q1 board",
          confidence: "93% match with signed client timeline notes",
          before: "6 creative milestones due Dec 15",
          after: "Updated to Dec 22 with owner tags preserved",
          status: "pending",
          registered: false,
          bullets: [
            "Read approved timeline notes from Google Drive.",
            "Updates only 6 items inside the Q1 Launch board.",
            "Zero client messages are sent automatically.",
            "Assigned owners and budgets remain unchanged.",
            "Batch Undo restores every previous date.",
          ],
          undoNote: "Batch Undo restores original Dec 15 dates",
        },
      ],
      initialOutcomes: [
        {
          id: "out-ops-1",
          app: "Monday.com",
          status: "completed",
          summary: "Grouped 18 client intake requests by launch priority.",
          time: "35m ago",
          undone: false,
          fresh: false,
        },
      ],
    },
  };

  let activeOrgKey = "acme-finance";
  let state = cloneOrgState(activeOrgKey);

  function cloneOrgState(orgKey) {
    const cfg = ORG_CONFIGS[orgKey] || ORG_CONFIGS["acme-finance"];
    return {
      cfg,
      approvals: cfg.initialCards.map((c) => ({ ...c, bullets: [...c.bullets] })),
      outcomes: cfg.initialOutcomes.map((o) => ({ ...o })),
    };
  }

  function renderOrgContext() {
    const { cfg } = state;
    if (usecaseLabelEl) usecaseLabelEl.textContent = cfg.useCase;
    if (goalHeadingEl) goalHeadingEl.textContent = cfg.headline;
    if (goalInput) {
      goalInput.placeholder = cfg.placeholder;
      goalInput.value = cfg.placeholder.replace("...", ".");
    }
    if (orgAppsOwnerEl) orgAppsOwnerEl.textContent = cfg.name;

    if (connectedAppsEl) {
      connectedAppsEl.innerHTML = "";
      for (const app of cfg.apps) {
        const needsAuth = app.authenticated === false;
        const chip = document.createElement(needsAuth ? "a" : "span");
        if (needsAuth) {
          chip.setAttribute("href", "/workspace#mcps");
        }
        chip.className = `app-chip${needsAuth ? " is-unauth" : ""}`;
        const label = needsAuth ? "Sign in required" : app.permission;
        chip.innerHTML = `<strong>${app.name}</strong> <span class="app-perm">${label}</span>`;
        connectedAppsEl.appendChild(chip);
      }
    }
  }

  async function syncLiveOrgProfiles() {
    try {
      const res = await fetch("/org/profiles");
      if (!res.ok) return;
      const data = await res.json();
      if (!Array.isArray(data.profiles)) return;
      for (const live of data.profiles) {
        const local = ORG_CONFIGS[live.org_id];
        if (local && Array.isArray(live.apps_detail)) {
          local.apps = live.apps_detail.map((a) => ({
            id: a.id,
            name: a.name,
            authenticated: a.authenticated,
            permission: a.access_level === "read_only" ? "Read-only" : "Drafts allowed",
          }));
        }
      }
      if (data.locked_org_id) {
        activeOrgKey = data.locked_org_id;
        if (orgSelectEl) {
          orgSelectEl.value = data.locked_org_id;
          orgSelectEl.disabled = true;
          orgSelectEl.title = "Locked to your invited workspace";
        }
        const navLinks = document.querySelector(".portal-nav");
        if (navLinks) navLinks.hidden = true;
        const manageLink = document.querySelector(".scope-summary");
        if (manageLink) manageLink.hidden = true;
      }
      state = cloneOrgState(activeOrgKey);
      renderOrgContext();
      renderApprovals();
      renderOutcomes();
    } catch (_err) {
      // Uses local org defaults when opened offline.
    }
  }

  async function ensureRegistered(card) {
    if (card.registered) return;
    try {
      const res = await fetch("/approvals/request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: card.request_id,
          tenant_id: state.cfg.orgId,
          session_id: "portal-web",
          workflow_id: card.workflow_id,
          tool_name: card.tool_name,
          args: { title: card.title, app: card.app },
          risk_tier: "medium",
          summary_bullets: card.bullets,
          nonce: `n-${card.request_id}`,
          ttl_seconds: 300,
        }),
      });
      if (res.ok || res.status === 409) {
        card.registered = true;
      }
    } catch (_err) {
      // Keeps preview smooth even when gateway is offline.
    }
  }

  async function decideCard(cardId, decisionMode) {
    const card = state.approvals.find((item) => item.request_id === cardId);
    if (!card || card.status !== "pending") return;

    const approved = decisionMode !== "decline";
    await ensureRegistered(card);

    try {
      await fetch("/approvals/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: card.request_id,
          approved,
          decided_by: state.cfg.orgId,
          reason: decisionMode,
        }),
      });
    } catch (_err) {
      // Deterministic UI fallback.
    }

    card.status = approved ? "approved" : "rejected";
    state.outcomes.unshift({
      id: `out-${Date.now()}`,
      app: card.app,
      status: approved ? (decisionMode === "always" ? "allowed rule" : "completed") : "declined",
      summary: approved ? card.after : `Declined: ${card.title}`,
      time: "Just now",
      undone: false,
      fresh: !reducedMotionQuery.matches,
    });

    renderApprovals();
    renderOutcomes();
  }

  function renderApprovals() {
    if (!cardsContainer) return;
    cardsContainer.innerHTML = "";
    const pendingCount = state.approvals.filter((item) => item.status === "pending").length;
    if (pendingCountEl) {
      pendingCountEl.textContent = pendingCount === 0 ? "All caught up" : `${pendingCount} waiting`;
    }

    for (const card of state.approvals) {
      const article = document.createElement("article");
      article.className = "approval-card";
      if (card.status === "approved") article.classList.add("is-decided");
      if (card.status === "rejected") article.classList.add("is-rejected");

      const top = document.createElement("div");
      top.className = "card-top";
      const appTag = document.createElement("span");
      appTag.className = "tool-tag";
      appTag.textContent = card.app;

      const statusEl = document.createElement("span");
      statusEl.className = "risk-tag";
      if (card.status === "approved") {
        statusEl.classList.add("is-approved");
        statusEl.textContent = "APPROVED";
      } else if (card.status === "rejected") {
        statusEl.classList.add("is-rejected");
        statusEl.textContent = "DECLINED";
      } else {
        statusEl.textContent = "NEEDS REVIEW";
      }
      top.append(appTag, statusEl);

      const heading = document.createElement("h3");
      heading.className = "decision-title";
      heading.textContent = card.title;

      const conf = document.createElement("p");
      conf.className = "confidence-line";
      conf.textContent = `Confidence: ${card.confidence}`;

      const diff = document.createElement("div");
      diff.className = "decision-diff";
      diff.innerHTML = `
        <div><span class="diff-label">Before</span><p>${card.before}</p></div>
        <div><span class="diff-label">Planned Change</span><p>${card.after}</p></div>
      `;

      const bullets = document.createElement("ol");
      bullets.className = "ste-bullets";
      for (const line of card.bullets.slice(0, 5)) {
        const li = document.createElement("li");
        li.textContent = line;
        bullets.appendChild(li);
      }

      const whyDetails = document.createElement("details");
      whyDetails.className = "decision-why";
      whyDetails.open = Boolean(card.whyOpen);
      whyDetails.addEventListener("toggle", () => {
        card.whyOpen = whyDetails.open;
      });
      whyDetails.innerHTML = `<summary>Why we prepared this (${card.app})</summary><p>${card.confidence}. ${card.undoNote}.</p>`;

      const actions = document.createElement("div");
      actions.className = "card-actions";

      const approveBtn = document.createElement("button");
      approveBtn.type = "button";
      approveBtn.className = "btn-approve";
      approveBtn.textContent = card.status === "approved" ? "Approved" : "Approve once";
      approveBtn.disabled = card.status !== "pending";
      approveBtn.addEventListener("click", () => decideCard(card.request_id, "once"));

      const alwaysBtn = document.createElement("button");
      alwaysBtn.type = "button";
      alwaysBtn.className = "btn-always";
      alwaysBtn.textContent = "Always allow drafts";
      alwaysBtn.disabled = card.status !== "pending";
      alwaysBtn.addEventListener("click", () => decideCard(card.request_id, "always"));

      const declineBtn = document.createElement("button");
      declineBtn.type = "button";
      declineBtn.className = "btn-reject";
      declineBtn.textContent = card.status === "rejected" ? "Declined" : "Decline";
      declineBtn.disabled = card.status !== "pending";
      declineBtn.addEventListener("click", () => decideCard(card.request_id, "decline"));

      actions.append(approveBtn, alwaysBtn, declineBtn);
      article.append(top, heading, conf, diff, bullets, whyDetails, actions);
      cardsContainer.appendChild(article);
    }
  }

  function renderOutcomes() {
    if (!outcomeFeedEl) return;
    outcomeFeedEl.innerHTML = "";
    if (outcomeCountEl) {
      const activeDone = state.outcomes.filter((o) => !o.undone && o.status !== "declined").length;
      const undoneCount = state.outcomes.filter((o) => o.undone).length;
      outcomeCountEl.textContent = undoneCount > 0
        ? `${activeDone} completed · ${undoneCount} undone`
        : `${activeDone} completed`;
    }

    for (const item of state.outcomes) {
      const li = document.createElement("li");
      li.className = "outcome-item";
      if (item.fresh) li.classList.add("is-fresh");
      if (item.status === "declined" || item.undone) li.classList.add("is-rejected");

      const head = document.createElement("div");
      head.className = "outcome-head";
      head.innerHTML = `<span>${item.app}</span><span>${item.undone ? "UNDONE" : item.time}</span>`;

      const title = document.createElement("p");
      title.className = "outcome-title";
      title.textContent = item.undone ? `Reverted: ${item.summary}` : item.summary;

      const footer = document.createElement("div");
      footer.className = "outcome-foot";
      const st = document.createElement("span");
      st.className = "outcome-proof";
      st.textContent = item.undone ? "Original state restored" : item.status;
      footer.appendChild(st);

      if (!item.undone && item.status !== "declined") {
        const undoBtn = document.createElement("button");
        undoBtn.type = "button";
        undoBtn.className = "btn-undo";
        undoBtn.textContent = "Undo";
        undoBtn.addEventListener("click", () => {
          item.undone = true;
          renderOutcomes();
        });
        footer.appendChild(undoBtn);
      }

      li.append(head, title, footer);
      outcomeFeedEl.appendChild(li);

      if (item.fresh) {
        window.setTimeout(() => {
          item.fresh = false;
          li.classList.remove("is-fresh");
        }, 500);
      }
    }
  }

  orgSelectEl?.addEventListener("change", () => {
    activeOrgKey = orgSelectEl.value;
    state = cloneOrgState(activeOrgKey);
    renderOrgContext();
    renderApprovals();
    renderOutcomes();
  });

  if (goalForm && goalInput) {
    goalForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const goalText = goalInput.value.trim();
      if (!goalText) return;
      const idSuffix = String(Date.now()).slice(-4);
      const primaryApp = state.cfg.apps[0]?.name || "Workspace";
      const newCard = {
        request_id: `req-plan-${idSuffix}`,
        workflow_id: `wf-plan-${idSuffix}`,
        tool_name: `${primaryApp.toLowerCase().replace(/[^a-z]/g, "")}.prepare_plan`,
        app: state.cfg.apps.map((a) => a.name).join(" + "),
        title: goalText.slice(0, 72),
        confidence: "92% grounded in your connected workspace data",
        before: `Current ${primaryApp} state left untouched`,
        after: `Draft prepared in ${primaryApp} ready for review`,
        status: "pending",
        registered: false,
        bullets: [
          `Goal: ${goalText.slice(0, 80)}.`,
          `Uses only connected apps: ${state.cfg.apps.map((a) => a.name).join(", ")}.`,
          "Runs strictly inside draft preview mode first.",
          "Pauses for your approval before saving external changes.",
          "One click cancels or rolls back the action.",
        ],
        undoNote: "Cancel draft with one click",
      };
      await ensureRegistered(newCard);
      state.approvals.unshift(newCard);
      renderApprovals();
    });
  }

  renderOrgContext();
  renderApprovals();
  renderOutcomes();
  void syncLiveOrgProfiles();
})();
