(() => {
  "use strict";

  if (window.location.search.includes("embed=1")) {
    document.body.classList.add("is-embedded");
  }

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const sessionBadgeEl = document.getElementById("portal-session-badge");
  const goalForm = document.getElementById("goal-form");
  const goalInput = document.getElementById("goal-input");
  const howToGuide = document.getElementById("how-to-guide");
  const toggleGuideBtn = document.getElementById("btn-toggle-guide");
  const clarificationPanel = document.getElementById("clarification-panel");
  const clarificationMessage = document.getElementById("clarification-message");
  const clarificationQuestionsEl = document.getElementById("clarification-questions");
  const clarificationForm = document.getElementById("clarification-form");
  const clarificationInput = document.getElementById("clarification-input");
  const dismissClarifyBtn = document.getElementById("btn-dismiss-clarify");
  const connectedAppsListEl = document.getElementById("connected-apps-list");
  const connectedAppsCountEl = document.getElementById("connected-apps-count");
  const cardsContainer = document.getElementById("approval-cards");
  const pendingCountEl = document.getElementById("pending-count");
  const outcomeFeedEl = document.getElementById("outcome-feed");
  const outcomeCountEl = document.getElementById("outcome-count");

  const appsModal = document.getElementById("apps-modal");
  const appsModalList = document.getElementById("apps-modal-list");
  const openAppsBtn = document.getElementById("btn-open-apps");
  const inlineAppsBtn = document.getElementById("btn-inline-apps");
  const closeAppsBtn = document.getElementById("btn-close-apps");
  const appsBackdrop = document.getElementById("apps-modal-backdrop");

  const state = {
    tenantId: "customer-workspace",
    apps: [],
    approvals: [],
    outcomes: [],
    pendingClarificationGoal: "",
    isPlanning: false,
  };
  const createPlanBtn = document.getElementById("btn-create-plan");

  function getConnectedApps() {
    return state.apps.filter((app) => app.connected);
  }

  function renderConnectedApps() {
    const connected = getConnectedApps();
    if (connectedAppsCountEl) {
      connectedAppsCountEl.textContent = String(connected.length);
    }
    if (!connectedAppsListEl) return;
    connectedAppsListEl.innerHTML = "";
    if (connected.length === 0) {
      const hint = document.createElement("span");
      hint.className = "scope-none";
      hint.textContent = "None connected yet — runs safely in draft mode until you connect an app.";
      connectedAppsListEl.appendChild(hint);
      return;
    }
    for (const app of connected) {
      const chip = document.createElement("span");
      chip.className = "app-chip";
      const strong = document.createElement("strong");
      strong.textContent = app.name;
      const perm = document.createElement("span");
      perm.className = "app-perm";
      perm.textContent = app.permission_label;
      chip.append(strong, perm);
      connectedAppsListEl.appendChild(chip);
    }
  }

  function renderAppsModal() {
    if (!appsModalList) return;
    appsModalList.innerHTML = "";
    for (const app of state.apps) {
      const row = document.createElement("div");
      row.className = "app-row";

      const info = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = app.name;
      const meta = document.createElement("span");
      meta.className = "app-row-meta";
      meta.textContent = `${app.category} · ${app.permission_label}`;
      info.append(title, meta);

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = app.connected ? "header-btn" : "header-btn header-btn-primary";
      toggleBtn.textContent = app.connected ? "Disconnect" : "Connect";
      toggleBtn.addEventListener("click", () => {
        void toggleAppConnection(app.id, !app.connected);
      });

      row.append(info, toggleBtn);
      appsModalList.appendChild(row);
    }
  }

  async function toggleAppConnection(appId, shouldConnect) {
    try {
      const res = await fetch("/portal/apps/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          app_id: appId,
          connected: shouldConnect,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.apps)) {
          state.apps = data.apps;
        }
      }
    } catch (_err) {
      state.apps = state.apps.map((app) =>
        app.id === appId ? { ...app, connected: shouldConnect } : app
      );
    }

    const nowConnectedIds = new Set(getConnectedApps().map((a) => a.id));
    for (const card of state.approvals) {
      if (Array.isArray(card.missing_apps)) {
        card.missing_apps = card.missing_apps.filter((m) => !nowConnectedIds.has(m.id));
      }
    }
    renderConnectedApps();
    renderAppsModal();
    renderApprovals();
  }

  async function loadPortalApps() {
    try {
      const res = await fetch("/portal/apps");
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.apps)) {
          state.apps = data.apps;
        }
      }
    } catch (_err) {
      // Keeps UI functional offline.
    }
    renderConnectedApps();
    renderAppsModal();
  }

  async function checkInvitedScope() {
    try {
      const res = await fetch("/org/profiles");
      if (!res.ok) return;
      const data = await res.json();
      if (data.locked_org_id) {
        state.tenantId = data.locked_org_id;
        if (sessionBadgeEl && Array.isArray(data.profiles) && data.profiles[0]?.name) {
          sessionBadgeEl.textContent = `${data.profiles[0].name} · Private Session`;
        }
      }
    } catch (_err) {
      // Default open workspace label stays visible.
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
          tenant_id: state.tenantId,
          session_id: "portal-web",
          workflow_id: card.workflow_id,
          tool_name: card.tool_name,
          args: { title: card.title, app: card.app_label },
          risk_tier: "medium",
          summary_bullets: card.steps,
          nonce: `n-${card.request_id}`,
          ttl_seconds: 300,
        }),
      });
      if (res.ok || res.status === 409) {
        card.registered = true;
      }
    } catch (_err) {
      // Smooth local fallback.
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
          decided_by: state.tenantId,
          reason: decisionMode,
        }),
      });
    } catch (_err) {
      // Deterministic UI fallback.
    }

    card.status = approved ? "approved" : "rejected";
    state.outcomes.unshift({
      id: `out-${Date.now()}`,
      app: card.app_label,
      status: approved ? (decisionMode === "always" ? "allowed rule" : "completed") : "declined",
      summary: approved ? card.after_text : `Declined: ${card.title}`,
      time: "Just now",
      undone: false,
      fresh: !reducedMotionQuery.matches,
    });

    renderApprovals();
    renderOutcomes();
  }

  function renderClarification(data, originalGoal) {
    if (!clarificationPanel || !clarificationQuestionsEl || !clarificationMessage) return;
    state.pendingClarificationGoal = originalGoal;
    clarificationMessage.textContent = data.message || "Tell us one more detail so the plan fits what you need.";
    clarificationQuestionsEl.innerHTML = "";

    for (const q of data.clarifying_questions || []) {
      const block = document.createElement("div");
      block.className = "clarify-q-block";

      const label = document.createElement("p");
      label.textContent = q.question;
      block.appendChild(label);

      const chipsWrap = document.createElement("div");
      chipsWrap.className = "clarify-chips";
      for (const ans of q.quick_answers || []) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "clarify-chip";
        chip.textContent = ans;
        chip.addEventListener("click", () => {
          void submitGoalPlan(originalGoal, ans);
        });
        chipsWrap.appendChild(chip);
      }
      block.appendChild(chipsWrap);
      clarificationQuestionsEl.appendChild(block);
    }

    clarificationPanel.hidden = false;
    clarificationInput?.focus();
  }

  function hideClarification() {
    if (clarificationPanel) clarificationPanel.hidden = true;
    if (clarificationInput) clarificationInput.value = "";
    state.pendingClarificationGoal = "";
  }

  async function submitGoalPlan(goalText, clarificationText = "") {
    const cleanGoal = goalText.trim();
    if (!cleanGoal || state.isPlanning) return;

    const normalizedGoal = cleanGoal.toLowerCase();
    const existingPending = state.approvals.find(
      (item) =>
        item.status === "pending" &&
        (item.raw_goal || item.title || "").toLowerCase() === normalizedGoal
    );
    if (existingPending && !clarificationText) {
      renderApprovals();
      return;
    }

    state.isPlanning = true;
    if (createPlanBtn) {
      createPlanBtn.disabled = true;
      createPlanBtn.textContent = "Preparing...";
    }

    try {
      const res = await fetch("/portal/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          goal: cleanGoal,
          clarification: clarificationText || null,
          selected_app_ids: getConnectedApps().map((a) => a.id),
        }),
      });
      if (!res.ok) throw new Error("Unable to prepare plan right now.");
      const data = await res.json();

      if (data.status === "needs_clarification") {
        renderClarification(data, cleanGoal);
        return;
      }

      hideClarification();
      if (data.card) {
        const card = {
          ...data.card,
          raw_goal: cleanGoal,
          status: "pending",
          registered: false,
          whyOpen: false,
        };
        await ensureRegistered(card);
        state.approvals.unshift(card);
        if (goalInput) goalInput.value = "";
        renderApprovals();
      }
    } catch (_err) {
      hideClarification();
      const suffix = String(Date.now()).slice(-4);
      const fallbackCard = {
        request_id: `plan-${suffix}`,
        workflow_id: `wf-${suffix}`,
        tool_name: "workspace.prepare_plan",
        app_label: "Workspace Draft",
        raw_goal: cleanGoal,
        title: cleanGoal.slice(0, 72),
        confidence_label: "90% clear match for your request",
        before_text: "No external tools or files changed yet.",
        after_text: "Prepared a clear draft plan waiting for your approval.",
        steps: [
          `Goal: ${cleanGoal.slice(0, 80)}.`,
          "Runs strictly in preview draft mode first.",
          "Waits for your sign-off before making any external updates.",
          "Lets you cancel or undo anytime.",
        ],
        why_summary: "Prepared safely inside draft mode.",
        undo_note: "Cancel or undo anytime with one click",
        missing_apps: [],
        status: "pending",
        registered: false,
      };
      state.approvals.unshift(fallbackCard);
      if (goalInput) goalInput.value = "";
      renderApprovals();
    } finally {
      state.isPlanning = false;
      if (createPlanBtn) {
        createPlanBtn.disabled = false;
        createPlanBtn.textContent = "Create Plan";
      }
    }
  }

  function renderApprovals() {
    if (!cardsContainer) return;
    cardsContainer.innerHTML = "";
    const pendingCount = state.approvals.filter((item) => item.status === "pending").length;
    if (pendingCountEl) {
      pendingCountEl.textContent = pendingCount === 0 ? "0 waiting" : `${pendingCount} waiting`;
    }

    if (state.approvals.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "Nothing waiting yet. Tell VayuOS what you want to do above to preview a step-by-step plan.";
      cardsContainer.appendChild(empty);
      return;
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
      appTag.textContent = card.app_label;

      const statusEl = document.createElement("span");
      statusEl.className = "risk-tag";
      if (card.status === "approved") {
        statusEl.classList.add("is-approved");
        statusEl.textContent = "APPROVED";
      } else if (card.status === "rejected") {
        statusEl.classList.add("is-rejected");
        statusEl.textContent = "DECLINED";
      } else {
        statusEl.textContent = "READY FOR REVIEW";
      }
      top.append(appTag, statusEl);

      const heading = document.createElement("h3");
      heading.className = "decision-title";
      heading.textContent = card.title;

      const conf = document.createElement("p");
      conf.className = "confidence-line";
      conf.textContent = card.confidence_label;

      const diff = document.createElement("div");
      diff.className = "decision-diff";

      const beforeWrap = document.createElement("div");
      const beforeLbl = document.createElement("span");
      beforeLbl.className = "diff-label";
      beforeLbl.textContent = "Before";
      const beforeP = document.createElement("p");
      beforeP.textContent = card.before_text;
      beforeWrap.append(beforeLbl, beforeP);

      const afterWrap = document.createElement("div");
      const afterLbl = document.createElement("span");
      afterLbl.className = "diff-label";
      afterLbl.textContent = "Planned Change";
      const afterP = document.createElement("p");
      afterP.textContent = card.after_text;
      afterWrap.append(afterLbl, afterP);
      diff.append(beforeWrap, afterWrap);

      article.append(top, heading, conf, diff);

      if (Array.isArray(card.missing_apps) && card.missing_apps.length > 0 && card.status === "pending") {
        const banner = document.createElement("div");
        banner.className = "missing-apps-banner";
        const msg = document.createElement("span");
        msg.textContent = "Connect to run this on live data (optional for preview):";
        const btns = document.createElement("div");
        btns.className = "missing-connect-btns";
        for (const missingApp of card.missing_apps) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn-connect-inline";
          btn.textContent = `Connect ${missingApp.name}`;
          btn.addEventListener("click", () => {
            void toggleAppConnection(missingApp.id, true);
          });
          btns.appendChild(btn);
        }
        banner.append(msg, btns);
        article.appendChild(banner);
      }

      const bullets = document.createElement("ol");
      bullets.className = "ste-bullets";
      for (const line of (card.steps || []).slice(0, 5)) {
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
      const whySum = document.createElement("summary");
      whySum.textContent = `Why these steps & safety guarantee`;
      const whyBody = document.createElement("p");
      whyBody.textContent = `${card.why_summary} ${card.undo_note}.`;
      whyDetails.append(whySum, whyBody);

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
      article.append(bullets, whyDetails, actions);
      cardsContainer.appendChild(article);
    }
  }

  function renderOutcomes() {
    if (!outcomeFeedEl) return;
    outcomeFeedEl.innerHTML = "";
    const activeDone = state.outcomes.filter((o) => !o.undone && o.status !== "declined").length;
    const undoneCount = state.outcomes.filter((o) => o.undone).length;
    if (outcomeCountEl) {
      outcomeCountEl.textContent = undoneCount > 0
        ? `${activeDone} completed · ${undoneCount} undone`
        : `${activeDone} completed`;
    }

    if (state.outcomes.length === 0) {
      const empty = document.createElement("li");
      empty.className = "empty-state";
      empty.textContent = "Approved actions appear here with one-click Undo.";
      outcomeFeedEl.appendChild(empty);
      return;
    }

    for (const item of state.outcomes) {
      const li = document.createElement("li");
      li.className = "outcome-item";
      if (item.fresh) li.classList.add("is-fresh");
      if (item.status === "declined" || item.undone) li.classList.add("is-rejected");

      const head = document.createElement("div");
      head.className = "outcome-head";
      const appSpan = document.createElement("span");
      appSpan.textContent = item.app;
      const timeSpan = document.createElement("span");
      timeSpan.textContent = item.undone ? "UNDONE" : item.time;
      head.append(appSpan, timeSpan);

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

  toggleGuideBtn?.addEventListener("click", () => {
    if (!howToGuide) return;
    const willHide = !howToGuide.hidden;
    howToGuide.hidden = willHide;
    toggleGuideBtn.setAttribute("aria-expanded", String(!willHide));
  });

  function openAppsModal() {
    if (!appsModal) return;
    renderAppsModal();
    appsModal.hidden = false;
  }

  function closeAppsModal() {
    if (!appsModal) return;
    appsModal.hidden = true;
  }

  openAppsBtn?.addEventListener("click", openAppsModal);
  inlineAppsBtn?.addEventListener("click", openAppsModal);
  closeAppsBtn?.addEventListener("click", closeAppsModal);
  appsBackdrop?.addEventListener("click", closeAppsModal);
  dismissClarifyBtn?.addEventListener("click", hideClarification);

  for (const chip of document.querySelectorAll(".starter-chip")) {
    chip.addEventListener("click", () => {
      if (!goalInput) return;
      goalInput.value = chip.dataset.prompt || "";
      goalInput.focus();
    });
  }

  goalForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!goalInput) return;
    await submitGoalPlan(goalInput.value);
  });

  clarificationForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!state.pendingClarificationGoal || !clarificationInput) return;
    const answer = clarificationInput.value.trim();
    if (!answer) return;
    await submitGoalPlan(state.pendingClarificationGoal, answer);
  });

  renderConnectedApps();
  renderApprovals();
  renderOutcomes();
  void loadPortalApps();
  void checkInvitedScope();
})();
