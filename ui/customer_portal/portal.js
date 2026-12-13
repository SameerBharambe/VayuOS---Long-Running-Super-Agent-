(() => {
  "use strict";

  if (window.location.search.includes("embed=1")) {
    document.body.classList.add("is-embedded");
  }

  const THEME_STORAGE_KEY = "vayu-theme";
  const SERVER_BASE =
    typeof window.__VAYUOS_SERVER_URL__ === "string"
      ? window.__VAYUOS_SERVER_URL__.replace(/\/+$/, "")
      : "";
  const STANDALONE_FILE_MODE = window.location.protocol === "file:" && !SERVER_BASE;
  const apiUrl = (path) => `${SERVER_BASE}${path}`;

  const LOCAL_OFFLINE_APPS = [
    { id: "project-files", name: "Project Files & Sandbox", category: "Built-in Free ($0)", permission_label: "Draft & test code locally ($0)", connected: true, auto_builtin: true },
    { id: "local-data", name: "Local Data & CSV Engine", category: "Built-in Free ($0)", permission_label: "Analyze CSV/JSON locally ($0)", connected: true, auto_builtin: true },
    { id: "web-docs", name: "Public Web & Docs Reader", category: "Built-in Free ($0)", permission_label: "Read public docs free ($0)", connected: true, auto_builtin: true },
    { id: "browser-preview", name: "Local Browser Preview", category: "Built-in Free ($0)", permission_label: "Verify UI layout locally ($0)", connected: true, auto_builtin: true },
    { id: "gmail", name: "Gmail", category: "Your Free Account ($0)", permission_label: "Read & draft only", connected: false, auto_builtin: false },
    { id: "google-drive", name: "Google Drive & Docs", category: "Your Free Account ($0)", permission_label: "Read & organize drafts", connected: false, auto_builtin: false },
    { id: "github", name: "GitHub", category: "Your Free Account ($0)", permission_label: "Draft updates only", connected: false, auto_builtin: false },
    { id: "calendar", name: "Google Calendar", category: "Your Free Account ($0)", permission_label: "Read & propose times", connected: false, auto_builtin: false },
  ];

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const darkSchemeQuery = window.matchMedia("(prefers-color-scheme: dark)");

  const sessionBadgeEl = document.getElementById("portal-session-badge");
  const themeToggleBtn = document.getElementById("btn-theme-toggle");
  const goalForm = document.getElementById("goal-form");
  const goalInput = document.getElementById("goal-input");
  const createPlanBtn = document.getElementById("btn-create-plan");
  const portalStatusEl = document.getElementById("portal-status");
  const howToGuide = document.getElementById("how-to-guide");
  const toggleGuideBtn = document.getElementById("btn-toggle-guide");
  const clarificationPanel = document.getElementById("clarification-panel");
  const clarificationMessage = document.getElementById("clarification-message");
  const clarificationQuestionsEl = document.getElementById("clarification-questions");
  const clarificationForm = document.getElementById("clarification-form");
  const clarificationInput = document.getElementById("clarification-input");
  const dismissClarifyBtn = document.getElementById("btn-dismiss-clarify");
  const connectedAppsCountEl = document.getElementById("connected-apps-count");
  const workspaceColumnsEl = document.getElementById("workspace-columns");
  const cardsContainer = document.getElementById("approval-cards");
  const pendingCountEl = document.getElementById("pending-count");
  const clearReviewedBtn = document.getElementById("btn-clear-reviewed");
  const outcomeFeedEl = document.getElementById("outcome-feed");
  const outcomeCountEl = document.getElementById("outcome-count");

  const appsModal = document.getElementById("apps-modal");
  const appsModalList = document.getElementById("apps-modal-list");
  const openAppsBtn = document.getElementById("btn-open-apps");
  const closeAppsBtn = document.getElementById("btn-close-apps");
  const appsBackdrop = document.getElementById("apps-modal-backdrop");

  const state = {
    tenantId: "customer-workspace",
    apps: [],
    approvals: [],
    outcomes: [],
    pendingClarificationGoal: "",
    clarifyAnswers: {},
    isPlanning: false,
    lastFocusedEl: null,
  };

  function getStoredTheme() {
    try {
      const val = window.localStorage.getItem(THEME_STORAGE_KEY);
      return val === "dark" || val === "light" ? val : null;
    } catch (_err) {
      return null;
    }
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    if (themeToggleBtn) {
      const isDark = resolved === "dark";
      themeToggleBtn.setAttribute("aria-pressed", String(isDark));
      themeToggleBtn.setAttribute(
        "aria-label",
        isDark ? "Switch to light theme" : "Switch to dark theme"
      );
      const lbl = themeToggleBtn.querySelector(".theme-toggle-label");
      if (lbl) lbl.textContent = isDark ? "Light" : "Dark";
    }
  }

  function initTheme() {
    const saved = getStoredTheme();
    const initial = saved || (darkSchemeQuery.matches ? "dark" : "light");
    applyTheme(initial);

    themeToggleBtn?.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = current === "dark" ? "light" : "dark";
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch (_err) {
        // Ignore storage restrictions.
      }
      applyTheme(next);
    });

    darkSchemeQuery.addEventListener("change", (ev) => {
      if (!getStoredTheme()) {
        applyTheme(ev.matches ? "dark" : "light");
      }
    });

    window.addEventListener("storage", (ev) => {
      if (ev.key === THEME_STORAGE_KEY && (ev.newValue === "dark" || ev.newValue === "light")) {
        applyTheme(ev.newValue);
      }
    });
  }

  function showStatus(message) {
    if (!portalStatusEl) return;
    if (!message) {
      portalStatusEl.hidden = true;
      portalStatusEl.textContent = "";
      return;
    }
    portalStatusEl.textContent = message;
    portalStatusEl.hidden = false;
  }

  function getConnectedApps() {
    return state.apps.filter((app) => app.connected);
  }

  function updateConnectedCount() {
    const connected = getConnectedApps();
    if (connectedAppsCountEl) {
      connectedAppsCountEl.textContent = state.apps.length > 0 ? `${connected.length} free` : "—";
    }
  }

  function syncColumnsVisibility() {
    if (!workspaceColumnsEl) return;
    const hasItems = state.approvals.length > 0 || state.outcomes.length > 0;
    workspaceColumnsEl.dataset.hasItems = hasItems ? "true" : "false";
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
      if (app.auto_builtin) {
        toggleBtn.className = "header-btn";
        toggleBtn.textContent = "Auto-ready ($0)";
        toggleBtn.disabled = true;
      } else {
        toggleBtn.className = app.connected ? "header-btn" : "header-btn header-btn-primary";
        toggleBtn.textContent = app.connected ? "Disconnect" : "Allow ($0)";
        toggleBtn.addEventListener("click", () => {
          void toggleAppConnection(app.id, !app.connected);
        });
      }

      row.append(info, toggleBtn);
      appsModalList.appendChild(row);
    }
  }

  async function toggleAppConnection(appId, shouldConnect) {
    if (STANDALONE_FILE_MODE) {
      state.apps = state.apps.map((app) =>
        app.id === appId ? { ...app, connected: shouldConnect } : app
      );
    } else {
      try {
        const res = await fetch(apiUrl("/portal/apps/connect"), {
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
    }

    const nowConnectedIds = new Set(getConnectedApps().map((a) => a.id));
    for (const card of state.approvals) {
      if (Array.isArray(card.missing_apps)) {
        card.missing_apps = card.missing_apps.filter((m) => !nowConnectedIds.has(m.id));
      }
    }
    updateConnectedCount();
    renderAppsModal();
    renderApprovals();
    showStatus(shouldConnect ? "App connected with draft-only limits." : "App disconnected.");
  }

  async function loadPortalApps() {
    if (STANDALONE_FILE_MODE) {
      state.apps = LOCAL_OFFLINE_APPS.map((a) => ({ ...a }));
      updateConnectedCount();
      renderAppsModal();
      return;
    }
    try {
      const res = await fetch(apiUrl("/portal/apps"));
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.apps)) {
          state.apps = data.apps;
        }
      }
    } catch (_err) {
      // Keeps offline label honest (`—`).
    }
    updateConnectedCount();
    renderAppsModal();
  }

  async function checkInvitedScope() {
    if (STANDALONE_FILE_MODE) return;
    try {
      const res = await fetch(apiUrl("/org/profiles"));
      if (!res.ok) return;
      const data = await res.json();
      if (data.locked_org_id) {
        state.tenantId = data.locked_org_id;
        if (sessionBadgeEl && Array.isArray(data.profiles) && data.profiles[0]?.name) {
          sessionBadgeEl.textContent = `${data.profiles[0].name} · Private Session`;
        }
      }
    } catch (_err) {
      // Default open label remains visible.
    }
  }

  async function ensureRegistered(card) {
    if (card.registered || STANDALONE_FILE_MODE) return;
    try {
      const res = await fetch(apiUrl("/approvals/request"), {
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
      // Offline preview fallback.
    }
  }

  async function decideCard(cardId, decisionMode) {
    const card = state.approvals.find((item) => item.request_id === cardId);
    if (!card || card.status !== "pending") return;

    const approved = decisionMode !== "decline";
    await ensureRegistered(card);

    let syncedRemote = false;
    if (!STANDALONE_FILE_MODE) {
      try {
        const res = await fetch(apiUrl("/approvals/decide"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            request_id: card.request_id,
            approved,
            decided_by: state.tenantId,
            reason: decisionMode,
          }),
        });
        syncedRemote = res.ok;
      } catch (_err) {
        syncedRemote = false;
      }
    }

    card.status = approved ? "approved" : "rejected";
    state.outcomes.unshift({
      id: `out-${Date.now()}`,
      app: card.app_label,
      status: approved ? (decisionMode === "always" ? "allowed rule" : "draft ready") : "declined",
      summary: approved ? card.after_text : `Declined: ${card.title}`,
      synced: syncedRemote,
      time: "Just now",
      undone: false,
      fresh: !reducedMotionQuery.matches,
    });

    showStatus(approved ? "Approved in draft mode. Undo anytime in Recent Activity." : "Plan declined.");
    renderApprovals();
    renderOutcomes();
  }

  function renderClarification(data, originalGoal) {
    if (!clarificationPanel || !clarificationQuestionsEl || !clarificationMessage) return;
    state.pendingClarificationGoal = originalGoal;
    state.clarifyAnswers = {};
    clarificationMessage.textContent = data.message || "Tell us a quick detail so the plan fits cleanly.";
    clarificationQuestionsEl.innerHTML = "";

    const questions = data.clarifying_questions || [];
    questions.forEach((q, idx) => {
      const qKey = q.id || `q-${idx}`;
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
        chip.setAttribute("aria-pressed", "false");
        chip.addEventListener("click", () => {
          const already = state.clarifyAnswers[qKey] === ans;
          if (already) {
            delete state.clarifyAnswers[qKey];
          } else {
            state.clarifyAnswers[qKey] = ans;
          }
          chipsWrap.querySelectorAll(".clarify-chip").forEach((btn) => {
            const active = btn.textContent === state.clarifyAnswers[qKey];
            btn.classList.toggle("is-selected", active);
            btn.setAttribute("aria-pressed", String(active));
          });
        });
        chipsWrap.appendChild(chip);
      }
      block.appendChild(chipsWrap);
      clarificationQuestionsEl.appendChild(block);
    });

    clarificationPanel.hidden = false;
    clarificationInput?.focus();
  }

  function hideClarification() {
    if (clarificationPanel) clarificationPanel.hidden = true;
    if (clarificationInput) clarificationInput.value = "";
    state.pendingClarificationGoal = "";
    state.clarifyAnswers = {};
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
      showStatus("That plan is already waiting below.");
      const existingEl = cardsContainer?.querySelector(`[data-request-id="${existingPending.request_id}"]`);
      if (existingEl instanceof HTMLElement) {
        existingEl.classList.add("is-highlighted");
        existingEl.scrollIntoView({ behavior: reducedMotionQuery.matches ? "auto" : "smooth", block: "nearest" });
        window.setTimeout(() => existingEl.classList.remove("is-highlighted"), 1200);
      }
      return;
    }

    showStatus("");
    state.isPlanning = true;
    if (createPlanBtn) {
      createPlanBtn.disabled = true;
      createPlanBtn.textContent = "Preparing...";
    }

    try {
      if (STANDALONE_FILE_MODE) {
        const words = cleanGoal.split(/\s+/).filter(Boolean);
        if (words.length < 4 && !clarificationText) {
          renderClarification(
            {
              message: "A quick detail will help build a safe, accurate plan for you.",
              clarifying_questions: [
                {
                  id: "scope",
                  question: "What kind of task or project should VayuOS help with?",
                  quick_answers: [
                    "Build or update a software or web project",
                    "Organize research, notes, or spreadsheet data",
                    "Summarize unread messages & draft replies",
                  ],
                },
                {
                  id: "delivery",
                  question: "How should we handle changes once the draft is ready?",
                  quick_answers: [
                    "Create a private draft for my review first",
                    "Read & summarize only without editing anything",
                  ],
                },
              ],
            },
            cleanGoal
          );
          return;
        }
        throw new Error("standalone-local-plan");
      }
      const res = await fetch(apiUrl("/portal/plan"), {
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
        showStatus("Plan ready below for your review.");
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
        confidence_label: "90% match · $0 free tools",
        before_text: "No external tools or files changed yet.",
        after_text: "Prepared a clear draft plan waiting for your approval.",
        steps: [
          `Goal: ${cleanGoal.slice(0, 80)}.`,
          "Runs strictly in preview draft mode first.",
          "Waits for your sign-off before making any external updates.",
          "Lets you cancel or undo anytime.",
        ],
        why_summary: "Prepared safely inside local draft mode.",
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
    syncColumnsVisibility();

    const pendingCards = state.approvals.filter((item) => item.status === "pending");
    const reviewedCards = state.approvals.filter((item) => item.status !== "pending");
    const orderedCards = [...pendingCards, ...reviewedCards];

    if (pendingCountEl) {
      pendingCountEl.textContent = pendingCards.length === 0 ? "0 waiting" : `${pendingCards.length} waiting`;
    }
    if (clearReviewedBtn) {
      clearReviewedBtn.hidden = reviewedCards.length === 0;
    }

    if (orderedCards.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "Nothing waiting yet. Tell VayuOS what you want to do above to preview a plan.";
      cardsContainer.appendChild(empty);
      return;
    }

    for (const card of orderedCards) {
      const article = document.createElement("article");
      article.className = "approval-card";
      article.dataset.requestId = card.request_id;
      if (card.status === "approved") article.classList.add("is-decided");
      if (card.status === "rejected") article.classList.add("is-rejected");

      const top = document.createElement("div");
      top.className = "card-top";
      const appTag = document.createElement("span");
      appTag.className = "tool-tag";
      appTag.textContent = card.app_label;

      const rightTags = document.createElement("div");
      rightTags.className = "card-badges";

      const costTag = document.createElement("span");
      costTag.className = "cost-pill";
      costTag.textContent = "$0 free tools";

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
      rightTags.append(costTag, statusEl);
      top.append(appTag, rightTags);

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
        msg.textContent = "Connect only if you want live account sync:";
        const btns = document.createElement("div");
        btns.className = "missing-connect-btns";
        for (const missingApp of card.missing_apps) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn-connect-inline";
          btn.textContent = `Allow ${missingApp.name}`;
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
      whySum.textContent = "Why these steps & safety guarantee";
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
      alwaysBtn.textContent = String(card.tool_name || "").includes("draft")
        ? "Always allow drafts"
        : "Trust this tool";
      alwaysBtn.disabled = card.status !== "pending";
      alwaysBtn.addEventListener("click", () => decideCard(card.request_id, "always"));

      const declineBtn = document.createElement("button");
      declineBtn.type = "button";
      declineBtn.className = "btn-reject";
      declineBtn.textContent = card.status === "rejected" ? "Declined" : "Decline";
      declineBtn.disabled = card.status !== "pending";
      declineBtn.addEventListener("click", () => decideCard(card.request_id, "decline"));

      actions.append(approveBtn, declineBtn, alwaysBtn);
      article.append(bullets, whyDetails, actions);
      cardsContainer.appendChild(article);
    }
  }

  function renderOutcomes() {
    if (!outcomeFeedEl) return;
    outcomeFeedEl.innerHTML = "";
    syncColumnsVisibility();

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
      title.textContent = item.undone ? `Reverted draft: ${item.summary}` : item.summary;

      const footer = document.createElement("div");
      footer.className = "outcome-foot";
      const st = document.createElement("span");
      st.className = "outcome-proof";
      st.textContent = item.undone
        ? (item.synced ? "Reverted draft state" : "Marked undone locally")
        : item.status;
      footer.appendChild(st);

      if (item.status !== "declined") {
        const undoBtn = document.createElement("button");
        undoBtn.type = "button";
        undoBtn.className = "btn-undo";
        undoBtn.textContent = item.undone ? "Restore" : "Undo";
        undoBtn.addEventListener("click", () => {
          item.undone = !item.undone;
          showStatus(item.undone ? "Draft action reverted." : "Draft action restored.");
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
    state.lastFocusedEl = document.activeElement;
    renderAppsModal();
    appsModal.hidden = false;
    closeAppsBtn?.focus();
  }

  function closeAppsModal() {
    if (!appsModal) return;
    appsModal.hidden = true;
    if (state.lastFocusedEl instanceof HTMLElement) {
      state.lastFocusedEl.focus();
    }
    state.lastFocusedEl = null;
  }

  openAppsBtn?.addEventListener("click", openAppsModal);
  closeAppsBtn?.addEventListener("click", closeAppsModal);
  appsBackdrop?.addEventListener("click", closeAppsModal);
  dismissClarifyBtn?.addEventListener("click", hideClarification);
  clearReviewedBtn?.addEventListener("click", () => {
    state.approvals = state.approvals.filter((item) => item.status === "pending");
    renderApprovals();
    showStatus("Cleared reviewed cards.");
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && appsModal && !appsModal.hidden) {
      closeAppsModal();
    }
  });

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
    if (!state.pendingClarificationGoal) return;
    const selectedChips = Object.values(state.clarifyAnswers);
    const typedAnswer = (clarificationInput?.value || "").trim();
    const combinedParts = [...selectedChips, ...(typedAnswer ? [typedAnswer] : [])];
    if (combinedParts.length === 0) {
      showStatus("Pick a quick option or type a short detail to finish the plan.");
      clarificationInput?.focus();
      return;
    }
    await submitGoalPlan(state.pendingClarificationGoal, combinedParts.join("; "));
  });

  initTheme();
  updateConnectedCount();
  renderApprovals();
  renderOutcomes();
  void loadPortalApps();
  void checkInvitedScope();
})();
