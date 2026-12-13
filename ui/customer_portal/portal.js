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

  const appShellEl = document.getElementById("app-shell");
  const toggleSidebarBtn = document.getElementById("btn-toggle-sidebar");
  const newChatBtn = document.getElementById("btn-new-chat");
  const threadListEl = document.getElementById("thread-list");
  const activeThreadTitleEl = document.getElementById("active-thread-title");
  const sessionBadgeEl = document.getElementById("portal-session-badge");
  const themeToggleBtn = document.getElementById("btn-theme-toggle");

  const chatStageEl = document.getElementById("chat-stage");
  const threadScrollEl = document.getElementById("thread-scroll");
  const emptyHeroEl = document.getElementById("empty-hero");
  const threadMessagesEl = document.getElementById("thread-messages");
  const howToGuide = document.getElementById("how-to-guide");
  const toggleGuideBtn = document.getElementById("btn-toggle-guide");

  const goalForm = document.getElementById("goal-form");
  const goalInput = document.getElementById("goal-input");
  const fileAttachInput = document.getElementById("file-attach-input");
  const attachFileBtn = document.getElementById("btn-attach-file");
  const attachedFilesBar = document.getElementById("attached-files-bar");
  const createPlanBtn = document.getElementById("btn-create-plan");
  const starterRowEl = document.getElementById("starter-row");
  const portalStatusEl = document.getElementById("portal-status");

  const connectedAppsCountEl = document.getElementById("connected-apps-count");
  const openAppsBtn = document.getElementById("btn-open-apps");
  const inlineToolsBtn = document.getElementById("btn-inline-tools");
  const appsModal = document.getElementById("apps-modal");
  const appsModalList = document.getElementById("apps-modal-list");
  const closeAppsBtn = document.getElementById("btn-close-apps");
  const appsBackdrop = document.getElementById("apps-modal-backdrop");

  const state = {
    tenantId: "customer-workspace",
    apps: [],
    attachments: [],
    threads: [],
    activeThreadId: null,
    isPlanning: false,
    lastFocusedEl: null,
  };

  if (window.innerWidth <= 780) {
    appShellEl?.classList.add("is-sidebar-collapsed");
    toggleSidebarBtn?.setAttribute("aria-expanded", "false");
  }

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
    applyTheme(saved || (darkSchemeQuery.matches ? "dark" : "light"));

    themeToggleBtn?.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = current === "dark" ? "light" : "dark";
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch (_err) {
        // Ignore storage error.
      }
      applyTheme(next);
    });

    darkSchemeQuery.addEventListener("change", (ev) => {
      if (!getStoredTheme()) applyTheme(ev.matches ? "dark" : "light");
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

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function getConnectedApps() {
    return state.apps.filter((a) => a.connected);
  }

  function updateConnectedCount() {
    if (connectedAppsCountEl) {
      connectedAppsCountEl.textContent = state.apps.length > 0 ? String(getConnectedApps().length) : "—";
    }
  }

  function getActiveThread() {
    return state.threads.find((t) => t.id === state.activeThreadId) || null;
  }

  function ensureActiveThread(initialTitle) {
    let thread = getActiveThread();
    if (!thread) {
      thread = {
        id: `thr-${Date.now()}`,
        title: (initialTitle || "New task").slice(0, 42),
        messages: [],
      };
      state.threads.unshift(thread);
      state.activeThreadId = thread.id;
    }
    return thread;
  }

  function renderAttachments() {
    if (!attachedFilesBar) return;
    attachedFilesBar.innerHTML = "";
    if (state.attachments.length === 0) {
      attachedFilesBar.hidden = true;
      return;
    }
    attachedFilesBar.hidden = false;
    state.attachments.forEach((fileObj, idx) => {
      const chip = document.createElement("span");
      chip.className = "attached-file-chip";
      const lbl = document.createElement("span");
      lbl.textContent = `${fileObj.name} (${formatBytes(fileObj.size_bytes)})`;
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn-remove-file";
      removeBtn.setAttribute("aria-label", `Remove ${fileObj.name}`);
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", () => {
        state.attachments.splice(idx, 1);
        renderAttachments();
      });
      chip.append(lbl, removeBtn);
      attachedFilesBar.appendChild(chip);
    });
  }

  function readFileAsBase64(file) {
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => {
        const result = typeof reader.result === "string" ? reader.result : "";
        const commaIdx = result.indexOf(",");
        resolve(commaIdx >= 0 ? result.slice(commaIdx + 1) : "");
      };
      reader.onerror = () => resolve("");
      reader.readAsDataURL(file);
    });
  }

  async function addAttachedFiles(fileList) {
    const incoming = Array.from(fileList || []).slice(0, 5 - state.attachments.length);
    for (const f of incoming) {
      let preview = "";
      let contentBase64 = "";
      const isPdf = f.type === "application/pdf" || /\.pdf$/i.test(f.name);
      const textLike =
        f.type.startsWith("text/") ||
        /\.(txt|md|csv|json|py|js|ts|html|css)$/i.test(f.name);
      if (isPdf && f.size <= 11_000_000) {
        contentBase64 = await readFileAsBase64(f);
      } else if (textLike && f.size <= 512_000) {
        try {
          preview = (await f.text()).slice(0, 12000);
        } catch (_err) {
          preview = "";
        }
      }
      state.attachments.push({
        name: f.name,
        mime_type: f.type || "application/octet-stream",
        size_bytes: f.size || 0,
        text_preview: preview,
        content_base64: contentBase64,
      });
    }
    renderAttachments();
    if (incoming.length > 0) {
      showStatus(`Attached ${incoming.map((x) => x.name).join(", ")}. Ask a question or press Enter.`);
    }
  }

  function appendInlineFormatted(parent, lineText) {
    const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
    let lastIdx = 0;
    let match = tokenRe.exec(lineText);
    while (match !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(lineText.slice(lastIdx, match.index)));
      }
      const tok = match[0];
      if (tok.startsWith("**") && tok.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = tok.slice(2, -2);
        parent.appendChild(strong);
      } else if (tok.startsWith("`") && tok.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = tok.slice(1, -1);
        parent.appendChild(code);
      } else if (tok.startsWith("*") && tok.endsWith("*")) {
        const em = document.createElement("em");
        em.textContent = tok.slice(1, -1);
        parent.appendChild(em);
      }
      lastIdx = tokenRe.lastIndex;
      match = tokenRe.exec(lineText);
    }
    if (lastIdx < lineText.length) {
      parent.appendChild(document.createTextNode(lineText.slice(lastIdx)));
    }
  }

  function renderMarkdownInto(container, markdown) {
    const lines = String(markdown || "").split(/\r?\n/);
    let inCode = false;
    let codeBuf = [];
    let listEl = null;

    function flushList() {
      if (listEl) {
        container.appendChild(listEl);
        listEl = null;
      }
    }

    for (const rawLine of lines) {
      if (rawLine.trim().startsWith("```")) {
        flushList();
        if (!inCode) {
          inCode = true;
          codeBuf = [];
        } else {
          const pre = document.createElement("pre");
          pre.className = "md-code-block";
          const code = document.createElement("code");
          code.textContent = codeBuf.join("\n");
          pre.appendChild(code);
          container.appendChild(pre);
          inCode = false;
          codeBuf = [];
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(rawLine);
        continue;
      }

      const line = rawLine.trim();
      if (!line) {
        flushList();
        continue;
      }
      if (line === "---") {
        flushList();
        container.appendChild(document.createElement("hr"));
        continue;
      }
      const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
      if (headingMatch) {
        flushList();
        const level = headingMatch[1].length;
        const h = document.createElement(level === 1 ? "h2" : "h3");
        h.className = "md-heading";
        appendInlineFormatted(h, headingMatch[2]);
        container.appendChild(h);
        continue;
      }
      if (line.startsWith("- ") || line.startsWith("* ")) {
        if (!listEl) {
          listEl = document.createElement("ul");
          listEl.className = "md-list";
        }
        const li = document.createElement("li");
        appendInlineFormatted(li, line.slice(2));
        listEl.appendChild(li);
        continue;
      }
      flushList();
      const p = document.createElement("p");
      appendInlineFormatted(p, line);
      container.appendChild(p);
    }
    flushList();
  }

  function renderThreadList() {
    if (!threadListEl) return;
    threadListEl.innerHTML = "";
    if (state.threads.length === 0) {
      const empty = document.createElement("li");
      empty.className = "sidebar-empty";
      empty.textContent = "No tasks yet";
      threadListEl.appendChild(empty);
      return;
    }
    for (const thread of state.threads) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `thread-item-btn${thread.id === state.activeThreadId ? " is-active" : ""}`;
      btn.textContent = thread.title;
      btn.addEventListener("click", () => {
        state.activeThreadId = thread.id;
        showStatus("");
        renderConversation();
        renderThreadList();
      });
      li.appendChild(btn);
      threadListEl.appendChild(li);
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
          body: JSON.stringify({ app_id: appId, connected: shouldConnect }),
        });
        if (res.ok) {
          const data = await res.json();
          if (Array.isArray(data.apps)) state.apps = data.apps;
        }
      } catch (_err) {
        state.apps = state.apps.map((app) =>
          app.id === appId ? { ...app, connected: shouldConnect } : app
        );
      }
    }

    const nowConnectedIds = new Set(getConnectedApps().map((a) => a.id));
    for (const thread of state.threads) {
      for (const msg of thread.messages) {
        if (msg.card && Array.isArray(msg.card.missing_apps)) {
          msg.card.missing_apps = msg.card.missing_apps.filter((m) => !nowConnectedIds.has(m.id));
        }
      }
    }
    updateConnectedCount();
    renderAppsModal();
    renderConversation();
    showStatus(shouldConnect ? "Connected with draft-only permissions." : "Disconnected.");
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
        if (Array.isArray(data.apps)) state.apps = data.apps;
      }
    } catch (_err) {
      // Keeps count `—` when server is unreachable.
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
          sessionBadgeEl.textContent = data.profiles[0].name;
        }
      }
    } catch (_err) {
      // Keeps clean default badge.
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
      if (res.ok || res.status === 409) card.registered = true;
    } catch (_err) {
      // Offline preview fallback.
    }
  }

  async function decideCard(card, decisionMode) {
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
    card.synced = syncedRemote;
    card.undone = false;

    if (approved && !STANDALONE_FILE_MODE) {
      card.executing = true;
      renderConversation();
      try {
        const execRes = await fetch(apiUrl("/portal/execute"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            request_id: card.request_id,
            goal: card.raw_goal || card.title,
            tool_name: card.tool_name,
            attachments: card.attachments_snapshot || [],
          }),
        });
        if (execRes.ok) {
          const execData = await execRes.json();
          card.deliverable = execData;
        }
      } catch (_err) {
        // Offline / preview deliverable optional.
      } finally {
        card.executing = false;
      }
    }

    showStatus(approved ? "Approved and generated output below. Click Undo anytime." : "Declined.");
    renderConversation();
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
        toggleBtn.className = "icon-action-btn";
        toggleBtn.textContent = "Auto-ready ($0)";
        toggleBtn.disabled = true;
      } else {
        toggleBtn.className = app.connected ? "icon-action-btn" : "btn-approve";
        toggleBtn.textContent = app.connected ? "Disconnect" : "Allow ($0)";
        toggleBtn.addEventListener("click", () => {
          void toggleAppConnection(app.id, !app.connected);
        });
      }

      row.append(info, toggleBtn);
      appsModalList.appendChild(row);
    }
  }

  function renderConversation() {
    const thread = getActiveThread();
    const hasMessages = Boolean(thread && thread.messages.length > 0);
    if (chatStageEl) chatStageEl.dataset.hasThread = hasMessages ? "true" : "false";
    if (emptyHeroEl) emptyHeroEl.hidden = hasMessages;
    if (starterRowEl) starterRowEl.hidden = hasMessages;
    if (activeThreadTitleEl) {
      activeThreadTitleEl.textContent = thread ? thread.title : "New task";
    }
    if (!threadMessagesEl) return;

    threadMessagesEl.innerHTML = "";
    threadMessagesEl.hidden = !hasMessages;
    if (!thread) return;

    for (const msg of thread.messages) {
      if (msg.role === "user") {
        const wrap = document.createElement("div");
        wrap.className = "msg-user-wrap";
        if (msg.attachments && msg.attachments.length > 0) {
          const filesDiv = document.createElement("div");
          filesDiv.className = "msg-user-files";
          for (const f of msg.attachments) {
            const chip = document.createElement("span");
            chip.className = "attached-file-chip";
            chip.textContent = `${f.name} (${formatBytes(f.size_bytes)})`;
            filesDiv.appendChild(chip);
          }
          wrap.appendChild(filesDiv);
        }
        const bubble = document.createElement("div");
        bubble.className = "msg-user-bubble";
        bubble.textContent = msg.text;
        wrap.appendChild(bubble);
        threadMessagesEl.appendChild(wrap);
        continue;
      }

      const turn = document.createElement("div");
      turn.className = "msg-assistant-turn";

      if (msg.prose) {
        const p = document.createElement("p");
        p.className = "assistant-prose";
        p.textContent = msg.prose;
        turn.appendChild(p);
      }

      if (msg.answer) {
        const ans = msg.answer;
        const ansBox = document.createElement("div");
        ansBox.className = "md-body";
        renderMarkdownInto(ansBox, ans.markdown);
        turn.appendChild(ansBox);

        if (Array.isArray(ans.follow_up_prompts) && ans.follow_up_prompts.length > 0) {
          const fRow = document.createElement("div");
          fRow.className = "followup-row";
          for (const promptText of ans.follow_up_prompts) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "clarify-chip";
            btn.textContent = promptText;
            btn.addEventListener("click", () => {
              void submitGoalPlan(promptText, "", msg.attachments_snapshot || []);
            });
            fRow.appendChild(btn);
          }
          turn.appendChild(fRow);
        }
      }

      if (msg.clarification) {
        const c = msg.clarification;
        const box = document.createElement("div");
        box.className = "clarify-card";

        c.questions.forEach((q, idx) => {
          const qKey = q.id || `q-${idx}`;
          const block = document.createElement("div");
          block.className = "clarify-q-block";
          const lbl = document.createElement("p");
          lbl.textContent = q.question;
          block.appendChild(lbl);

          const chips = document.createElement("div");
          chips.className = "clarify-chips";
          for (const ans of q.quick_answers || []) {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.className = `clarify-chip${c.selected[qKey] === ans ? " is-selected" : ""}`;
            chip.textContent = ans;
            chip.setAttribute("aria-pressed", String(c.selected[qKey] === ans));
            chip.disabled = Boolean(c.resolved);
            chip.addEventListener("click", () => {
              if (c.resolved) return;
              if (c.selected[qKey] === ans) {
                delete c.selected[qKey];
              } else {
                c.selected[qKey] = ans;
              }
              renderConversation();
            });
            chips.appendChild(chip);
          }
          block.appendChild(chips);
          box.appendChild(block);
        });

        if (!c.resolved) {
          const row = document.createElement("div");
          row.className = "clarify-inline-row";
          const customInput = document.createElement("input");
          customInput.type = "text";
          customInput.className = "clarify-input";
          customInput.placeholder = "Add any custom details (optional)...";
          customInput.value = c.customText || "";
          customInput.addEventListener("input", () => {
            c.customText = customInput.value;
          });

          const finishBtn = document.createElement("button");
          finishBtn.type = "button";
          finishBtn.className = "btn-finish-clarify";
          finishBtn.textContent = "Continue";
          finishBtn.addEventListener("click", () => {
            const chosen = Object.values(c.selected);
            const extra = (customInput.value || "").trim();
            const combined = [...chosen, ...(extra ? [extra] : [])];
            if (combined.length === 0) {
              showStatus("Pick an option or type a quick answer first.");
              customInput.focus();
              return;
            }
            c.resolved = true;
            void submitGoalPlan(c.originalGoal, combined.join("; "), c.attachments || [], true);
          });
          row.append(customInput, finishBtn);
          box.appendChild(row);
        }
        turn.appendChild(box);
      }

      if (msg.card) {
        const card = msg.card;
        const article = document.createElement("article");
        article.className = "artifact-card";
        if (card.status === "approved") article.classList.add("is-decided");
        if (card.status === "rejected") article.classList.add("is-rejected");

        const head = document.createElement("div");
        head.className = "artifact-head";
        const appTag = document.createElement("span");
        appTag.className = "tool-tag";
        appTag.textContent = `${card.app_label} · $0 free tools`;

        const statusEl = document.createElement("span");
        statusEl.className = "risk-tag";
        if (card.status === "approved") {
          statusEl.classList.add("is-approved");
          statusEl.textContent = card.undone ? "UNDONE" : "APPROVED";
        } else if (card.status === "rejected") {
          statusEl.classList.add("is-rejected");
          statusEl.textContent = "DECLINED";
        } else {
          statusEl.textContent = "READY TO REVIEW";
        }
        head.append(appTag, statusEl);

        const titleEl = document.createElement("h3");
        titleEl.className = "artifact-title";
        titleEl.textContent = card.title;

        const diff = document.createElement("div");
        diff.className = "decision-diff";
        const beforeBox = document.createElement("div");
        beforeBox.innerHTML = '<span class="diff-label">Before</span>';
        const beforeP = document.createElement("p");
        beforeP.textContent = card.before_text;
        beforeBox.appendChild(beforeP);

        const afterBox = document.createElement("div");
        afterBox.innerHTML = '<span class="diff-label">Planned Change</span>';
        const afterP = document.createElement("p");
        afterP.textContent = card.undone ? `Reverted draft: ${card.after_text}` : card.after_text;
        afterBox.appendChild(afterP);
        diff.append(beforeBox, afterBox);

        article.append(head, titleEl, diff);

        if (Array.isArray(card.missing_apps) && card.missing_apps.length > 0 && card.status === "pending") {
          const banner = document.createElement("div");
          banner.className = "missing-apps-banner";
          const msgSpan = document.createElement("span");
          msgSpan.textContent = "Allow live account sync only if needed:";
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
          banner.append(msgSpan, btns);
          article.appendChild(banner);
        }

        const details = document.createElement("details");
        details.className = "artifact-steps";
        details.open = Boolean(card.stepsOpen);
        details.addEventListener("toggle", () => {
          card.stepsOpen = details.open;
        });
        const summary = document.createElement("summary");
        summary.textContent = `Steps & safety guarantee (${(card.steps || []).length} steps)`;
        const ul = document.createElement("ol");
        ul.className = "ste-bullets";
        for (const s of (card.steps || []).slice(0, 5)) {
          const li = document.createElement("li");
          li.textContent = s;
          ul.appendChild(li);
        }
        const whyP = document.createElement("p");
        whyP.className = "artifact-why-note";
        whyP.textContent = `${card.why_summary} ${card.undo_note}.`;
        details.append(summary, ul, whyP);
        article.appendChild(details);

        const actions = document.createElement("div");
        actions.className = "card-actions";
        if (card.status === "pending") {
          const approveBtn = document.createElement("button");
          approveBtn.type = "button";
          approveBtn.className = "btn-approve";
          approveBtn.textContent = "Approve & Run";
          approveBtn.addEventListener("click", () => void decideCard(card, "once"));

          const declineBtn = document.createElement("button");
          declineBtn.type = "button";
          declineBtn.className = "btn-reject";
          declineBtn.textContent = "Decline";
          declineBtn.addEventListener("click", () => void decideCard(card, "decline"));

          const alwaysBtn = document.createElement("button");
          alwaysBtn.type = "button";
          alwaysBtn.className = "btn-always";
          alwaysBtn.textContent = "Always allow drafts";
          alwaysBtn.addEventListener("click", () => void decideCard(card, "always"));

          actions.append(approveBtn, declineBtn, alwaysBtn);
        } else if (card.status === "approved") {
          if (card.deliverable && !card.undone) {
            const outBox = document.createElement("div");
            outBox.className = "deliverable-box";
            const outHead = document.createElement("div");
            outHead.className = "deliverable-head";
            const outTitle = document.createElement("strong");
            outTitle.textContent = card.deliverable.title || "Generated Output";
            outHead.appendChild(outTitle);
            outBox.appendChild(outHead);
            const mdDiv = document.createElement("div");
            mdDiv.className = "md-body";
            renderMarkdownInto(mdDiv, card.deliverable.output_markdown || "");
            outBox.appendChild(mdDiv);
            article.appendChild(outBox);
          }
          const undoBtn = document.createElement("button");
          undoBtn.type = "button";
          undoBtn.className = "btn-undo";
          undoBtn.textContent = card.undone ? "Restore" : "Undo";
          undoBtn.addEventListener("click", () => {
            card.undone = !card.undone;
            showStatus(card.undone ? "Draft action reverted." : "Draft action restored.");
            renderConversation();
          });
          actions.appendChild(undoBtn);
        }
        article.appendChild(actions);
        turn.appendChild(article);
      }

      threadMessagesEl.appendChild(turn);
    }

    if (threadScrollEl) {
      threadScrollEl.scrollTop = threadScrollEl.scrollHeight;
    }
  }

  async function submitGoalPlan(
    goalText,
    clarificationText = "",
    attachmentsOverride = null,
    fromClarification = false
  ) {
    const cleanGoal = goalText.trim();
    const activeAttachments =
      attachmentsOverride !== null ? attachmentsOverride : state.attachments.map((a) => ({ ...a }));
    if ((!cleanGoal && activeAttachments.length === 0) || state.isPlanning) {
      if (!state.isPlanning) {
        showStatus("Write a message or attach a file first.");
        goalInput?.focus();
      }
      return;
    }

    const displayUserText = fromClarification
      ? clarificationText
      : cleanGoal || `Attached ${activeAttachments.map((a) => a.name).join(", ")}`;
    const thread = ensureActiveThread(displayUserText);

    thread.messages.push({
      role: "user",
      text: displayUserText,
      attachments: fromClarification ? [] : activeAttachments,
    });
    if (!fromClarification) {
      if (goalInput) {
        goalInput.value = "";
        goalInput.style.height = "auto";
      }
      state.attachments = [];
      renderAttachments();
    }
    renderThreadList();
    renderConversation();

    showStatus("");
    state.isPlanning = true;
    if (createPlanBtn) createPlanBtn.disabled = true;

    try {
      let data;
      if (STANDALONE_FILE_MODE) {
        const goalWords = cleanGoal.split(/\s+/).filter(Boolean);
        const broad =
          /\b(website|app|project|agent|doc|file)\b/i.test(cleanGoal) &&
          goalWords.length <= 6 &&
          !/\b(with|for|and|without|before)\b/i.test(cleanGoal);
        if ((goalWords.length < 4 || broad || (activeAttachments.length > 0 && goalWords.length < 5)) && !clarificationText) {
          data = {
            status: "needs_clarification",
            message:
              activeAttachments.length > 0
                ? `Got ${activeAttachments.map((a) => a.name).join(", ")} — what would you like me to do with it?`
                : "Before I build that, tell me a couple of specifics so it matches what you want.",
            clarifying_questions: [
              {
                id: "scope",
                question:
                  activeAttachments.length > 0
                    ? `What should VayuOS create from ${activeAttachments[0].name}?`
                    : "What type of project or outcome do you want?",
                quick_answers:
                  activeAttachments.length > 0
                    ? [
                        "Summarize key points & action items",
                        "Analyze rows & flag issues",
                        "Draft a clean report or reply",
                      ]
                    : [
                        "Personal portfolio or landing page",
                        "Interactive tracker or data dashboard",
                        "Python automation script or API tool",
                      ],
              },
              {
                id: "delivery",
                question: "How should we handle changes first?",
                quick_answers: [
                  "Create a private draft for my review first",
                  "Read & summarize only without editing anything",
                ],
              },
            ],
          };
        } else {
          const suffix = String(Date.now()).slice(-4);
          const attNames = activeAttachments.map((a) => a.name);
          const effectiveTitle = (cleanGoal || `Work on ${attNames.join(", ")}`).slice(0, 72);
          data = {
            status: "ready",
            message: "Here is a safe step-by-step plan ready for your review.",
            card: {
              request_id: `plan-${suffix}`,
              workflow_id: `wf-${suffix}`,
              tool_name: "workspace.prepare_plan",
              app_label: attNames.length > 0 ? "File Sandbox" : "Project Sandbox",
              title: effectiveTitle,
              before_text: "No external files or accounts touched yet.",
              after_text: "Prepared a private draft preview ready for your sign-off.",
              steps: [
                `Clarified goal: ${effectiveTitle}.`,
                ...(attNames.length > 0 ? [`Reads attached file(s): ${attNames.join(", ")}.`] : []),
                "Uses $0 built-in open tools automatically.",
                "Waits for your approval before finalizing changes.",
              ],
              why_summary: "Runs in preview mode first.",
              undo_note: "Cancel or undo anytime",
              attachments_used: attNames,
              missing_apps: [],
            },
          };
        }
      } else {
        const res = await fetch(apiUrl("/portal/plan"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            goal: cleanGoal,
            clarification: clarificationText || null,
            selected_app_ids: getConnectedApps().map((a) => a.id),
            attachments: activeAttachments,
          }),
        });
        if (!res.ok) throw new Error("Unable to prepare plan.");
        data = await res.json();
      }

      if (data.status === "direct_answer" && data.answer) {
        thread.messages.push({
          role: "assistant",
          answer: data.answer,
          attachments_snapshot: activeAttachments,
        });
      } else if (data.status === "needs_clarification") {
        thread.messages.push({
          role: "assistant",
          prose: data.message,
          clarification: {
            questions: data.clarifying_questions || [],
            selected: {},
            customText: "",
            originalGoal: cleanGoal,
            attachments: activeAttachments,
            resolved: false,
          },
        });
      } else if (data.card) {
        const card = {
          ...data.card,
          raw_goal: cleanGoal,
          attachments_snapshot: activeAttachments,
          status: "pending",
          registered: false,
          undone: false,
          stepsOpen: false,
        };
        await ensureRegistered(card);
        thread.messages.push({
          role: "assistant",
          prose: "I’ve prepared a preview plan using free built-in tools. Review the changes below whenever you’re ready.",
          card,
        });
      }
      renderConversation();
    } catch (_err) {
      thread.messages.push({
        role: "assistant",
        prose: "Something went wrong preparing that plan. Try again or add a short detail.",
      });
      renderConversation();
    } finally {
      state.isPlanning = false;
      if (createPlanBtn) createPlanBtn.disabled = false;
    }
  }

  toggleSidebarBtn?.addEventListener("click", () => {
    const collapsed = appShellEl?.classList.toggle("is-sidebar-collapsed");
    toggleSidebarBtn.setAttribute("aria-expanded", String(!collapsed));
  });

  newChatBtn?.addEventListener("click", () => {
    state.activeThreadId = null;
    state.attachments = [];
    renderAttachments();
    showStatus("");
    renderThreadList();
    renderConversation();
    goalInput?.focus();
  });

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
    if (state.lastFocusedEl instanceof HTMLElement) state.lastFocusedEl.focus();
    state.lastFocusedEl = null;
  }

  openAppsBtn?.addEventListener("click", openAppsModal);
  inlineToolsBtn?.addEventListener("click", openAppsModal);
  closeAppsBtn?.addEventListener("click", closeAppsModal);
  appsBackdrop?.addEventListener("click", closeAppsModal);

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && appsModal && !appsModal.hidden) {
      closeAppsModal();
    }
  });

  attachFileBtn?.addEventListener("click", () => fileAttachInput?.click());
  fileAttachInput?.addEventListener("change", () => {
    if (fileAttachInput.files && fileAttachInput.files.length > 0) {
      void addAttachedFiles(fileAttachInput.files);
      fileAttachInput.value = "";
    }
  });

  goalForm?.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    goalForm.classList.add("is-dragover");
  });
  goalForm?.addEventListener("dragleave", () => {
    goalForm.classList.remove("is-dragover");
  });
  goalForm?.addEventListener("drop", (ev) => {
    ev.preventDefault();
    goalForm.classList.remove("is-dragover");
    if (ev.dataTransfer?.files && ev.dataTransfer.files.length > 0) {
      void addAttachedFiles(ev.dataTransfer.files);
    }
  });

  goalInput?.addEventListener("input", () => {
    goalInput.style.height = "auto";
    goalInput.style.height = `${Math.min(goalInput.scrollHeight, 180)}px`;
  });

  goalInput?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      void submitGoalPlan(goalInput.value);
    }
  });

  for (const chip of document.querySelectorAll(".starter-chip")) {
    chip.addEventListener("click", () => {
      if (!goalInput) return;
      goalInput.value = chip.dataset.prompt || "";
      goalInput.focus();
    });
  }

  goalForm?.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!goalInput) return;
    void submitGoalPlan(goalInput.value);
  });

  initTheme();
  updateConnectedCount();
  renderThreadList();
  renderConversation();
  void loadPortalApps();
  void checkInvitedScope();
})();
