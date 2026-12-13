(() => {
  "use strict";

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const shellEl = document.getElementById("ws-shell");
  const tabStripEl = document.getElementById("tab-strip");
  const railTabListEl = document.getElementById("rail-tab-list");
  const surfaceFrameEl = document.getElementById("surface-frame");
  const activeTabTitleEl = document.getElementById("active-tab-title");
  const activeTabScopesEl = document.getElementById("active-tab-scopes");
  const activeTabStatusEl = document.getElementById("active-tab-status");
  const activeSurfaceBadgeEl = document.getElementById("active-surface-badge");
  const cmdBackdropEl = document.getElementById("cmd-backdrop");
  const cmdInputEl = document.getElementById("cmd-input");
  const cmdListEl = document.getElementById("cmd-list");

  const sessionSelectEl = document.getElementById("session-select");
  const activeSessionBadgeEl = document.getElementById("active-session-badge");
  const modelSelectEl = document.getElementById("model-select");
  const osToggleBtn = document.getElementById("btn-os-toggle");
  const wsThemeBtn = document.getElementById("btn-ws-theme-toggle");
  const THEME_STORAGE_KEY = "vayu-theme";

  function applyWorkspaceTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    if (wsThemeBtn) {
      const isDark = resolved === "dark";
      wsThemeBtn.textContent = isDark ? "Light" : "Dark";
      wsThemeBtn.setAttribute("aria-pressed", String(isDark));
      wsThemeBtn.setAttribute("aria-label", isDark ? "Switch to light theme" : "Switch to dark theme");
    }
    try {
      const iframeDoc = surfaceFrameEl?.contentDocument;
      if (iframeDoc?.documentElement) {
        iframeDoc.documentElement.setAttribute("data-theme", resolved);
      }
    } catch (_err) {
      // Cross-origin frame guard.
    }
  }

  (() => {
    let saved = null;
    try {
      const v = window.localStorage.getItem(THEME_STORAGE_KEY);
      saved = v === "dark" || v === "light" ? v : null;
    } catch (_err) {
      saved = null;
    }
    const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    applyWorkspaceTheme(saved || (sysDark ? "dark" : "light"));

    wsThemeBtn?.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = cur === "dark" ? "light" : "dark";
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch (_err) {
        // Ignore storage error.
      }
      applyWorkspaceTheme(next);
    });
  })();
  const sideDrawerEl = document.getElementById("ws-side-drawer");
  const sideModelLabelEl = document.getElementById("side-model-label");
  const sideFormEl = document.getElementById("side-form");
  const sideInputEl = document.getElementById("side-input");
  const sideLogEl = document.getElementById("side-log");

  const panes = {
    surface: surfaceFrameEl,
    files: document.getElementById("pane-files"),
    reviews: document.getElementById("pane-reviews"),
    terminal: document.getElementById("pane-terminal"),
    browser: document.getElementById("pane-browser"),
    mcps: document.getElementById("pane-mcps"),
    tech: document.getElementById("pane-tech"),
  };

  const SURFACE_URLS = { portal: "/portal", console: "/admin", landing: "/" };
  let tabCounter = 2;
  let activeTabId = "tab-1";
  let activeView = "portal";
  let activeMode = "surface";
  let osMode = "windows";
  let activeModel = "antigravity-fast";
  let activeSessionId = "sess-win11-local";
  let activeFilePath = null;

  const tabs = [
    {
      id: "tab-1",
      title: "Assistant · Open Canvas",
      view: "portal",
      scopes: "Draft Mode (Optional)",
      status: "sess-win11-local",
    },
    {
      id: "tab-2",
      title: "Operations · OPE & Wiki",
      view: "console",
      scopes: "Langfuse, Radar, Wiki",
      status: "0.92 / 50 gated",
    },
  ];

  const commands = [
    { id: "new-tab", label: "New Coworker Task Tab", shortcut: "Ctrl+T", run: () => createNewTab() },
    { id: "view-portal", label: "Surface: Team Assistant (/portal)", shortcut: "Ctrl+1", run: () => showSurface("portal") },
    { id: "view-console", label: "Surface: Operations Console (/admin)", shortcut: "Ctrl+2", run: () => showSurface("console") },
    { id: "view-landing", label: "Surface: Overview (/)", shortcut: "Ctrl+3", run: () => showSurface("landing") },
    { id: "mode-files", label: "Workbench: Open File & LSP", shortcut: "Ctrl+I", run: () => switchMode("files") },
    { id: "mode-reviews", label: "Workbench: Reviews & Staged Diffs", shortcut: "DIFF", run: () => switchMode("reviews") },
    { id: "mode-terminal", label: "Workbench: Terminal Sandbox", shortcut: "Ctrl+`", run: () => switchMode("terminal") },
    { id: "mode-browser", label: "Workbench: Built-in Browser", shortcut: "WEB", run: () => switchMode("browser") },
    { id: "mode-mcps", label: "Workbench: Plugins & MCP Auth", shortcut: "MCP", run: () => switchMode("mcps") },
    { id: "mode-tech", label: "Workbench: 7-Plane Technology Stack", shortcut: "7P", run: () => switchMode("tech") },
    { id: "toggle-side", label: "Toggle Side Assistant", shortcut: "Ctrl+L", run: () => toggleSideDrawer() },
    { id: "toggle-rail", label: "Toggle Activity Rail", shortcut: "Ctrl+B", run: () => toggleRail() },
    { id: "toggle-os", label: "Toggle Windows Ctrl / macOS Cmd Keymap", shortcut: "OS", run: () => toggleOsMode() },
    { id: "close-tab", label: "Close Active Task Tab", shortcut: "Ctrl+W", run: () => closeTab(activeTabId) },
  ];

  function toggleRail() {
    shellEl?.classList.toggle("is-rail-collapsed");
  }

  function toggleSideDrawer() {
    if (!sideDrawerEl) return;
    sideDrawerEl.hidden = !sideDrawerEl.hidden;
  }

  function toggleOsMode() {
    osMode = osMode === "windows" ? "macos" : "windows";
    if (osToggleBtn) osToggleBtn.textContent = osMode === "macos" ? "OS: macOS" : "OS: Win";
    document.querySelectorAll(".kbd-shortcut").forEach((el) => {
      const next = el.getAttribute(osMode === "macos" ? "data-mac" : "data-win");
      if (next) el.textContent = next;
    });
  }

  function switchMode(mode) {
    if (!panes[mode]) return;
    activeMode = mode;
    Object.entries(panes).forEach(([name, el]) => {
      if (el) el.hidden = name !== mode;
    });
    if (activeSurfaceBadgeEl) {
      activeSurfaceBadgeEl.textContent = `MODE: ${mode.toUpperCase()}`;
    }
    document.querySelectorAll(".rail-item[data-mode]").forEach((btn) => {
      const m = btn.getAttribute("data-mode");
      const v = btn.getAttribute("data-view");
      const isMatch = mode === "surface" ? m === "surface" && v === activeView : m === mode;
      btn.classList.toggle("is-active", isMatch);
    });
    if (mode === "files") void loadWorkspaceFiles();
    if (mode === "reviews") void loadReviews();
    if (mode === "mcps" || mode === "tech") void loadWorkspaceState();
  }

  function showSurface(view) {
    if (!SURFACE_URLS[view]) return;
    activeView = view;
    const current = tabs.find((t) => t.id === activeTabId);
    if (current) current.view = view;
    surfaceFrameEl?.setAttribute("src", `${SURFACE_URLS[view]}?embed=1`);
    switchMode("surface");
    if (activeSurfaceBadgeEl) {
      activeSurfaceBadgeEl.textContent = `SURFACE: ${view.toUpperCase()}`;
    }
  }

  function selectTab(tabId) {
    const found = tabs.find((t) => t.id === tabId);
    if (!found) return;
    activeTabId = found.id;
    if (activeTabTitleEl) activeTabTitleEl.textContent = found.title;
    if (activeTabScopesEl) activeTabScopesEl.textContent = `apps: ${found.scopes}`;
    if (activeTabStatusEl) activeTabStatusEl.textContent = `session: ${activeSessionId}`;
    showSurface(found.view);
    renderTabs();
  }

  function createNewTab() {
    tabCounter += 1;
    const id = `tab-${tabCounter}`;
    tabs.push({
      id,
      title: `Task #${tabCounter}`,
      view: "portal",
      scopes: "optional-apps",
      status: activeSessionId,
    });
    selectTab(id);
  }

  function closeTab(tabId) {
    if (tabs.length <= 1) return;
    const idx = tabs.findIndex((t) => t.id === tabId);
    if (idx === -1) return;
    tabs.splice(idx, 1);
    const fallback = tabs[Math.max(0, idx - 1)];
    if (fallback) selectTab(fallback.id);
  }

  function renderTabs() {
    if (tabStripEl) {
      tabStripEl.innerHTML = "";
      tabs.forEach((tab) => {
        const el = document.createElement("div");
        el.className = `ws-tab${tab.id === activeTabId ? " is-active" : ""}`;
        el.setAttribute("role", "tab");
        el.setAttribute("aria-selected", String(tab.id === activeTabId));
        el.textContent = tab.title;
        el.addEventListener("click", () => selectTab(tab.id));
        if (tabs.length > 1) {
          const closeBtn = document.createElement("button");
          closeBtn.type = "button";
          closeBtn.className = "ws-tab-close";
          closeBtn.textContent = "x";
          closeBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            closeTab(tab.id);
          });
          el.appendChild(closeBtn);
        }
        tabStripEl.appendChild(el);
      });
    }
    if (railTabListEl) {
      railTabListEl.innerHTML = "";
      tabs.forEach((tab) => {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `rail-tab-btn${tab.id === activeTabId ? " is-active" : ""}`;
        btn.textContent = tab.title;
        btn.addEventListener("click", () => selectTab(tab.id));
        li.appendChild(btn);
        railTabListEl.appendChild(li);
      });
    }
  }

  async function loadWorkspaceState() {
    try {
      const res = await fetch("/workspace/state");
      if (!res.ok) return;
      const data = await res.json();

      if (sessionSelectEl && Array.isArray(data.sessions)) {
        sessionSelectEl.innerHTML = data.sessions
          .map((s) => `<option value="${s.session_id}">${s.target} (${s.status})</option>`)
          .join("");
        sessionSelectEl.value = activeSessionId;
      }

      if (modelSelectEl && Array.isArray(data.models)) {
        modelSelectEl.innerHTML = data.models
          .map((m) => `<option value="${m.alias}">${m.alias} · ${m.model}</option>`)
          .join("");
        modelSelectEl.value = activeModel;
      }

      renderMcps(data.mcps || []);
      renderTechStack(data.technology || []);
    } catch (_err) {
      // Static fallback when opened without server.
    }
  }

  function renderMcps(mcps) {
    const grid = document.getElementById("wb-mcp-grid");
    if (!grid) return;
    grid.innerHTML = "";
    mcps.forEach((m) => {
      const card = document.createElement("div");
      card.className = "wb-card";
      const statusText = m.authenticated
        ? `Connected (${m.account_label || "verified"})`
        : "Sign-in required";
      card.innerHTML = `
        <div class="wb-card-top">
          <strong>${m.name}</strong>
          <span class="mono-mini">${m.authenticated ? "ACTIVE" : "NEEDS AUTH"}</span>
        </div>
        <p class="wb-sub">${m.category} · ${statusText}</p>
        <p class="wb-sub">Tools: ${(m.tools || []).join(", ")}</p>
      `;

      const controls = document.createElement("div");
      controls.className = "wb-card-actions";
      controls.style.display = "flex";
      controls.style.gap = "8px";
      controls.style.flexWrap = "wrap";

      const scopeSel = document.createElement("select");
      scopeSel.className = "topbar-select";
      scopeSel.innerHTML = `
        <option value="read_only"${m.access_level === "read_only" ? " selected" : ""}>Read-Only</option>
        <option value="action_scoped"${m.access_level === "action_scoped" ? " selected" : ""}>Can Act (Scoped)</option>
      `;
      scopeSel.addEventListener("change", async () => {
        const res = await fetch("/workspace/mcps/auth", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mcp_id: m.mcp_id,
            action: "set_scope",
            access_level: scopeSel.value,
          }),
        });
        if (res.ok) {
          const out = await res.json();
          renderMcps(out.mcps || []);
        }
      });

      const acctInput = document.createElement("input");
      acctInput.type = "text";
      acctInput.className = "term-input";
      acctInput.style.minWidth = "130px";
      acctInput.placeholder = "team account / token label";
      acctInput.value = m.account_label || `${m.mcp_id}@org.co`;

      const authBtn = document.createElement("button");
      authBtn.type = "button";
      authBtn.className = "btn-ws-primary";
      authBtn.textContent = m.authenticated ? "Disconnect" : "Authenticate & Enable";
      authBtn.addEventListener("click", async () => {
        const res = await fetch("/workspace/mcps/auth", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mcp_id: m.mcp_id,
            action: m.authenticated ? "disconnect" : "connect",
            access_level: scopeSel.value,
            account_label: acctInput.value.trim() || `${m.mcp_id}-oauth-user`,
          }),
        });
        if (res.ok) {
          const out = await res.json();
          renderMcps(out.mcps || []);
        }
      });

      controls.append(scopeSel, acctInput, authBtn);
      card.appendChild(controls);
      grid.appendChild(card);
    });
  }

  function renderTechStack(items) {
    const grid = document.getElementById("wb-tech-grid");
    if (!grid) return;
    grid.innerHTML = items
      .map(
        (t) => `
        <div class="wb-card">
          <div class="wb-card-top">
            <strong>${t.plane} · ${t.name}</strong>
            <span class="mono-mini">${t.module}</span>
          </div>
          <p class="wb-sub">${t.spec}</p>
        </div>
      `,
      )
      .join("");
  }

  async function loadWorkspaceFiles() {
    const listEl = document.getElementById("wb-file-list");
    if (!listEl) return;
    try {
      const res = await fetch("/workspace/files");
      if (!res.ok) return;
      const data = await res.json();
      listEl.innerHTML = "";
      (data.files || []).slice(0, 40).forEach((relPath) => {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `wb-file-btn${relPath === activeFilePath ? " is-active" : ""}`;
        btn.textContent = relPath;
        btn.addEventListener("click", () => openFile(relPath));
        li.appendChild(btn);
        listEl.appendChild(li);
      });
      if (!activeFilePath && data.files?.length) {
        await openFile(data.files[0]);
      }
    } catch (_err) {
      // Offline preview safe.
    }
  }

  async function openFile(relPath) {
    activeFilePath = relPath;
    const pathEl = document.getElementById("wb-file-path");
    const metaEl = document.getElementById("wb-file-meta");
    const contentEl = document.getElementById("wb-file-content");
    try {
      const res = await fetch(`/workspace/file/read?path=${encodeURIComponent(relPath)}`);
      if (!res.ok) return;
      const data = await res.json();
      if (pathEl) pathEl.textContent = data.path;
      if (metaEl) metaEl.textContent = `${data.language} · ${data.line_count} lines · LSP indexed`;
      if (contentEl) contentEl.textContent = data.content;
    } catch (_err) {
      // Ignore transient error.
    }
  }

  async function loadReviews() {
    const diffList = document.getElementById("wb-diff-list");
    const planList = document.getElementById("wb-plan-list");
    try {
      const res = await fetch("/workspace/reviews");
      if (!res.ok) return;
      const data = await res.json();
      if (diffList) {
        diffList.innerHTML = (data.changed_files?.length ? data.changed_files : ["Working tree clean"])
          .map((line) => `<li><code>${line}</code></li>`)
          .join("");
      }
      if (planList) {
        planList.innerHTML = (data.plan_steps || [])
          .map((s) => `<li><strong>Step ${s.step}:</strong> ${s.title} <span class="mono-mini">[${s.status}]</span></li>`)
          .join("");
      }
    } catch (_err) {
      // Ignore transient error.
    }
  }

  async function runTerminalCommand(cmd) {
    const outEl = document.getElementById("term-output");
    if (!outEl || !cmd.trim()) return;
    outEl.textContent = `$ ${cmd}\nRunning...`;
    try {
      const res = await fetch("/workspace/terminal/exec", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command: cmd.trim(), session_id: activeSessionId }),
      });
      const data = await res.json();
      outEl.textContent = `$ ${data.command}\n[status: ${data.status} | exit: ${data.exit_code}]\n${data.stdout || ""}${data.stderr ? `\n${data.stderr}` : ""}`;
    } catch (_err) {
      outEl.textContent = "Terminal service unavailable.";
    }
  }

  function renderCommandList(filterText) {
    if (!cmdListEl) return;
    const query = (filterText || "").trim().toLowerCase();
    const filtered = commands.filter((c) => c.label.toLowerCase().includes(query));
    cmdListEl.innerHTML = "";
    filtered.forEach((cmd, idx) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `cmd-option${idx === 0 ? " is-focused" : ""}`;
      btn.innerHTML = `<span>${cmd.label}</span><kbd>${cmd.shortcut}</kbd>`;
      btn.addEventListener("click", () => {
        closePalette();
        cmd.run();
      });
      li.appendChild(btn);
      cmdListEl.appendChild(li);
    });
  }

  function openPalette() {
    if (!cmdBackdropEl) return;
    cmdBackdropEl.hidden = false;
    renderCommandList("");
    if (cmdInputEl) {
      cmdInputEl.value = "";
      cmdInputEl.focus();
    }
  }

  function closePalette() {
    if (cmdBackdropEl) cmdBackdropEl.hidden = true;
  }

  document.addEventListener("keydown", (ev) => {
    const mod = ev.ctrlKey || ev.metaKey;
    const key = ev.key.toLowerCase();
    if ((mod || ev.altKey) && key === "t") {
      ev.preventDefault();
      createNewTab();
    } else if (mod && key === "k") {
      ev.preventDefault();
      if (cmdBackdropEl && cmdBackdropEl.hidden) openPalette();
      else closePalette();
    } else if (mod && key === "b") {
      ev.preventDefault();
      toggleRail();
    } else if (mod && key === "l") {
      ev.preventDefault();
      toggleSideDrawer();
    } else if (mod && key === "i") {
      ev.preventDefault();
      switchMode("files");
    } else if (mod && ev.key === "`") {
      ev.preventDefault();
      switchMode("terminal");
    } else if (mod && key === "w") {
      ev.preventDefault();
      closeTab(activeTabId);
    } else if (mod && key === "1") {
      ev.preventDefault();
      showSurface("portal");
    } else if (mod && key === "2") {
      ev.preventDefault();
      showSurface("console");
    } else if (mod && key === "3") {
      ev.preventDefault();
      showSurface("landing");
    } else if (key === "escape") {
      closePalette();
    }
  });

  document.getElementById("btn-new-tab")?.addEventListener("click", createNewTab);
  document.getElementById("rail-new-tab")?.addEventListener("click", createNewTab);
  document.getElementById("btn-toggle-rail")?.addEventListener("click", toggleRail);
  document.getElementById("btn-toggle-side")?.addEventListener("click", toggleSideDrawer);
  document.getElementById("btn-close-side")?.addEventListener("click", () => { if (sideDrawerEl) sideDrawerEl.hidden = true; });
  document.getElementById("btn-os-toggle")?.addEventListener("click", toggleOsMode);
  document.getElementById("btn-open-palette")?.addEventListener("click", openPalette);
  document.getElementById("btn-topbar-palette")?.addEventListener("click", openPalette);
  document.getElementById("btn-refresh-reviews")?.addEventListener("click", loadReviews);

  cmdBackdropEl?.addEventListener("click", (ev) => {
    if (ev.target === cmdBackdropEl) closePalette();
  });
  cmdInputEl?.addEventListener("input", () => renderCommandList(cmdInputEl.value));

  document.querySelectorAll(".rail-item[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-mode");
      const view = btn.getAttribute("data-view");
      if (mode === "surface" && view) showSurface(view);
      else if (mode) switchMode(mode);
    });
  });

  sessionSelectEl?.addEventListener("change", () => {
    activeSessionId = sessionSelectEl.value;
    if (activeSessionBadgeEl) activeSessionBadgeEl.textContent = activeSessionId.replace("sess-", "").slice(0, 10);
    if (activeTabStatusEl) activeTabStatusEl.textContent = `session: ${activeSessionId}`;
    const termLbl = document.getElementById("term-session-lbl");
    if (termLbl) termLbl.textContent = activeSessionId;
  });

  modelSelectEl?.addEventListener("change", () => {
    activeModel = modelSelectEl.value;
    if (sideModelLabelEl) sideModelLabelEl.textContent = activeModel;
  });

  document.getElementById("term-form")?.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const inp = document.getElementById("term-input");
    if (inp) void runTerminalCommand(inp.value);
  });
  document.querySelectorAll(".term-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cmd = btn.getAttribute("data-cmd") || "";
      const inp = document.getElementById("term-input");
      if (inp) inp.value = cmd;
      void runTerminalCommand(cmd);
    });
  });

  document.getElementById("browser-go-btn")?.addEventListener("click", () => {
    const inp = document.getElementById("browser-url-input");
    const fr = document.getElementById("wb-browser-frame");
    if (inp && fr) fr.setAttribute("src", inp.value.trim() || "/portal");
  });
  document.querySelectorAll(".browser-vp-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".browser-vp-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      const wrap = document.getElementById("wb-browser-wrap");
      if (wrap) wrap.dataset.viewport = btn.getAttribute("data-vp") || "desktop";
    });
  });

  document.querySelectorAll(".mention-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!sideInputEl) return;
      sideInputEl.value += btn.getAttribute("data-insert") || "";
      sideInputEl.focus();
    });
  });

  sideFormEl?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!sideInputEl || !sideLogEl) return;
    const question = sideInputEl.value.trim();
    if (!question) return;
    sideLogEl.innerHTML += `<p class="side-msg is-user">${question}</p>`;
    sideInputEl.value = "";
    try {
      const res = await fetch("/workspace/side/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          active_file: activeFilePath,
          active_model: activeModel,
          os_mode: osMode,
        }),
      });
      const data = await res.json();
      const clarify = (data.clarifying_questions || []).map((q) => `• ${q}`).join("<br>");
      sideLogEl.innerHTML += `<p class="side-msg is-assistant">${data.answer}${clarify ? `<br>${clarify}` : ""}</p>`;
    } catch (_err) {
      sideLogEl.innerHTML += `<p class="side-msg is-assistant">Assistant preview active.</p>`;
    }
    sideLogEl.scrollTop = sideLogEl.scrollHeight;
  });

  if (prefersReducedMotion) {
    document.documentElement.dataset.reducedMotion = "true";
  }

  if (window.location.hash === "#mcps") {
    switchMode("mcps");
  } else {
    renderTabs();
    selectTab(activeTabId);
  }
  void loadWorkspaceState();
})();
