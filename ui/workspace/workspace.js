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

  const SURFACE_URLS = {
    portal: "/portal",
    console: "/admin",
    landing: "/",
  };

  let tabCounter = 2;
  let activeTabId = "tab-1";
  let activeView = "portal";

  const tabs = [
    {
      id: "tab-1",
      title: "Q4 Vendor Reconciliation",
      view: "portal",
      scopes: "read:ledger, write:drafts",
      status: "ready",
    },
    {
      id: "tab-2",
      title: "Weekly Radar & OPE Gate",
      view: "console",
      scopes: "read:traces, swipe:radar",
      status: "0.92 / 50 gated",
    },
  ];

  const commands = [
    { id: "new-tab", label: "New Coworker Task Tab", shortcut: "Ctrl+T", run: () => createNewTab() },
    { id: "view-portal", label: "Switch to Customer Portal", shortcut: "Ctrl+1", run: () => switchSurface("portal") },
    { id: "view-console", label: "Switch to Operator Console", shortcut: "Ctrl+2", run: () => switchSurface("console") },
    { id: "view-landing", label: "Switch to Architecture Overview", shortcut: "Ctrl+3", run: () => switchSurface("landing") },
    { id: "toggle-rail", label: "Toggle Activity Rail", shortcut: "Ctrl+B", run: () => toggleRail() },
    { id: "close-tab", label: "Close Active Task Tab", shortcut: "Ctrl+W", run: () => closeTab(activeTabId) },
  ];

  function toggleRail() {
    if (shellEl) {
      shellEl.classList.toggle("is-rail-collapsed");
    }
  }

  function switchSurface(view) {
    if (!SURFACE_URLS[view]) return;
    activeView = view;
    const current = tabs.find((t) => t.id === activeTabId);
    if (current) current.view = view;

    if (surfaceFrameEl) {
      surfaceFrameEl.setAttribute("src", SURFACE_URLS[view]);
    }
    if (activeSurfaceBadgeEl) {
      activeSurfaceBadgeEl.textContent = `SURFACE: ${view.toUpperCase()}`;
    }
    document.querySelectorAll(".rail-item[data-view]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-view") === view);
    });
  }

  function selectTab(tabId) {
    const found = tabs.find((t) => t.id === tabId);
    if (!found) return;
    activeTabId = found.id;
    if (activeTabTitleEl) activeTabTitleEl.textContent = found.title;
    if (activeTabScopesEl) activeTabScopesEl.textContent = `scopes: ${found.scopes}`;
    if (activeTabStatusEl) activeTabStatusEl.textContent = `status: ${found.status}`;
    switchSurface(found.view);
    renderTabs();
  }

  function createNewTab() {
    tabCounter += 1;
    const id = `tab-${tabCounter}`;
    const newTab = {
      id,
      title: `Coworker Task #${tabCounter}`,
      view: "portal",
      scopes: "read:workspace",
      status: "awaiting intent",
    };
    tabs.push(newTab);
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
          closeBtn.setAttribute("aria-label", `Close ${tab.title}`);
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
    } else if (mod && key === "w") {
      ev.preventDefault();
      closeTab(activeTabId);
    } else if (mod && key === "1") {
      ev.preventDefault();
      switchSurface("portal");
    } else if (mod && key === "2") {
      ev.preventDefault();
      switchSurface("console");
    } else if (mod && key === "3") {
      ev.preventDefault();
      switchSurface("landing");
    } else if (key === "escape") {
      closePalette();
    }
  });

  document.getElementById("btn-new-tab")?.addEventListener("click", createNewTab);
  document.getElementById("rail-new-tab")?.addEventListener("click", createNewTab);
  document.getElementById("btn-toggle-rail")?.addEventListener("click", toggleRail);
  document.getElementById("btn-open-palette")?.addEventListener("click", openPalette);
  document.getElementById("btn-topbar-palette")?.addEventListener("click", openPalette);
  cmdBackdropEl?.addEventListener("click", (ev) => {
    if (ev.target === cmdBackdropEl) closePalette();
  });
  cmdInputEl?.addEventListener("input", () => renderCommandList(cmdInputEl.value));
  document.querySelectorAll(".rail-item[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const view = btn.getAttribute("data-view");
      if (view) switchSurface(view);
    });
  });

  if (prefersReducedMotion) {
    document.documentElement.dataset.reducedMotion = "true";
  }

  renderTabs();
  selectTab(activeTabId);
})();
