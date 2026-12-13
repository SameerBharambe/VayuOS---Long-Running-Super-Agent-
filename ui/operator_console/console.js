(() => {
  "use strict";

  if (window.location.search.includes("embed=1")) {
    document.body.classList.add("is-embedded");
  }

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const deckEl = document.getElementById("radar-deck");
  const remainingEl = document.getElementById("radar-remaining");
  const logEl = document.getElementById("radar-log");
  const btnLeft = document.getElementById("btn-swipe-left");
  const btnUp = document.getElementById("btn-swipe-up");
  const btnRight = document.getElementById("btn-swipe-right");
  const promoListEl = document.getElementById("promotion-list");
  const traceRowsEl = document.getElementById("trace-rows");
  const wikiTabs = Array.from(document.querySelectorAll(".wiki-tab"));
  const wikiActivePathEl = document.getElementById("wiki-active-path");
  const wikiContentEl = document.getElementById("wiki-content");

  const WEEK_ID = "2026-W50";

  const RADAR_CARDS = [
    {
      card_id: "card-01",
      source: "arXiv:2611.04120",
      title: "Doubly Robust Off-Policy Bounds for Tool-Calling Agents",
      summary: "Tightens finite-sample confidence intervals when logging policy coverage drops below 0.15.",
      evidence: "DR variance -28% over 50+ rollout episodes",
    },
    {
      card_id: "card-02",
      source: "Temporal Replay Note",
      title: "Deterministic Heartbeat Checkpoints for Long-Horizon HITL",
      summary: "Splits multi-day approvals into idempotent signal checkpoints without state drift.",
      evidence: "Zero replay divergence across 120 simulated restarts",
    },
    {
      card_id: "card-03",
      source: "ASD-STE100 Corpus",
      title: "5-Bullet Distillation Compliance Scorer v2",
      summary: "Flags ambiguous modal verbs before surfacing approval cards to customer workspaces.",
      evidence: "84.2% STE-100 lexical adherence on 200 financial prompts",
    },
    {
      card_id: "card-04",
      source: "Security Advisory",
      title: "Canonical JSON Key Ordering for Anti-TOCTOU HMAC Tokens",
      summary: "Rejects non-canonical whitespace or float drift at /approvals/verify.",
      evidence: "100% rejection on 40 mutation vectors",
    },
    {
      card_id: "card-05",
      source: "Karpathy Wiki Pattern",
      title: "Automated Hot-Index Pruning After Weekly Radar Triage",
      summary: "Promotes approved swipe cards directly into concepts/ and archives stale entries.",
      evidence: "Median context retrieval latency 19ms",
    },
  ];

  const PROMOTION_CANDIDATES = [
    {
      skill: "ledger.reconcile_vendor_batch",
      successRate: 0.946,
      runs: 64,
      ope: { IPS: true, DR: true, DM: true },
    },
    {
      skill: "erp.draft_credit_memo",
      successRate: 0.924,
      runs: 52,
      ope: { IPS: true, DR: true, DM: true },
    },
    {
      skill: "remittance.execute_wire",
      successRate: 0.891,
      runs: 42,
      ope: { IPS: true, DR: false, DM: true },
    },
  ];

  const LANGFUSE_TRACES = [
    {
      traceId: "lf-9a81e04b",
      workflow: "wf-reconcile-401",
      verify: "HMAC PASS / OPE 0.946",
      url: "https://cloud.langfuse.com/trace/lf-9a81e04b",
    },
    {
      traceId: "lf-7c22d910",
      workflow: "wf-draft-398",
      verify: "STE100 84% / IPS+DR+DM PASS",
      url: "https://cloud.langfuse.com/trace/lf-7c22d910",
    },
    {
      traceId: "lf-4b10a77e",
      workflow: "wf-remit-392",
      verify: "HOLD (runs 42 < 50)",
      url: "https://cloud.langfuse.com/trace/lf-4b10a77e",
    },
  ];

  const WIKI_FALLBACK = {
    "index.md": [
      "# Karpathy LLM Wiki — Index",
      "",
      "Curated operational memory for Verifiable Agent OS (v7).",
      "",
      "- [[hot.md]] — Active week invariants & radar queue (2026-W50)",
      "- [[concepts/anti-toctou-tokens.md]] — Canonical HMAC-SHA256 binding",
      "- [[concepts/three-estimator-ope.md]] — IPS + DR + DM promotion gate",
    ].join("\n"),
    "hot.md": [
      "# Hot Context (2026-W50)",
      "",
      "- Promotion threshold locked: success >= 0.92 over >= 50 runs.",
      "- Weekly 5-Card Radar capped at max_weekly_radar_cards = 5.",
      "- ASD-STE100 5-bullet distillation active on /portal approval cards.",
    ].join("\n"),
    "concepts/anti-toctou-tokens.md": [
      "# Anti-TOCTOU Approval Tokens",
      "",
      "Claim set: { t: tenant_id, s: session_id, tool, args, n: nonce, exp }.",
      "Serialized with sort_keys=True and compact separators before HMAC-SHA256.",
      "Any argument mutation between /approvals/decide and execution fails verification.",
    ].join("\n"),
    "concepts/three-estimator-ope.md": [
      "# 3-Estimator Off-Policy Evaluation (OPE)",
      "",
      "Candidate policies require unanimous pass across:",
      "1. IPS (Inverse Propensity Scoring)",
      "2. DR (Doubly Robust)",
      "3. DM (Direct Method)",
      "Plus empirical success >= 0.92 over >= 50 runs.",
    ].join("\n"),
  };

  let currentIndex = 0;
  let remainingCards = RADAR_CARDS.length;
  const swipeHistory = [];

  function renderDeck() {
    if (!deckEl) {
      return;
    }
    if (remainingEl) {
      remainingEl.textContent = `${remainingCards} remaining`;
    }

    const card = RADAR_CARDS[currentIndex];
    const controlsDisabled = !card || remainingCards <= 0;
    if (btnLeft) {
      btnLeft.disabled = controlsDisabled;
    }
    if (btnUp) {
      btnUp.disabled = controlsDisabled;
    }
    if (btnRight) {
      btnRight.disabled = controlsDisabled;
    }

    if (!card) {
      deckEl.innerHTML = [
        '<div class="card-header"><span>RADAR COMPLETE</span><span>5 / 5 TRIAGED</span></div>',
        '<h3 class="card-title">Weekly 5-card research budget exhausted.</h3>',
        '<p class="card-summary">All five candidates for 2026-W50 have been dispatched to the Temporal radar workflow.</p>',
      ].join("");
      return;
    }

    deckEl.innerHTML = [
      `<div class="card-header"><span>${card.card_id} // ${card.source}</span><span>${currentIndex + 1} of ${RADAR_CARDS.length}</span></div>`,
      `<h3 class="card-title">${card.title}</h3>`,
      `<p class="card-summary">${card.summary}</p>`,
      `<div class="card-evidence">${card.evidence}</div>`,
    ].join("");
  }

  function renderLog() {
    if (!logEl) {
      return;
    }
    logEl.innerHTML = "";
    for (const entry of swipeHistory) {
      const li = document.createElement("li");
      li.innerHTML = `<span>${entry.card_id} -> ${entry.action.toUpperCase()} (${entry.direction})</span><span>${entry.signal}</span>`;
      logEl.appendChild(li);
    }
  }

  async function swipeCurrent(direction) {
    const card = RADAR_CARDS[currentIndex];
    if (!card || remainingCards <= 0) {
      return;
    }

    if (!reducedMotionQuery.matches && deckEl) {
      deckEl.classList.add("is-swiping");
    }

    let action = direction === "right" ? "approved" : direction === "up" ? "escalated" : "rejected";
    let signal = `radar-${WEEK_ID}`;
    let remaining = Math.max(0, remainingCards - 1);

    try {
      const res = await fetch("/radar/swipe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          card_id: card.card_id,
          direction,
          operator_id: "admin-operator",
          week_id: WEEK_ID,
          note: card.title,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        action = data.action || action;
        remaining = typeof data.remaining_cards === "number" ? data.remaining_cards : remaining;
        if (data.signal_record && data.signal_record.signal_id) {
          signal = `sig:${data.signal_record.signal_id.slice(0, 12)}`;
        }
      }
    } catch (_err) {
      // Standalone UI preview fallback remains functional.
    }

    swipeHistory.unshift({
      card_id: card.card_id,
      direction,
      action,
      signal,
    });
    remainingCards = remaining;
    currentIndex += 1;

    window.setTimeout(
      () => {
        if (deckEl) {
          deckEl.classList.remove("is-swiping");
        }
        renderDeck();
        renderLog();
      },
      reducedMotionQuery.matches ? 0 : 120,
    );
  }

  function renderPromotions() {
    if (!promoListEl) {
      return;
    }
    promoListEl.innerHTML = "";
    for (const cand of PROMOTION_CANDIDATES) {
      const allOpePass = cand.ope.IPS && cand.ope.DR && cand.ope.DM;
      const eligible = cand.successRate >= 0.92 && cand.runs >= 50 && allOpePass;
      const pct = Math.min(100, Math.round(cand.successRate * 100));
      const runsPct = Math.min(100, Math.round((cand.runs / 50) * 100));

      const card = document.createElement("article");
      card.className = "promo-card";
      card.innerHTML = [
        `<div class="promo-top"><span class="promo-name">${cand.skill}</span><span class="promo-state ${eligible ? "is-eligible" : "is-hold"}">${eligible ? "ELIGIBLE" : "HOLD"}</span></div>`,
        `<div class="meter-row"><div class="meter-labels"><span>Success (>= 0.92)</span><span>${cand.successRate.toFixed(3)}</span></div><div class="meter-track"><div class="meter-fill ${cand.successRate < 0.92 ? "is-hold" : ""}" style="width:${pct}%"></div></div></div>`,
        `<div class="meter-row"><div class="meter-labels"><span>Run Volume (>= 50)</span><span>${cand.runs} runs</span></div><div class="meter-track"><div class="meter-fill ${cand.runs < 50 ? "is-hold" : ""}" style="width:${runsPct}%"></div></div></div>`,
        `<div class="ope-badges">${Object.entries(cand.ope)
          .map(
            ([est, pass]) =>
              `<span class="ope-chip ${pass ? "is-pass" : "is-fail"}">${est}: ${pass ? "PASS" : "FAIL"}</span>`,
          )
          .join("")}</div>`,
      ].join("");
      promoListEl.appendChild(card);
    }
  }

  function renderTraces() {
    if (!traceRowsEl) {
      return;
    }
    traceRowsEl.innerHTML = "";
    for (const tr of LANGFUSE_TRACES) {
      const row = document.createElement("tr");
      row.innerHTML = [
        `<td><code>${tr.traceId}</code></td>`,
        `<td>${tr.workflow}</td>`,
        `<td><code>${tr.verify}</code></td>`,
        `<td><a class="trace-link" href="${tr.url}" target="_blank" rel="noopener noreferrer">Open Langfuse</a></td>`,
      ].join("");
      traceRowsEl.appendChild(row);
    }
  }

  async function loadWikiPage(wikiPath) {
    for (const tab of wikiTabs) {
      tab.classList.toggle("is-active", tab.dataset.wikiPath === wikiPath);
    }
    if (wikiActivePathEl) {
      wikiActivePathEl.textContent = `wiki/${wikiPath}`;
    }

    let content = WIKI_FALLBACK[wikiPath] || `# ${wikiPath}\n\nDocument not found.`;
    try {
      const res = await fetch(`/admin/wiki/read?path=${encodeURIComponent(wikiPath)}`);
      if (res.ok) {
        const data = await res.json();
        if (typeof data.content === "string") {
          content = data.content;
        }
      }
    } catch (_err) {
      // Fallback to curated preview content if wiki directory is absent.
    }

    if (wikiContentEl) {
      wikiContentEl.textContent = content;
    }
  }

  if (btnLeft) {
    btnLeft.addEventListener("click", () => swipeCurrent("left"));
  }
  if (btnUp) {
    btnUp.addEventListener("click", () => swipeCurrent("up"));
  }
  if (btnRight) {
    btnRight.addEventListener("click", () => swipeCurrent("right"));
  }

  document.addEventListener("keydown", (event) => {
    if (event.target && ["INPUT", "TEXTAREA"].includes(event.target.tagName)) {
      return;
    }
    if (event.key === "ArrowRight") {
      swipeCurrent("right");
    } else if (event.key === "ArrowUp") {
      swipeCurrent("up");
    } else if (event.key === "ArrowLeft") {
      swipeCurrent("left");
    }
  });

  for (const tab of wikiTabs) {
    tab.addEventListener("click", () => {
      loadWikiPage(tab.dataset.wikiPath || "index.md");
    });
  }

  renderDeck();
  renderPromotions();
  renderTraces();
  loadWikiPage("index.md");
})();
