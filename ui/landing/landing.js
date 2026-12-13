(() => {
  "use strict";

  if (window.location.search.includes("embed=1")) {
    document.body.classList.add("is-embedded");
  }

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const kineticWordEl = document.getElementById("kinetic-word");
  const planeSteps = Array.from(document.querySelectorAll(".plane-step"));
  const readoutIndex = document.getElementById("readout-index");
  const readoutBadge = document.getElementById("readout-badge");
  const readoutTitle = document.getElementById("readout-title");
  const readoutDetail = document.getElementById("readout-detail");

  const scenarioBtns = Array.from(document.querySelectorAll(".scenario-btn"));
  const demoConfEl = document.getElementById("demo-confidence-tag");
  const demoAppsEl = document.getElementById("demo-apps");
  const demoTitleEl = document.getElementById("demo-title");
  const demoInfEl = document.getElementById("demo-inference");
  const demoBeforeEl = document.getElementById("demo-before");
  const demoAfterEl = document.getElementById("demo-after");
  const demoApproveBtn = document.getElementById("demo-approve-btn");
  const demoResetBtn = document.getElementById("demo-reset-btn");
  const demoReceiptEl = document.getElementById("demo-receipt");

  const SCENARIOS = {
    finance: {
      confidence: "96% MATCH",
      apps: ["QuickBooks", "Stripe", "Google Drive"],
      hiddenNote: "Unused apps like Slack or GitHub stay completely hidden.",
      title: "Prepare Q4 vendor payments in QuickBooks & Stripe",
      inference: "Inference: Matched 14 unpaid invoices against signed purchase orders with zero duplicates.",
      before: "14 unpaid bills queued ($18,420.00)",
      after: "Draft payout batch Q4-09 staged; zero funds moved yet",
      receiptApproved: "Approved · Draft Q4-09 saved in QuickBooks. Undo available anytime.",
    },
    engineering: {
      confidence: "98% PASS",
      apps: ["GitHub", "Netlify", "Figma"],
      hiddenNote: "Billing & CRM tools are excluded for engineering seats.",
      title: "Publish staging preview #84 on Netlify",
      inference: "Inference: Release branch tests passed cleanly; staging target isolates production users.",
      before: "Production v2.14.0 live on app.novacloud.dev",
      after: "Isolated preview URL deploy-84--novacloud.netlify.app",
      receiptApproved: "Approved · Preview #84 live on Netlify. Instant atomic rollback armed.",
    },
    ops: {
      confidence: "93% MATCH",
      apps: ["Monday.com", "Google Drive"],
      hiddenNote: "Only Monday.com & Drive appear—zero developer or finance noise.",
      title: "Update 6 campaign dates on Monday.com Q1 board",
      inference: "Inference: Read signed client timeline in Google Drive; owner budgets remain locked.",
      before: "6 creative milestones due Dec 15",
      after: "Updated to Dec 22 across Monday.com board items",
      receiptApproved: "Approved · 6 Monday.com dates updated. Click Reset or Undo anytime.",
    },
  };

  let activeScenarioKey = "finance";
  const KINETIC_TERMS = ["Verifiable", "Clear", "Scoped", "Reversible"];
  let kineticTimer = null;

  function renderScenario(key) {
    activeScenarioKey = SCENARIOS[key] ? key : "finance";
    const sc = SCENARIOS[activeScenarioKey];
    scenarioBtns.forEach((btn) => {
      const active = btn.dataset.scenario === activeScenarioKey;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    if (demoConfEl) demoConfEl.textContent = sc.confidence;
    if (demoTitleEl) demoTitleEl.textContent = sc.title;
    if (demoInfEl) demoInfEl.textContent = sc.inference;
    if (demoBeforeEl) demoBeforeEl.textContent = sc.before;
    if (demoAfterEl) demoAfterEl.textContent = sc.after;
    if (demoReceiptEl) demoReceiptEl.textContent = `Waiting for decision · ${sc.hiddenNote}`;
    if (demoApproveBtn) {
      demoApproveBtn.disabled = false;
      demoApproveBtn.textContent = "Approve once";
    }
    if (demoAppsEl) {
      demoAppsEl.innerHTML = sc.apps
        .map((name) => `<span class="demo-app-pill">${name}</span>`)
        .join("");
    }
  }

  function setActivePlane(stepEl) {
    if (!stepEl) return;
    for (const el of planeSteps) el.classList.remove("is-active");
    stepEl.classList.add("is-active", "is-visible");
    if (readoutIndex) readoutIndex.textContent = `PLANE ${stepEl.dataset.planeIndex || "01"} / 07`;
    if (readoutBadge) readoutBadge.textContent = stepEl.dataset.badge || "PLANE";
    if (readoutTitle) readoutTitle.textContent = stepEl.dataset.title || "";
    if (readoutDetail) readoutDetail.textContent = stepEl.dataset.detail || "";
  }

  function startKineticTypography() {
    if (!kineticWordEl || reducedMotionQuery.matches) return;
    let idx = 0;
    kineticTimer = window.setInterval(() => {
      idx = (idx + 1) % KINETIC_TERMS.length;
      kineticWordEl.classList.add("is-swapping");
      window.setTimeout(() => {
        kineticWordEl.textContent = KINETIC_TERMS[idx];
        kineticWordEl.classList.remove("is-swapping");
      }, 180);
    }, 2800);
  }

  function stopKineticTypography() {
    if (kineticTimer !== null) {
      window.clearInterval(kineticTimer);
      kineticTimer = null;
    }
    if (kineticWordEl) {
      kineticWordEl.classList.remove("is-swapping");
      kineticWordEl.textContent = KINETIC_TERMS[0];
    }
  }

  function initPlaneChoreography() {
    for (const stepEl of planeSteps) {
      stepEl.addEventListener("click", () => setActivePlane(stepEl));
      stepEl.addEventListener("mouseenter", () => setActivePlane(stepEl));
    }

    if (reducedMotionQuery.matches || !("IntersectionObserver" in window)) {
      for (const stepEl of planeSteps) stepEl.classList.add("is-visible");
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            if (entry.intersectionRatio >= 0.55) {
              setActivePlane(entry.target);
            }
          }
        }
      },
      { rootMargin: "-12% 0px -22% 0px", threshold: [0.2, 0.55, 0.85] },
    );

    for (const stepEl of planeSteps) observer.observe(stepEl);
  }

  scenarioBtns.forEach((btn) => {
    btn.addEventListener("click", () => renderScenario(btn.dataset.scenario || "finance"));
  });

  demoApproveBtn?.addEventListener("click", () => {
    const sc = SCENARIOS[activeScenarioKey];
    if (demoReceiptEl) demoReceiptEl.textContent = sc.receiptApproved;
    demoApproveBtn.disabled = true;
    demoApproveBtn.textContent = "Approved";
  });

  demoResetBtn?.addEventListener("click", () => renderScenario(activeScenarioKey));

  reducedMotionQuery.addEventListener("change", (event) => {
    if (event.matches) {
      stopKineticTypography();
      for (const stepEl of planeSteps) stepEl.classList.add("is-visible");
    } else {
      startKineticTypography();
    }
  });

  renderScenario("finance");
  initPlaneChoreography();
  startKineticTypography();
})();
