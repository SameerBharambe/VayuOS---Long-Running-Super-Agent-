(() => {
  "use strict";

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const kineticWordEl = document.getElementById("kinetic-word");
  const planeSteps = Array.from(document.querySelectorAll(".plane-step"));
  const readoutIndex = document.getElementById("readout-index");
  const readoutBadge = document.getElementById("readout-badge");
  const readoutTitle = document.getElementById("readout-title");
  const readoutDetail = document.getElementById("readout-detail");

  const KINETIC_TERMS = ["Verifiable", "Durable", "OPE-Gated", "Zero-Trust"];
  let kineticTimer = null;

  function setActivePlane(stepEl) {
    if (!stepEl) {
      return;
    }
    for (const el of planeSteps) {
      el.classList.remove("is-active");
    }
    stepEl.classList.add("is-active");
    stepEl.classList.add("is-visible");

    if (readoutIndex) {
      readoutIndex.textContent = `PLANE ${stepEl.dataset.planeIndex || "01"} / 07`;
    }
    if (readoutBadge) {
      readoutBadge.textContent = stepEl.dataset.badge || "PLANE";
    }
    if (readoutTitle) {
      readoutTitle.textContent = stepEl.dataset.title || "";
    }
    if (readoutDetail) {
      readoutDetail.textContent = stepEl.dataset.detail || "";
    }
  }

  function startKineticTypography() {
    if (!kineticWordEl || reducedMotionQuery.matches) {
      return;
    }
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
      for (const stepEl of planeSteps) {
        stepEl.classList.add("is-visible");
      }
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
      {
        rootMargin: "-12% 0px -22% 0px",
        threshold: [0.2, 0.55, 0.85],
      },
    );

    for (const stepEl of planeSteps) {
      observer.observe(stepEl);
    }
  }

  reducedMotionQuery.addEventListener("change", (event) => {
    if (event.matches) {
      stopKineticTypography();
      for (const stepEl of planeSteps) {
        stepEl.classList.add("is-visible");
      }
    } else {
      startKineticTypography();
    }
  });

  initPlaneChoreography();
  startKineticTypography();
})();
