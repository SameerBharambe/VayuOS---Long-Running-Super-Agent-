(() => {
  "use strict";

  const canvas = document.getElementById("plateau-canvas");
  const statusEl = document.getElementById("plateau-mode");
  if (!canvas) return;

  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isMobile = window.matchMedia("(max-width: 640px)").matches;

  function drawStaticPlateau() {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const planes = [
      "07 // Radar & Wiki",
      "06 // Quarantine & OPE",
      "05 // Temporal & E2B",
      "04 // Policy & Signed HITL",
      "03 // Router & Headroom",
      "02 // Spec & OAuth Factory",
      "01 // Zero-Trust Ingress",
    ];

    planes.forEach((label, idx) => {
      const y = 26 + idx * 32;
      const x = 36 + (idx % 2) * 8;
      const barW = w - 88;
      ctx.fillStyle = idx === 3 ? "#0E7490" : idx === 6 ? "#141619" : "#FFFFFF";
      ctx.strokeStyle = "#DCD7CC";
      ctx.lineWidth = 1.5;
      ctx.fillRect(x, y, barW, 24);
      ctx.strokeRect(x, y, barW, 24);
      ctx.fillStyle = idx === 3 || idx === 6 ? "#F6F4EF" : "#141619";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText(label, x + 12, y + 16);
    });

    if (statusEl) {
      statusEl.textContent = prefersReduced ? "STATIC PLATEAU (REDUCED MOTION)" : "2D FALLBACK PLATEAU";
    }
  }

  if (prefersReduced || isMobile) {
    drawStaticPlateau();
    return;
  }

  import("https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js")
    .then((THREE) => {
      const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(canvas.clientWidth || 520, canvas.clientHeight || 280, false);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(36, (canvas.clientWidth || 520) / (canvas.clientHeight || 280), 0.1, 100);
      camera.position.set(4.8, 4.2, 6.2);
      camera.lookAt(0, 0.2, 0);

      scene.add(new THREE.AmbientLight(0xf6f4ef, 1.3));
      const keyLight = new THREE.DirectionalLight(0xffffff, 1.1);
      keyLight.position.set(4, 8, 5);
      scene.add(keyLight);

      const group = new THREE.Group();
      const palette = [0x141619, 0x525b66, 0x0e7490, 0x141619, 0x0e7490, 0x525b66, 0xb45309];
      for (let i = 0; i < 7; i += 1) {
        const geom = new THREE.BoxGeometry(3.2 - i * 0.16, 0.14, 2.0 - i * 0.08);
        const mat = new THREE.MeshStandardMaterial({
          color: palette[i],
          roughness: 0.45,
          metalness: 0.12,
        });
        const slab = new THREE.Mesh(geom, mat);
        slab.position.y = (i - 3) * 0.34;
        group.add(slab);
      }
      scene.add(group);

      let targetRx = 0;
      let targetRy = -0.35;
      canvas.addEventListener("pointermove", (ev) => {
        const rect = canvas.getBoundingClientRect();
        const nx = (ev.clientX - rect.left) / Math.max(rect.width, 1) - 0.5;
        const ny = (ev.clientY - rect.top) / Math.max(rect.height, 1) - 0.5;
        targetRy = -0.35 + nx * 0.5;
        targetRx = ny * 0.25;
      });

      if (statusEl) {
        statusEl.textContent = "THREE.JS 7-PLANE PLATEAU (INTERACTIVE)";
      }

      const animate = () => {
        if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
          drawStaticPlateau();
          return;
        }
        group.rotation.y += (targetRy - group.rotation.y) * 0.06;
        group.rotation.x += (targetRx - group.rotation.x) * 0.06;
        renderer.render(scene, camera);
        window.requestAnimationFrame(animate);
      };
      animate();
    })
    .catch(() => {
      drawStaticPlateau();
    });
})();
