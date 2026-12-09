import { THREE, PAL, edges, clamp, lerp } from "./core.js";

// Product lineup scaled to the simulation's real equivalents: LPG cylinders, phone charges, cooking hours.
export function buildResults() {
  const root = new THREE.Group();
  const metal = (c, r = 0.35, m = 0.85) => new THREE.MeshStandardMaterial({ color: c, metalness: m, roughness: r });
  const paint = c => new THREE.MeshStandardMaterial({ color: c, metalness: 0.25, roughness: 0.45 });

  // ---------- LPG cylinders (the last one shows the fractional fill)
  const lpgG = new THREE.Group(); lpgG.position.set(-5.6, 0, 0); root.add(lpgG);
  const cyls = [];
  for (let i = 0; i < 8; i++) {
    const g = new THREE.Group();
    const ghost = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 1.4, 40, 1, true), new THREE.MeshPhysicalMaterial({ color: 0xb5543a, roughness: 0.3, transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false }));
    ghost.position.y = 0.72; ghost.userData.noShadow = true; edges(ghost, 30); g.add(ghost);
    const fill = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 1.4, 40), paint(0xb5543a)); g.add(fill);
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 14, 0, Math.PI * 2, 0, Math.PI / 2), paint(0xb5543a)); cap.position.y = 1.42; cap.userData.fill = true; g.add(cap);
    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.035, 10, 32), metal(0xcfd3d5)); collar.rotation.x = Math.PI / 2; collar.position.y = 1.86; g.add(collar);
    const valve = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.08, 0.22, 14), metal(0xb08d57, 0.3)); valve.position.y = 1.97; g.add(valve);
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.52, 0.52, 0.06, 40), metal(0x3a3c3f, 0.5, 0.6)); foot.position.y = 0.03; g.add(foot);
    g.userData = { fill, s: 0, target: 0, frac: 1 };
    g.position.set((i % 4) * 1.15, 0, -Math.floor(i / 4) * 1.2); g.scale.setScalar(0.001); cyls.push(g); lpgG.add(g);
  }

  // ---------- phone mockup (live charging screen)
  const phoneG = new THREE.Group(); phoneG.position.set(0, 1.5, 0); root.add(phoneG);
  const sh = new THREE.Shape(), W = 1.1, H = 2.2, R = 0.2;
  sh.moveTo(-W / 2 + R, -H / 2); sh.lineTo(W / 2 - R, -H / 2); sh.quadraticCurveTo(W / 2, -H / 2, W / 2, -H / 2 + R); sh.lineTo(W / 2, H / 2 - R); sh.quadraticCurveTo(W / 2, H / 2, W / 2 - R, H / 2);
  sh.lineTo(-W / 2 + R, H / 2); sh.quadraticCurveTo(-W / 2, H / 2, -W / 2, H / 2 - R); sh.lineTo(-W / 2, -H / 2 + R); sh.quadraticCurveTo(-W / 2, -H / 2, -W / 2 + R, -H / 2);
  const body = new THREE.Mesh(new THREE.ExtrudeGeometry(sh, { depth: 0.09, bevelEnabled: true, bevelSize: 0.03, bevelThickness: 0.03, bevelSegments: 6, curveSegments: 20 }), metal(0x2b2d30, 0.3, 0.9));
  body.position.z = -0.045; edges(body, 30); phoneG.add(body);
  const cv = document.createElement("canvas"); cv.width = 320; cv.height = 640; const cx = cv.getContext("2d");
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(0.97, 2.07), new THREE.MeshBasicMaterial({ map: tex })); screen.position.z = 0.078; screen.userData.noShadow = true; phoneG.add(screen);
  let lastPct = -1, phones = 0;
  const ink = "#e9e5dc", dim = "#8c8a84", acc = () => "#" + PAL.accent.getHexString();
  function drawScreen(pct) {
    cx.fillStyle = "#141517"; cx.fillRect(0, 0, 320, 640);
    cx.fillStyle = dim; cx.font = "500 20px Switzer, sans-serif"; cx.textAlign = "center"; cx.fillText("CHARGING", 160, 90);
    cx.fillStyle = ink; cx.font = "500 118px Gambetta, serif"; cx.fillText(Math.round(pct * 100), 160, 250); cx.font = "500 30px Gambetta, serif"; cx.fillText("%", 250, 215);
    cx.strokeStyle = "#3a3c40"; cx.lineWidth = 2; cx.strokeRect(60, 300, 200, 10); cx.fillStyle = acc(); cx.fillRect(60, 300, 200 * pct, 10);
    cx.fillStyle = ink; cx.font = "500 56px Gambetta, serif"; cx.fillText(Math.round(phones).toLocaleString(), 160, 450);
    cx.fillStyle = dim; cx.font = "500 18px Switzer, sans-serif"; cx.fillText("FULL CHARGES FROM THIS BATCH", 160, 486);
    tex.needsUpdate = true;
  }

  // ---------- stove + pot with a ring of small blue flames
  const stoveG = new THREE.Group(); stoveG.position.set(5.6, 0, 0); root.add(stoveG);
  const top = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.7, 1.9), metal(0x26282b, 0.55, 0.5)); top.position.y = 0.35; edges(top); stoveG.add(top);
  const grate = new THREE.Mesh(new THREE.TorusGeometry(0.52, 0.04, 10, 48), metal(0x8b9094)); grate.rotation.x = Math.PI / 2; grate.position.y = 0.73; stoveG.add(grate);
  const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.72, 0.9, 48, 1, true), Object.assign(metal(0xc9cdcf, 0.3), { side: THREE.DoubleSide })); pot.position.y = 1.35; edges(pot, 40); stoveG.add(pot);
  const potBase = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.72, 0.03, 48), metal(0xc9cdcf, 0.3)); potBase.position.y = 0.9; stoveG.add(potBase);
  const lid = new THREE.Mesh(new THREE.SphereGeometry(0.86, 40, 12, 0, Math.PI * 2, 0, Math.PI / 4), metal(0xc9cdcf, 0.3)); lid.position.y = 1.52; stoveG.add(lid);
  const knob = new THREE.Mesh(new THREE.SphereGeometry(0.07, 16, 12), metal(0x26282b, 0.5, 0.4)); knob.position.y = 1.86; stoveG.add(knob);
  const NF = 28, fl = new THREE.InstancedMesh(new THREE.ConeGeometry(0.04, 0.2, 10), new THREE.MeshBasicMaterial({ color: 0x4a86ff, transparent: true, opacity: 0.85 }), NF);
  fl.frustumCulled = false; fl.userData.noShadow = true; stoveG.add(fl);

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3(), pos = new THREE.Vector3(), eu = new THREE.Euler();
  return {
    group: root, cookN: 0.5,
    anchors: { lpg: new THREE.Vector3(-4.1, -0.45, 0.6), phone: new THREE.Vector3(0, -0.25, 0.6), stove: new THREE.Vector3(5.6, -0.25, 0.9) },
    set(eq) {
      phones = eq.phones; lastPct = -1;
      const n = eq.lpg >= 8 ? 8 : Math.max(1, Math.ceil(eq.lpg));
      cyls.forEach((c, i) => { c.userData.target = i < n ? 1 : 0; c.userData.frac = (i === n - 1 && eq.lpg < 8) ? clamp(eq.lpg - Math.floor(eq.lpg - 1e-9)) : 1; if (eq.lpg < 1) c.userData.frac = eq.lpg; });
      this.cookN = clamp(eq.cooking / 60, 0.15, 1);
    },
    update(dt, t) {
      cyls.forEach((c, i) => { const u = c.userData; u.s = lerp(u.s, u.target, 1 - Math.pow(0.001, dt * 1.2 / (1 + i * 0.4))); c.scale.setScalar(Math.max(0.001, u.s));
        const f = Math.max(0.03, u.frac); u.fill.scale.y = f; u.fill.position.y = 0.04 + 0.7 * f; });
      phoneG.rotation.y = Math.sin(t * 0.5) * 0.45; phoneG.position.y = 1.5 + Math.sin(t * 1.1) * 0.06;
      const pct = (t * 0.12) % 1, p = Math.round(pct * 100); if (p !== lastPct) { lastPct = p; drawScreen(pct); }
      for (let i = 0; i < NF; i++) { const a = (i / NF) * 6.283, k = 0.75 + Math.sin(t * 12 + i * 2.1) * 0.25;
        pos.set(Math.cos(a) * 0.52, 0.85, Math.sin(a) * 0.52); sc.set(1, k * (0.5 + this.cookN), 1); m.compose(pos, q.identity(), sc); fl.setMatrixAt(i, m); }
      fl.instanceMatrix.needsUpdate = true;
    },
  };
}
