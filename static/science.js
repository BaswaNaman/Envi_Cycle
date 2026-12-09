import { THREE, PAL, textSprite } from "./core.js";
import { gompertz } from "./sim.js";

const CATS = ["pdf_untreated", "pdf_70", "pdf_120", "pdf_180"];
const NAMES = { pdf_untreated: "Untreated", pdf_70: "70 °C", pdf_120: "120 °C", pdf_180: "180 °C" };
const X0 = -6.3, KT = 0.14, KY = 0.02, LANE = [-4.5, -1.5, 1.5, 4.5];

// 3D Gompertz chart: x = days, y = mL CH4/g VS, z = treatment. Dots are the measured ds6 rows.
export function buildScience(D) {
  const root = new THREE.Group(), lanes = {}, P = D.metrics.pinn_learned_parameters, G = D.metrics.gompertz_parameters_train;
  const curve = (pr, z) => new THREE.CatmullRomCurve3(Array.from({ length: 121 }, (_, i) => { const t = i * 0.75; return new THREE.Vector3(X0 + t * KT, gompertz(t, pr.B_max, pr.R_max, pr.lambda_days) * KY, z); }));
  const dot = new THREE.SphereGeometry(0.075, 16, 16), mm = new THREE.Matrix4();
  const REP = { R1: "mute", R2: "accent2", R3: "ink" };

  CATS.forEach((c, li) => {
    const z = LANE[li], g = new THREE.Group(); root.add(g);
    const gm = new THREE.Mesh(new THREE.TubeGeometry(curve(G[c], z), 160, 0.022, 8), new THREE.MeshBasicMaterial({ color: PAL.mute, transparent: true }));
    const pm = new THREE.Mesh(new THREE.TubeGeometry(curve(P[c], z), 160, 0.04, 12), new THREE.MeshStandardMaterial({ color: PAL.accent, roughness: 0.4, metalness: 0.1, transparent: true }));
    gm.userData.noShadow = true; g.add(gm, pm);
    const cp = curve(P[c], z).getPoints(120), pos = [], idx = [];
    cp.forEach((p, i) => { pos.push(p.x, p.y, p.z, p.x, 0, p.z); if (i) { const a = (i - 1) * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); } });
    const rg = new THREE.BufferGeometry(); rg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); rg.setIndex(idx);
    const rm = new THREE.MeshBasicMaterial({ color: PAL.accent, transparent: true, opacity: 0.035, side: THREE.DoubleSide, depthWrite: false }), rib = new THREE.Mesh(rg, rm); rib.userData.noShadow = true; g.add(rib);
    const pts = D.points[c], inst = [];
    ["R1", "R2", "R3"].forEach(rep => {
      const rows = pts.filter(p => p[2] === rep), im = new THREE.InstancedMesh(dot, new THREE.MeshStandardMaterial({ color: PAL[REP[rep]], roughness: 0.5, transparent: true }), rows.length);
      rows.forEach(([t, y], i) => { mm.setPosition(X0 + t * KT, y * KY, z + (rep === "R1" ? -0.18 : rep === "R2" ? 0 : 0.18)); im.setMatrixAt(i, mm); }); im.userData.rep = rep; g.add(im); inst.push(im);
    });
    const p = P[c], ti = p.lambda_days + p.B_max / (p.R_max * Math.E);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.012, 8, 48), new THREE.MeshBasicMaterial({ color: PAL.accent })); ring.position.set(X0 + ti * KT, (p.B_max / Math.E) * KY, z); ring.userData.noShadow = true; g.add(ring);
    const lab = textSprite(NAMES[c], { size: 0.5 }); lab.position.set(X0 - 1.9, 0.3, z); g.add(lab);
    const inf = textSprite(`inflection · day ${ti.toFixed(1)}`, { role: "accent", size: 0.3 }); inf.position.set(X0 + ti * KT + 1.7, (p.B_max / Math.E) * KY + 0.55, z); g.add(inf);
    lanes[c] = { g, gm, pm, rm, inst, ring, t: ti };
  });

  const gridPts = []; for (let d = 0; d <= 90; d += 10) gridPts.push(X0 + d * KT, 0.01, -5.8, X0 + d * KT, 0.01, 5.8);
  for (const z of [...LANE, -5.8, 5.8]) gridPts.push(X0, 0.01, z, X0 + 90 * KT, 0.01, z);
  const gm = new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.12 });
  root.add(new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(gridPts, 3)), gm));
  for (const d of [0, 30, 60, 90]) { const s = textSprite(`${d} d`, { role: "mute", size: 0.42 }); s.position.set(X0 + d * KT, 0.05, 6.7); root.add(s); }
  for (const y of [100, 200, 300]) { const s = textSprite(`${y}`, { role: "mute", size: 0.4 }); s.position.set(X0 - 0.7, y * KY, -5.8); root.add(s); }
  const yl = textSprite("mL CH₄ per g VS", { role: "mute", size: 0.4 }); yl.position.set(X0 + 1.3, 7.2, -5.8); root.add(yl);

  let focus = null, show = { g: true, p: true }; const cur = {}; CATS.forEach(c => (cur[c] = 1));
  return {
    group: root, CATS, lanes, setFocus(c) { focus = c; }, setShow(s) { show = s; },
    update(dt, t) {
      gm.color.copy(PAL.ink);
      CATS.forEach(c => { const L = lanes[c], tgt = !focus || focus === c ? 1 : 0.14; cur[c] += (tgt - cur[c]) * Math.min(1, dt * 6);
        L.gm.material.opacity = 0.9 * cur[c] * (show.g ? 1 : 0); L.gm.material.color.copy(PAL.mute);
        L.pm.material.opacity = cur[c] * (show.p ? 1 : 0); L.pm.material.color.copy(PAL.accent); L.pm.visible = show.p;
        L.rm.opacity = 0.035 * cur[c] * (show.p ? 1 : 0); L.rm.color.copy(PAL.accent);
        L.inst.forEach(im => { im.material.opacity = Math.max(0.2, cur[c]); im.material.color.copy(PAL[REP[im.userData.rep]]); });
        L.ring.material.color.copy(PAL.accent); L.ring.scale.setScalar(1 + Math.sin(t * 2.4 + L.t) * 0.12); });
    },
  };
}
