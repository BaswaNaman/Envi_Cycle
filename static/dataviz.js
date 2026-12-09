import { THREE, PAL, textSprite } from "./core.js";

const INGESTED = { "2": "ds2", "5": "ds5", "6": "ds6" };

// Core = combined dataset; ingested catalogue entries feed it, the rest orbit unused as thin wire spheres.
export function buildData(D) {
  const root = new THREE.Group(), nodes = [], pick = [];
  const core = new THREE.Mesh(new THREE.SphereGeometry(1.15, 64, 48), new THREE.MeshStandardMaterial({ color: PAL.ink, roughness: 0.55, metalness: 0.1 })); root.add(core);
  const rings = [0, 1, 2].map(i => { const r = new THREE.Mesh(new THREE.TorusGeometry(1.65 + i * 0.28, 0.008, 6, 120), new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.35 })); r.rotation.set(1.2 + i * 0.5, i * 0.6, 0); r.userData.noShadow = true; root.add(r); return r; });
  const lab = textSprite("5,611 rows", { size: 0.42 }); lab.position.set(0, -2.0, 0); root.add(lab);

  D.catalog.forEach((d, i) => {
    const ds = INGESTED[d.rank], on = !!ds, rows = D.rows[ds] || 0;
    const ringR = on ? 3.6 : 5 + (i % 3) * 0.9, a = (i / D.catalog.length) * 6.283 + (on ? 0 : 0.4), y = on ? 0 : ((i % 5) - 2) * 0.7, size = on ? 0.14 + Math.log10(rows) * 0.1 : 0.15;
    const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(size, on ? 4 : 1), on ? new THREE.MeshStandardMaterial({ color: PAL.accent, roughness: 0.4 }) : new THREE.MeshBasicMaterial({ color: PAL.mute, wireframe: true, transparent: true, opacity: 0.6 }));
    const n = { mesh, on, a, ringR, y, sp: 0.1 + (on ? 0.04 : 0.015 + (i % 4) * 0.01), info: d, ds, rows }; if (!on) mesh.userData.noShadow = true;
    root.add(mesh); nodes.push(n); pick.push(mesh); mesh.userData.node = n;
    if (on) { const s = textSprite(`${ds} · ${rows.toLocaleString()} rows`, { size: 0.28 }); mesh.add(s); s.position.set(0, size + 0.42, 0); }
  });
  const ing = nodes.filter(n => n.on), lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.3 })); root.add(lines);
  const NPK = 60, pk = new THREE.BufferGeometry(); pk.setAttribute("position", new THREE.BufferAttribute(new Float32Array(NPK * 3), 3));
  const pkP = new THREE.Points(pk, new THREE.PointsMaterial({ color: PAL.accent, size: 0.07, transparent: true, depthWrite: false })); pkP.frustumCulled = false; root.add(pkP);
  return {
    group: root, pick,
    update(dt, t) {
      core.rotation.y += dt * 0.12; core.material.color.copy(PAL.ink); rings.forEach((r, i) => { r.rotation.z += dt * (0.12 + i * 0.05); r.material.color.copy(PAL.ink); });
      nodes.forEach(n => { const a = n.a + t * n.sp; n.mesh.position.set(Math.cos(a) * n.ringR, n.y + Math.sin(t * 0.7 + n.a) * 0.12, Math.sin(a) * n.ringR); if (n.on) n.mesh.material.color.copy(PAL.accent); else n.mesh.material.color.copy(PAL.mute); });
      const lp = []; ing.forEach(n => lp.push(0, 0, 0, n.mesh.position.x, n.mesh.position.y, n.mesh.position.z));
      lines.geometry.setAttribute("position", new THREE.Float32BufferAttribute(lp, 3)); lines.material.color.copy(PAL.ink);
      const arr = pk.attributes.position.array; for (let i = 0; i < NPK; i++) { const n = ing[i % ing.length], u = 1 - ((t * 0.3 + i / NPK) % 1), p = n.mesh.position; arr.set([p.x * u, p.y * u, p.z * u], i * 3); }
      pk.attributes.position.needsUpdate = true; pkP.material.color.copy(PAL.accent);
    },
  };
}
