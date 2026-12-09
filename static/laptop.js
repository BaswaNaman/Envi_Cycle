import { THREE, PAL, edges, clamp } from "./core.js";

// Open-lid laptop mockup (freemockup / ls.graphics idea). The screen shows the project's real evaluation figure.
export function buildLaptop() {
  const root = new THREE.Group(), al = new THREE.MeshStandardMaterial({ color: 0xc8cbcd, metalness: 0.9, roughness: 0.32 });
  const rr = (w, h, r) => { const s = new THREE.Shape(); s.moveTo(-w / 2 + r, -h / 2); s.lineTo(w / 2 - r, -h / 2); s.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + r); s.lineTo(w / 2, h / 2 - r); s.quadraticCurveTo(w / 2, h / 2, w / 2 - r, h / 2); s.lineTo(-w / 2 + r, h / 2); s.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - r); s.lineTo(-w / 2, -h / 2 + r); s.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + r, -h / 2); return s; };
  const slab = (w, d, t, r) => { const g = new THREE.ExtrudeGeometry(rr(w, d, r), { depth: t, bevelEnabled: true, bevelSize: 0.02, bevelThickness: 0.02, bevelSegments: 4, curveSegments: 16 }); g.rotateX(-Math.PI / 2); return g; };
  const W = 3.2, D = 2.2;

  const base = new THREE.Mesh(slab(W, D, 0.07, 0.12), al); edges(base, 30); root.add(base);
  // keyboard deck texture
  const kc = document.createElement("canvas"); kc.width = 1024; kc.height = 704; const kx = kc.getContext("2d");
  kx.fillStyle = "#c8cbcd"; kx.fillRect(0, 0, 1024, 704); kx.fillStyle = "#2a2c2f";
  for (let r = 0; r < 5; r++) for (let c = 0; c < 14; c++) { kx.beginPath(); kx.roundRect(54 + c * 66, 60 + r * 66, 58, 58, 8); kx.fill(); }
  kx.strokeStyle = "#a9adb0"; kx.lineWidth = 3; kx.beginPath(); kx.roundRect(352, 420, 320, 200, 14); kx.stroke();
  const kt = new THREE.CanvasTexture(kc); kt.colorSpace = THREE.SRGBColorSpace; kt.anisotropy = 8;
  const deck = new THREE.Mesh(new THREE.PlaneGeometry(W - 0.2, D - 0.2), new THREE.MeshStandardMaterial({ map: kt, roughness: 0.6, metalness: 0.3 })); deck.rotation.x = -Math.PI / 2; deck.position.y = 0.092; deck.userData.noShadow = true; root.add(deck);

  // lid hinged at the back edge
  const hinge = new THREE.Group(); hinge.position.set(0, 0.09, -D / 2); root.add(hinge);
  const lid = new THREE.Mesh(slab(W, D, 0.05, 0.12), al); lid.position.set(0, 0, D / 2); edges(lid, 30); hinge.add(lid);
  const sc = document.createElement("canvas"); sc.width = 1536; sc.height = 1056; const sx = sc.getContext("2d");
  const st = new THREE.CanvasTexture(sc); st.colorSpace = THREE.SRGBColorSpace; st.anisotropy = 8;
  const paint = img => {
    sx.fillStyle = "#f6f4ef"; sx.fillRect(0, 0, 1536, 1056);
    sx.fillStyle = "#1a1b1d"; sx.font = "500 40px Gambetta, serif"; sx.fillText("Actual vs predicted cumulative biomethane", 70, 92);
    sx.fillStyle = "#77746d"; sx.font = "400 22px Switzer, sans-serif"; sx.fillText("final_model_report.pdf  ·  held-out replicate R3  ·  Gompertz, ANN, PINN", 70, 132);
    if (img) { const w = 1396, h = w * img.height / img.width; sx.drawImage(img, 70, 170, w, Math.min(h, 820)); }
    st.needsUpdate = true;
  };
  paint(null); const img = new Image(); img.onload = () => paint(img); img.src = "figure.png";
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(W - 0.24, D - 0.24), new THREE.MeshBasicMaterial({ map: st })); screen.rotation.x = Math.PI / 2; screen.position.set(0, -0.036, D / 2); screen.userData.noShadow = true; hinge.add(screen);
  const bezel = new THREE.Mesh(new THREE.PlaneGeometry(W - 0.1, D - 0.1), new THREE.MeshBasicMaterial({ color: 0x111214 })); bezel.rotation.x = Math.PI / 2; bezel.position.set(0, -0.034, D / 2); bezel.userData.noShadow = true; hinge.add(bezel);

  let open = 0;
  return { group: root, setOpen(v) { open = clamp(v); }, update(dt) { const a = -open * 1.82; hinge.rotation.x += (a - hinge.rotation.x) * Math.min(1, dt * 3.2); } };
}
