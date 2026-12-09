import { THREE, PAL, U, setDrawing, tintLines, redrawSprites, shade, clamp, lerp } from "./core.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { simulate, mix, equivalents } from "./sim.js";
import { buildDigester } from "./digester.js";
import { buildResults } from "./results.js";
import { buildScience } from "./science.js";
import { buildData } from "./dataviz.js";
import { buildLaptop } from "./laptop.js";

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const fmt = (v, d = 2) => v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const D = await (await fetch("data.json")).json();
await Promise.race([Promise.all(["500 20px Gambetta", "600 20px Gambetta", "400 20px Switzer", "500 20px Switzer", "600 20px Switzer"].map(f => document.fonts.load(f).catch(() => 0))), new Promise(r => setTimeout(r, 3000))]);

// ------------------------------------------------------------------ renderer, light, post
const canvas = $("#gl"), renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
const DPR = Math.min(devicePixelRatio, innerWidth < 860 ? 1.25 : 1.75);
renderer.setPixelRatio(DPR); renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.NoToneMapping;           // keeps the paper background exactly the page colour
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(); scene.background = PAL.bg.clone(); scene.fog = new THREE.Fog(PAL.bg.clone(), 55, 170);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.38;
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.1, 400);

const hemi = new THREE.HemisphereLight(0xffffff, 0x9c968a, 0.5); scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff3e2, 1.35); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -15, right: 15, top: 15, bottom: -15, near: 1, far: 60 }); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03; scene.add(sun, sun.target);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(500, 160), new THREE.ShadowMaterial({ opacity: 0.2 })); floor.rotation.x = -Math.PI / 2; floor.position.set(60, 0, 0); floor.receiveShadow = true; scene.add(floor);

const rt = new THREE.WebGLRenderTarget(innerWidth * DPR, innerHeight * DPR, { type: THREE.HalfFloatType, samples: 4 });
const composer = new EffectComposer(renderer, rt); composer.setPixelRatio(DPR); composer.setSize(innerWidth, innerHeight);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.2, 0.4, 1.45); composer.addPass(bloom);   // threshold > 1: only the HDR flame glows
composer.addPass(new OutputPass());

const dig = buildDigester(), res = buildResults(), sci = buildScience(D), dat = buildData(D), lap = buildLaptop();
res.group.position.x = 30; sci.group.position.x = 60; dat.group.position.x = 90; lap.group.position.set(120, 0, 0.2); lap.group.scale.setScalar(1.55); lap.group.rotation.y = -0.18;
scene.add(dig.group, res.group, sci.group, dat.group, lap.group);
[dig, res, sci, dat, lap].forEach(o => shade(o.group));

// ------------------------------------------------------------------ state + simulation
const S = { mode: "single", wi: 0, fr: [20, 20, 20, 20, 20], kg: 50, days: 30, avgT: 35, varT: 2, day: 0, playing: false, assemble: 0 };
const V = { rate: 0, infl: 0, tempN: 0.5, left: 1 };
let sim, eq, peak = 1, vsIn = 1, cubeKey = "x0";
const norm = () => { const t = S.fr.reduce((a, b) => a + b, 0) || 1; return S.fr.map(v => v / t); };
function recompute() {
  const p = S.mode === "single" ? D.waste[S.wi] : mix(D.waste, norm());
  vsIn = S.kg * p.vs_fraction; sim = simulate(p, vsIn, S.days, S.avgT, S.varT, D.consts); S.p = p;
  eq = equivalents(sim.tb, sim.te, D.consts); peak = Math.max(...sim.rows.map(r => r.biogas), 1e-9);
  S.day = Math.min(S.day, S.days); $("#rDay").max = S.days; $("#hOf").textContent = "/ " + S.days;
  cubeKey = `${S.mode}${S.wi}${S.fr.join()}`; res.set(eq); tick(); drawSpark(); fillTable(); sliderFill();
}
const rowAt = d => sim.rows[Math.max(0, Math.min(sim.rows.length - 1, Math.ceil(d) - 1))];
const cumTo = d => { let c = 0; for (const r of sim.rows) { if (r.day <= Math.floor(d)) c += r.biogas; else { c += r.biogas * (d - Math.floor(d)); break; } } return c; };
const tk = { E: 0, B: 0, M: 0, L: 0, P: 0, C: 0 };
function tick() {
  gsap.to(tk, { E: sim.te, B: sim.tb, M: sim.tm, L: eq.lpg, P: eq.phones, C: eq.cooking, duration: 1.4, ease: "expo.out", overwrite: true, onUpdate() {
    $("#bE").textContent = fmt(tk.E); $("#bB").textContent = fmt(tk.B); $("#bM").textContent = fmt(tk.M);
    $("#vLpg").textContent = fmt(tk.L); $("#vPhone").textContent = fmt(tk.P, 0); $("#vCook").textContent = fmt(tk.C, 1); } });
}

// ------------------------------------------------------------------ controls
const chips = $("#single"), mixers = $("#mixed");
D.waste.forEach((w, i) => { const b = document.createElement("button"); b.className = "chip" + (i === 0 ? " on" : ""); b.style.setProperty("--c", dig.wasteColors[i]); b.innerHTML = `<i></i>${w.name.replace(" Waste", "")}`;
  b.onclick = () => { S.wi = i; $$("#single .chip").forEach((c, j) => c.classList.toggle("on", j === i)); S.day = 0; recompute(); }; chips.appendChild(b); });
mixers.innerHTML = `<div class="mixbar" id="mbar"></div>` + D.waste.map((w, i) => `<div class="mx"><span>${w.name.replace(" Waste", "")}</span><input type="range" min="0" max="100" value="20" data-i="${i}"><output>20%</output></div>`).join("");
mixers.querySelectorAll("input").forEach(r => r.oninput = () => { S.fr[+r.dataset.i] = +r.value; mixUI(); recompute(); });
function mixUI() { const n = norm(); $("#mbar").innerHTML = n.map((f, i) => `<span style="width:${f * 100}%;background:${dig.wasteColors[i]}"></span>`).join(""); mixers.querySelectorAll("output").forEach((o, i) => o.textContent = Math.round(n[i] * 100) + "%"); }
mixUI();
$$("#mode button").forEach(b => b.onclick = () => { S.mode = b.dataset.m; $$("#mode button").forEach(x => x.classList.toggle("on", x === b)); chips.classList.toggle("hide", S.mode !== "single"); mixers.classList.toggle("hide", S.mode !== "mixed"); S.day = 0; recompute(); });
const kgOf = v => Math.round(Math.pow(10, 4.3 * v / 1000)), vOf = kg => 1000 * Math.log10(kg) / 4.3;
$("#rKg").value = vOf(50);
$("#rKg").oninput = e => { S.kg = Math.min(S.mode === "single" ? 10000 : 20000, Math.max(1, kgOf(+e.target.value))); $("#oKg").textContent = S.kg.toLocaleString() + " kg"; recompute(); };
$("#rDays").oninput = e => { S.days = +e.target.value; $("#oDays").textContent = S.days + " days"; recompute(); };
$("#rT").oninput = e => { S.avgT = +e.target.value; $("#oT").textContent = S.avgT.toFixed(1) + " °C"; recompute(); };
$("#rV").oninput = e => { S.varT = +e.target.value; $("#oV").textContent = S.varT.toFixed(1) + " °C"; recompute(); };
$("#rDay").oninput = e => { S.day = +e.target.value; S.playing = false; $("#play").textContent = "Play"; };
$("#play").onclick = () => { if (!S.playing && S.day >= S.days - 0.01) S.day = 0; S.playing = !S.playing; $("#play").textContent = S.playing ? "Pause" : "Play"; };
function sliderFill() { $$("input[type=range]").forEach(r => r.style.setProperty("--p", ((r.value - r.min) / (r.max - r.min)) * 100 + "%")); }
document.addEventListener("input", sliderFill);

const spark = $("#spark"), sx = spark.getContext("2d"), css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function drawSpark() {
  const w = spark.width, h = spark.height; sx.clearRect(0, 0, w, h); const n = sim.rows.length, bw = w / n, ink = "#" + PAL.ink.getHexString(), acc = "#" + PAL.accent.getHexString();
  sim.rows.forEach((r, i) => { const bh = Math.max(1, (r.biogas / peak) * (h - 6)), cur = Math.ceil(S.day) === i + 1 && S.day > 0;
    sx.fillStyle = cur ? acc : i + 1 <= S.day ? ink : "rgba(128,124,116,.28)"; sx.fillRect(i * bw + bw * 0.18, h - bh, Math.max(1, bw * 0.64), bh); });
}
function fillTable() { $("#tbl").innerHTML = "<tr><th>Day</th><th>Temp °C</th><th>Biogas m³</th><th>Methane m³</th><th>Energy kWh</th></tr>" + sim.rows.map(r => `<tr><td>${r.day}</td><td>${r.T.toFixed(1)}</td><td>${r.biogas.toFixed(4)}</td><td>${r.methane.toFixed(4)}</td><td>${r.energy.toFixed(4)}</td></tr>`).join(""); }
$("#tTable").onclick = () => $("#modal").classList.remove("hide"); $("#mx").onclick = () => $("#modal").classList.add("hide");
$("#csv").onclick = () => { const t = "Day,Temperature (C),Biogas (m3),Methane (m3),Energy (kWh)\n" + sim.rows.map(r => [r.day, r.T, r.biogas, r.methane, r.energy].join(",")).join("\n"); const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([t], { type: "text/csv" })); a.download = "envi-cycle-simulation.csv"; a.click(); };

const treat = $("#treat"); [["all", "All"], ["pdf_untreated", "Untreated"], ["pdf_70", "70 °C"], ["pdf_120", "120 °C"], ["pdf_180", "180 °C"]].forEach(([k, n], i) => { const b = document.createElement("button"); b.className = "chip" + (i === 0 ? " on" : ""); b.textContent = n;
  b.onclick = () => { sci.setFocus(k === "all" ? null : k); $$("#treat .chip").forEach(c => c.classList.toggle("on", c === b)); }; treat.appendChild(b); });
const showS = { g: true, p: true }; $("#sG").onclick = e => { showS.g = !showS.g; e.target.classList.toggle("on", showS.g); sci.setShow(showS); }; $("#sP").onclick = e => { showS.p = !showS.p; e.target.classList.toggle("on", showS.p); sci.setShow(showS); };
const O = D.metrics.overall, rows = [["Gompertz", O.modified_gompertz, "var(--mute)"], ["ANN", O.ann_baseline, "var(--accent2)"], ["PINN", O.pinn_model, "var(--accent)"]];
$("#bars").innerHTML = `<div class="k" style="margin-bottom:2px">Test R² · MAE (mL CH₄/g VS)</div>` + rows.map(([n, m, c]) => `<div class="bar" style="--c:${c}"><span>${n}</span><i><s data-w="${((m.r2 - 0.9) / 0.1) * 100}"></s></i><b>${m.r2.toFixed(3)} · ${m.mae.toFixed(1)}</b></div>`).join("");
$("#checks").innerHTML = D.checks.map(([, n], i) => `<li style="transition-delay:${i * 70}ms">${n}</li>`).join("");

// ------------------------------------------------------------------ themes
const THEMES = {
  paper: { bg: "#e8e4dc", surface: "#f4f1ea", ink: "#101113", mute: "#4d4a44", accent: "#9c4522", accent2: "#2b5560" },
  night: { bg: "#121416", surface: "#1c1f23", ink: "#f3efe7", mute: "#b4b1a8", accent: "#eab27a", accent2: "#9ccbcd" },
  moss: { bg: "#dfe4da", surface: "#eef1e8", ink: "#0e1710", mute: "#3f4a3c", accent: "#2c5a3f", accent2: "#8a4a26" },
};
function applyTheme(name, instant) {
  const T = THEMES[name], r = document.documentElement.style;
  for (const k in T) { r.setProperty("--" + k, T[k]); const c = new THREE.Color(T[k]); if (instant) PAL[k].copy(c); else gsap.to(PAL[k], { r: c.r, g: c.g, b: c.b, duration: 0.7, ease: "power2.out", onUpdate: () => { redrawSprites(); tintLines(); drawSpark(); } }); }
  document.documentElement.dataset.theme = name; if (instant) { redrawSprites(); tintLines(); }
}
$$(".sw").forEach(b => b.onclick = () => { $$(".sw").forEach(x => x.classList.toggle("on", x === b)); applyTheme(b.dataset.th); });

// ------------------------------------------------------------------ drawing / halftone / export
let drawing = false, half = false;
$("#tDraw").onclick = e => { drawing = !drawing; e.target.classList.toggle("on", drawing); [dig, res, sci, dat, lap].forEach(o => setDrawing(o.group, drawing)); floor.visible = !drawing; };
$("#tHalf").onclick = e => { half = !half; e.target.classList.toggle("on", half); document.body.classList.toggle("half", half); };
const hc = $("#half"), hx = hc.getContext("2d"), small = document.createElement("canvas"), smx = small.getContext("2d", { willReadFrequently: true });
function drawHalftone() {
  const cell = 9, cols = Math.floor(innerWidth / cell), rws = Math.floor(innerHeight / cell);
  if (small.width !== cols || hc.width !== innerWidth) { small.width = cols; small.height = rws; hc.width = innerWidth; hc.height = innerHeight; }
  smx.drawImage(canvas, 0, 0, cols, rws); const px = smx.getImageData(0, 0, cols, rws).data, hb = parseInt(PAL.bg.getHexString(), 16), bgL = (0.3 * (hb >> 16 & 255) + 0.59 * (hb >> 8 & 255) + 0.11 * (hb & 255)) / 255;   // sRGB, same space as the pixels
  hx.fillStyle = "#" + PAL.bg.getHexString(); hx.fillRect(0, 0, hc.width, hc.height); hx.fillStyle = "#" + PAL.ink.getHexString();
  for (let y = 0; y < rws; y++) for (let x = 0; x < cols; x++) { const i = (y * cols + x) * 4, l = (0.3 * px[i] + 0.59 * px[i + 1] + 0.11 * px[i + 2]) / 255, d = clamp(Math.abs(l - bgL) * 1.7), r = d * cell * 0.56;
    if (r > 0.4) { hx.beginPath(); hx.arc(x * cell + cell / 2 + (y % 2 ? cell / 4 : 0), y * cell + cell / 2, r, 0, 6.283); hx.fill(); } }
}
$("#tExport").onclick = () => { composer.render(); const c = document.createElement("canvas"); c.width = 1200; c.height = 760; const x = c.getContext("2d"), hex = k => "#" + PAL[k].getHexString();
  x.fillStyle = hex("bg"); x.fillRect(0, 0, 1200, 760); const src = canvas, r = Math.max(1200 / src.width, 520 / src.height); x.save(); x.beginPath(); x.rect(0, 0, 1200, 520); x.clip(); x.drawImage(src, (1200 - src.width * r) / 2, (520 - src.height * r) / 2, src.width * r, src.height * r); x.restore();
  x.fillStyle = hex("ink"); x.fillRect(48, 548, 1104, 1);
  x.fillStyle = hex("mute"); x.font = "500 15px Switzer, sans-serif"; x.fillText(`${S.mode === "single" ? D.waste[S.wi].name.toUpperCase() : "MIXED WASTE"}  ·  ${S.kg.toLocaleString()} KG  ·  ${S.days} DAYS`, 48, 584);
  x.fillStyle = hex("ink"); x.font = "500 110px Gambetta, serif"; x.fillText(fmt(sim.te), 48, 684); const w = x.measureText(fmt(sim.te)).width; x.font = "500 22px Switzer, sans-serif"; x.fillStyle = hex("accent"); x.fillText("kWh", 60 + w, 684);
  x.fillStyle = hex("ink"); x.font = "500 26px Gambetta, serif"; x.fillText(`${fmt(sim.tb)} m³ biogas  ·  ${fmt(eq.lpg)} LPG cylinders  ·  ${fmt(eq.phones, 0)} phone charges`, 560, 684);
  x.fillStyle = hex("mute"); x.font = "500 13px Switzer, sans-serif"; x.fillText("ENVI CYCLE", 48, 730);
  const a = document.createElement("a"); a.href = c.toDataURL("image/png"); a.download = "envi-cycle-result.png"; a.click(); };

// ------------------------------------------------------------------ scroll -> camera flight (6 chapters)
const KEYS = [[[0.5, 3.9, 19], [1.2, 2.3, 0]], [[4.2, 3.6, 13.2], [1.2, 2.3, 0]], [[30, 3.6, 15.4], [30, 1.5, 0]], [[73.4, 9.5, 22], [60, 2.4, 0]], [[88, 4.6, 14.5], [90, 0, 0]], [[120.2, 3.3, 10.2], [120.6, 1.6, 0]]];
const posC = new THREE.CatmullRomCurve3(KEYS.map(k => new THREE.Vector3(...k[0]))), tgtC = new THREE.CatmullRomCurve3(KEYS.map(k => new THREE.Vector3(...k[1])));
const NCH = KEYS.length, secs = [0, 1, 2, 3, 4, 5].map(i => $("#c" + i));
let idxS = 0, idx = 0, activeCh = -1, shiftS = 0;
function chapterIndex() {
  const y = scrollY + innerHeight * 0.5, mids = secs.map(s => s.offsetTop + s.offsetHeight * 0.45);
  if (y <= mids[0]) return 0; for (let i = 0; i < mids.length - 1; i++) if (y < mids[i + 1]) return i + (y - mids[i]) / (mids[i + 1] - mids[i]);
  return mids.length - 1;
}
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3();
const proj = (el, v) => { tmp2.copy(v).project(camera); el.style.left = (tmp2.x * 0.5 + 0.5) * innerWidth + "px"; el.style.top = (-tmp2.y * 0.5 + 0.5) * innerHeight + "px"; };

// ------------------------------------------------------------------ nozzle: click = ignite, drag = move
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(9, 9), tip = $("#tip"); let mx = 0, my = 0;
addEventListener("pointermove", e => { mx = e.clientX; my = e.clientY; mouse.set((mx / innerWidth) * 2 - 1, -(my / innerHeight) * 2 + 1); });
const plane = new THREE.Plane(), hitP = new THREE.Vector3(), drag = { on: false, moved: 0, sx: 0, sy: 0 };
const canGrab = () => activeCh <= 1 && S.assemble > 0.95;
const overNozzle = () => { ray.setFromCamera(mouse, camera); return ray.intersectObject(dig.nozzleHit, false).length > 0; };
addEventListener("pointerdown", e => {
  if (!canGrab() || e.target.closest?.(".panel,.nav,button,a,input,summary,#modal")) return;
  mouse.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  if (overNozzle()) { drag.on = true; drag.moved = 0; drag.sx = e.clientX; drag.sy = e.clientY; document.body.classList.add("dragging"); }
});
const endDrag = () => { drag.on = false; document.body.classList.remove("dragging"); };
addEventListener("pointercancel", endDrag); addEventListener("blur", endDrag);
addEventListener("pointermove", e => {
  if (!drag.on) return; if (e.buttons === 0 && e.isTrusted) return endDrag();   // released outside the window
  drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy));
  if (drag.moved > 6) { ray.setFromCamera(mouse, camera); plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(tmp).clone(), dig.nozzle); if (ray.ray.intersectPlane(plane, hitP)) dig.moveNozzle(hitP); }
});
addEventListener("pointerup", () => { if (!drag.on) return; const moved = drag.moved; endDrag();
  if (moved <= 6) { dig.toggleIgnite(); if (dig.state.ignited && S.day < 0.01 && !S.playing) $("#play").click(); } });
const chip = $("#lFlame");
function flameChip() {
  const st = dig.state, row = S.day > 0.001 ? rowAt(S.day) : null, gas = Math.max(V.infl, V.rate), show = canGrab() && st.ignited && st.burn > 0.9;
  chip.classList.toggle("on", show); if (!show) return;
  chip.innerHTML = gas < 0.015 ? `<b>No methane yet</b><span>press Play to generate some</span>` : `<b>${(row ? row.methane : 0).toFixed(3)} m³</b><span>CH₄ burning today · ${(row ? row.energy : 0).toFixed(2)} kWh</span>`;
  proj(chip, tmp.copy(dig.nozzle).add(new THREE.Vector3(0, 2.3, 0)));
  chip.style.top = Math.max(110, Math.min(innerHeight - 20, parseFloat(chip.style.top))) + "px"; chip.style.left = Math.max(130, Math.min(innerWidth - 130, parseFloat(chip.style.left))) + "px";
}
function hoverTip() {
  if (canGrab() && !drag.on) { dig.hover = overNozzle(); document.body.style.cursor = dig.hover ? "grab" : ""; } else if (!drag.on) { dig.hover = false; document.body.style.cursor = ""; }
  if (activeCh !== 4) { tip.style.opacity = 0; return; }
  ray.setFromCamera(mouse, camera); const hit = ray.intersectObjects(dat.pick, false)[0];
  if (hit) { const n = hit.object.userData.node; tip.innerHTML = `<b>#${n.info.rank} · ${n.info.title}</b><span>${n.info.repo} · ${n.on ? n.ds + " ingested · " + n.rows.toLocaleString() + " rows" : "not ingested"} · ${n.info.suit}</span>`; tip.style.left = Math.min(mx + 16, innerWidth - 320) + "px"; tip.style.top = my + 16 + "px"; tip.style.opacity = 1; } else tip.style.opacity = 0;
}
const MK = [["#mHopper", "hopper"], ["#mDome", "dome"], ["#mTank", "tank"], ["#mHose", "hose"]];
function annotations() {
  if (activeCh !== 1) return; const A = dig.anchors();
  MK.forEach(([s, k]) => proj($(s), A[k]));
  $("#kHop").textContent = S.kg.toLocaleString() + " kg"; $("#kDome").textContent = cumTo(S.day).toFixed(2) + " m³"; $("#kTank").textContent = (S.day > 0.001 ? rowAt(S.day).T : S.avgT).toFixed(0) + " °C";
}

// ------------------------------------------------------------------ loop
const wcum = () => { const n = norm(); let c = 0; return n.map(v => (c += v)); };
const pickWaste = i => { const c = wcum(), r = ((i * 0.6180339) % 1); return Math.max(0, c.findIndex(x => r < x)); };
let last = performance.now(), t = 0, frame = 0;
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now; t += dt; U.time.value = t; frame++;
  if (S.playing) { S.day = Math.min(S.days, S.day + dt * (S.days / 12)); if (S.day >= S.days) { S.playing = false; $("#play").textContent = "Play"; } $("#rDay").value = S.day; sliderFill(); drawSpark(); }
  const row = S.day > 0.001 ? rowAt(S.day) : null, k = 1 - Math.pow(0.0005, dt);
  V.rate = lerp(V.rate, row ? clamp(row.biogas / peak) : 0, k); V.infl = lerp(V.infl, sim.tb ? cumTo(S.day) / sim.tb : 0, k);
  V.tempN = lerp(V.tempN, clamp(((row ? row.T : S.avgT) - 10) / 45), k); V.left = lerp(V.left, Math.exp(-S.p.decay_rate * S.day), k);
  $("#hDay").textContent = Math.floor(S.day); $("#hToday").textContent = row ? row.biogas.toFixed(2) : "0.00"; $("#hCum").textContent = cumTo(S.day).toFixed(2); $("#hTemp").textContent = row ? row.T.toFixed(0) : S.avgT.toFixed(0);

  idx = chapterIndex(); idxS = lerp(idxS, idx, 1 - Math.pow(0.0008, dt));
  const i = Math.min(NCH - 2, Math.floor(idxS)), f = idxS - i, u = (i + sstep(0.2, 0.8, f)) / (NCH - 1);
  const ch = Math.round(clamp(idx, 0, NCH - 1)); if (ch !== activeCh) { activeCh = ch; document.body.className = document.body.className.replace(/ch-\d/, "") + " ch-" + ch; if (ch === 1 && S.day === 0 && !S.playing) setTimeout(() => $("#play").click(), 700); lap.setOpen(ch === 5 ? 1 : 0); }
  const narrow = innerWidth < 860, zoom = narrow ? 1.5 : 1;
  posC.getPoint(u, tmp); tgtC.getPoint(u, tmp2); const dirv = tmp.clone().sub(tmp2).multiplyScalar(zoom);
  if (u < 0.01) dirv.applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.sin(t * 0.22) * 0.35);
  camera.position.copy(tmp2).add(dirv); if (narrow) camera.position.y += 0.5; camera.lookAt(tmp2);
  const panelOn = !narrow && (ch === 1 || ch === 3 || ch === 4 || ch === 5); shiftS = lerp(shiftS, panelOn ? 0.15 : !narrow ? (ch === 0 ? 0.3 : ch === 2 ? 0.14 : 0) : 0, 0.06);
  camera.setViewOffset(innerWidth, innerHeight, -innerWidth * shiftS, narrow ? innerHeight * 0.1 : 0, innerWidth, innerHeight);

  sun.target.position.set(tmp2.x, 0, 0); sun.position.set(tmp2.x + 7, 15, 10); sun.target.updateMatrixWorld();
  scene.background.copy(PAL.bg); scene.fog.color.copy(PAL.bg); floor.material.color.copy(PAL.ink); floor.material.opacity = 0.16;

  dig.update({ assemble: S.assemble, gas: Math.max(V.infl, V.rate), rate: V.rate, infl: V.infl, tempN: V.tempN, left: V.left, kg: S.kg, cubeKey, cubeWaste: i2 => S.mode === "single" ? S.wi : pickWaste(i2) }, dt, t);
  [[dig, 0], [res, 30], [sci, 60], [dat, 90], [lap, 120]].forEach(([o, x]) => o.group.visible = Math.abs(tmp2.x - x) < 36);   // only draw the chapter we are in
  if (Math.abs(camera.position.x - 30) < 45) res.update(dt, t); if (Math.abs(camera.position.x - 60) < 45) sci.update(dt, t); dat.update(dt, t); lap.update(dt);
  if (ch === 2) [["#lLpg", "lpg"], ["#lPhone", "phone"], ["#lCook", "stove"]].forEach(([s, k2]) => proj($(s), tmp.copy(res.anchors[k2]).add(res.group.position)));
  $$(".bar s").forEach(s => s.style.width = ch === 3 ? s.dataset.w + "%" : "0");
  annotations(); hoverTip(); flameChip();
  composer.render(); if (half && frame % 3 === 0) drawHalftone();
}
addEventListener("resize", () => { renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); });
$$('a[href^="#c"]').forEach(a => a.onclick = e => { e.preventDefault(); scrollTo({ top: $(a.getAttribute("href")).offsetTop, behavior: "smooth" }); });

// ------------------------------------------------------------------ boot
applyTheme("paper", true); recompute();
window.__envi = { S, scene, camera, dig, renderer };
requestAnimationFrame(loop);
function countUp() { $$(".stats dd").forEach(b => { const to = +b.dataset.n, d = +(b.dataset.d || 0), o = { v: 0 }; gsap.to(o, { v: to, duration: 2, ease: "expo.out", onUpdate: () => b.textContent = fmt(o.v, d) }); }); }
const pn = { v: 0 }; gsap.to(pn, { v: 100, duration: 1.4, ease: "power2.inOut", onUpdate() { $("#preBar").style.width = pn.v + "%"; },
  onComplete() { gsap.to("#pre", { opacity: 0, duration: 0.8, ease: "power2.out", onComplete: () => $("#pre").remove() });
    gsap.to(S, { assemble: 1, duration: 2.8, ease: "power3.out", delay: 0.2 }); countUp();
    gsap.from([".eyebrow", "h1 span", ".lede", ".stats", ".scrollhint"], { y: 24, opacity: 0, duration: 1.1, ease: "power3.out", stagger: 0.1, delay: 0.3 }); } });
