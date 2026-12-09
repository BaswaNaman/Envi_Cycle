import { THREE, PAL, U, NOISE, edges, textSprite, clamp, lerp } from "./core.js";

const WASTE_COLORS = ["#b99a4a", "#b4604f", "#6f8f5a", "#d8d2c2", "#7a5a40"];
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const steel = (c = 0x9aa0a4) => new THREE.MeshStandardMaterial({ color: c, metalness: 0.7, roughness: 0.42 });

export function buildDigester() {
  const root = new THREE.Group(), parts = [];
  const part = (obj, dir, dist) => { obj.userData.home = obj.position.clone(); parts.push({ obj, dir, dist }); root.add(obj); return obj; };

  // ---- concrete base
  const base = new THREE.Group();
  const slab = new THREE.Mesh(new THREE.CylinderGeometry(2.75, 2.95, 0.3, 80), new THREE.MeshStandardMaterial({ color: 0x9d988e, roughness: 0.95 }));
  slab.position.y = 0.15; edges(slab); base.add(slab); part(base, V(0, -1, 0), 3);

  // ---- tank: cutaway glass shell, steel hoops, sludge, digestate, mixer, bubbles
  const tank = new THREE.Group(); root.add(tank);
  const shell = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.2, 3.6, 72, 1, true, 0.6, Math.PI * 2 - 1.2),
    new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.06, metalness: 0, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 1.6 }));
  shell.position.y = 2.1; shell.userData.noShadow = true; edges(shell, 30); tank.add(shell);
  for (const y of [0.6, 1.6, 2.6, 3.6]) { const h = new THREE.Mesh(new THREE.TorusGeometry(2.22, 0.035, 10, 110), steel()); h.rotation.x = Math.PI / 2; h.position.y = y; edges(h, 60); tank.add(h); }
  const sludge = new THREE.Mesh(new THREE.CylinderGeometry(2.1, 2.1, 1, 56), new THREE.MeshStandardMaterial({ color: 0x57432f, roughness: 0.95 }));
  edges(sludge, 30); sludge.userData.noShadow = true; tank.add(sludge);

  const liqMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { uTime: U.time, uDeep: { value: new THREE.Color("#4c5632") }, uLight: { value: new THREE.Color("#8d9a5a") }, uAct: { value: 0 }, uTemp: { value: 0.5 } },
    vertexShader: `varying vec3 vW,vN;void main(){vec4 w=modelMatrix*vec4(position,1.);vW=w.xyz;vN=normalize(mat3(modelMatrix)*normal);gl_Position=projectionMatrix*viewMatrix*w;}`,
    fragmentShader: `${NOISE}uniform float uTime,uAct,uTemp;uniform vec3 uDeep,uLight;varying vec3 vW,vN;
      void main(){vec3 p=vW*vec3(.8,.6,.8);float sw=fbm3(p+vec3(0.,-uTime*(.05+uAct*.3),0.)+fbm3(p*1.6+uTime*.05)*1.1);
        vec3 c=mix(uDeep,uLight,smoothstep(.25,.95,sw)*.8);c=mix(c,c*vec3(1.14,.98,.74),uTemp*.55);
        gl_FragColor=vec4(c+pow(1.-abs(normalize(vN).y),2.)*.05,.92);}`,
  });
  const liquid = new THREE.Mesh(new THREE.CylinderGeometry(2.14, 2.14, 2.6, 72), liqMat);
  liquid.position.y = 1.7; liquid.renderOrder = 2; liquid.userData.noShadow = true; edges(liquid, 30); tank.add(liquid);

  const mixer = new THREE.Group();
  mixer.add(new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 3.4, 14), steel(0xcdd2d4)));
  for (const y of [-0.9, 0.3]) { const b = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.06, 0.26), steel(0xcdd2d4)); b.position.y = y; mixer.add(b); }
  mixer.position.y = 1.9; tank.add(mixer);

  const NB = 220, bubMat = new THREE.MeshStandardMaterial({ color: 0xf4f1e6, roughness: 0.2, transparent: true, opacity: 0.75 });
  const bubbles = new THREE.InstancedMesh(new THREE.SphereGeometry(0.045, 10, 10), bubMat, NB);
  const bd = Array.from({ length: NB }, () => { const r = Math.sqrt(Math.random()) * 1.9, a = Math.random() * 6.283; return { x: Math.cos(a) * r, z: Math.sin(a) * r, s: 0.5 + Math.random(), ph: Math.random(), sz: 0.5 + Math.random() }; });
  bubbles.frustumCulled = false; bubbles.userData.noShadow = true; tank.add(bubbles);
  part(tank, V(0, 0.4, 0), 0); tank.userData.home = tank.position.clone();

  // ---- gas holder: translucent membrane that inflates with stored gas
  const dome = new THREE.Mesh(new THREE.SphereGeometry(2.2, 72, 36, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshPhysicalMaterial({ color: 0xd3dac6, roughness: 0.65, transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 0.35 }));
  dome.position.y = 3.9; dome.userData.noShadow = true; edges(dome, 15); part(dome, V(0, 1, 0), 6);

  // ---- feed hopper + inlet
  const hopper = new THREE.Group();
  const fun = new THREE.Mesh(new THREE.CylinderGeometry(1, 0.28, 1.2, 40, 1, true), Object.assign(steel(0xc4c8cb), { side: THREE.DoubleSide }));
  fun.position.set(-4.3, 4.4, 0); edges(fun); hopper.add(fun);
  const inPipe = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3([V(-4.3, 3.8, 0), V(-4.3, 2.8, 0), V(-3.4, 2.5, 0), V(-2.2, 2.4, 0)]), 40, 0.14, 14), steel(0x8f969a));
  edges(inPipe); hopper.add(inPipe); part(hopper, V(-1, 1, 0), 6);

  // ---- methane hose + nozzle + flame (click nozzle to ignite, drag to move)
  const PORT = V(1.9, 4.0, 0), HOSE_LEN = 9.5, nozzle = V(4.8, 1.3, 0);
  let gasCurve = null, dirty = true;
  const burner = new THREE.Group();
  const hoseMat = new THREE.MeshStandardMaterial({ color: 0x2b2d30, roughness: 0.55, metalness: 0.25 });
  const hu = { uBurn: { value: 0 }, uTime: U.time, uHot: { value: new THREE.Color(1.0, 0.72, 0.45) } };
  hoseMat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, hu);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec2 hUv;").replace("#include <begin_vertex>", "#include <begin_vertex>\nhUv=uv;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec2 hUv;uniform float uBurn,uTime;uniform vec3 uHot;")
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
        float fr=1.-smoothstep(0.,.05,hUv.x-uBurn);float edge=smoothstep(.09,0.,abs(hUv.x-uBurn))*step(.001,uBurn)*step(uBurn,.995);
        float fl=.75+.25*sin(hUv.x*34.-uTime*12.);
        totalEmissiveRadiance+=uHot*(fr*fl*.38*step(.001,uBurn)+edge*1.6);`);
  };
  const hose = new THREE.Mesh(new THREE.BufferGeometry(), hoseMat); hose.frustumCulled = false; hose.userData.fill = true; burner.add(hose);
  const hoseLine = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.8 })); hoseLine.userData.line = true; hoseLine.visible = false; hoseLine.frustumCulled = false; burner.add(hoseLine);
  function rebuildHose() {
    const d = PORT.distanceTo(nozzle), sag = Math.min(3.2, Math.max(0, HOSE_LEN - d) * 0.45), mid = PORT.clone().add(nozzle).multiplyScalar(0.5); mid.y -= sag;
    gasCurve = new THREE.CatmullRomCurve3([PORT.clone(), PORT.clone().add(V(1, 0.9, 0)), mid, nozzle.clone().add(V(0, -1.1 - sag * 0.25, 0)), nozzle.clone()]);
    hose.geometry.dispose(); hose.geometry = new THREE.TubeGeometry(gasCurve, 90, 0.085, 14);
    hoseLine.geometry.dispose(); hoseLine.geometry = new THREE.EdgesGeometry(hose.geometry, 40);
  }
  const brass = new THREE.MeshStandardMaterial({ color: 0xb08d57, metalness: 0.9, roughness: 0.3 });
  const nozzleMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.18, 0.5, 24), brass); nozzleMesh.userData.fill = true; burner.add(nozzleMesh);
  const grip = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.012, 8, 64), new THREE.MeshBasicMaterial({ color: PAL.accent, transparent: true })); grip.rotation.x = Math.PI / 2; grip.userData.noShadow = true; burner.add(grip);
  const nozzleHit = new THREE.Mesh(new THREE.SphereGeometry(0.8, 12, 12), new THREE.MeshBasicMaterial({ visible: false })); nozzleHit.userData.noShadow = true; burner.add(nozzleHit);
  const hint = textSprite("Click to ignite  ·  drag to move", { role: "ink", size: 0.3, weight: 600 }); burner.add(hint);

  const flameMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { uTime: U.time, uOn: { value: 0 } },
    vertexShader: `varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader: `${NOISE}uniform float uTime,uOn;varying vec2 vUv;
      void main(){float y=vUv.y,n=fbm3(vec3(vUv.x*8.,y*4.-uTime*3.,uTime*.8));float i=(1.-y)*(.55+n*.8);
        vec3 blue=vec3(.3,.58,2.0),warm=vec3(2.0,.98,.42);vec3 c=mix(blue,warm,smoothstep(.45,1.,y));   // methane burns blue
        gl_FragColor=vec4(c,smoothstep(.12,.7,i)*(1.-y*.35)*uOn);}`,
  });
  const fg = new THREE.ConeGeometry(0.3, 1.5, 32, 12, true); fg.translate(0, 0.75, 0);
  const flame = new THREE.Mesh(fg, flameMat); flame.userData.noShadow = true; burner.add(flame);
  const flameLight = new THREE.PointLight(0xffb070, 0, 8, 2); burner.add(flameLight);
  part(burner, V(1, 0.3, 0.6), 6);

  const NSK = 40, skG = new THREE.BufferGeometry(); skG.setAttribute("position", new THREE.BufferAttribute(new Float32Array(NSK * 3), 3));
  const skV = Array.from({ length: NSK }, () => V(Math.random() - 0.5, Math.random() * 1.2 + 0.4, Math.random() - 0.5).multiplyScalar(2.2));
  const sparks = new THREE.Points(skG, new THREE.PointsMaterial({ color: 0xffb25a, size: 0.05, transparent: true, depthWrite: false }));
  sparks.frustumCulled = false; burner.add(sparks); let skAge = 9;
  rebuildHose();

  // ---- thermometer
  const therm = new THREE.Group();
  const tube = new THREE.Mesh(new THREE.CapsuleGeometry(0.09, 2.4, 6, 16), new THREE.MeshPhysicalMaterial({ color: 0xffffff, transparent: true, opacity: 0.3, roughness: 0.05 }));
  tube.position.set(-2.6, 1.9, 2.4); tube.userData.noShadow = true; edges(tube, 20); therm.add(tube);
  const merc = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 1, 12), new THREE.MeshBasicMaterial({ color: 0xb5472f })); merc.userData.noShadow = true; therm.add(merc);
  part(therm, V(-1, 0, 1), 5);

  // ---- falling waste (colour = waste type)
  const NC = 40, cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(0.2, 0.2, 0.2), new THREE.MeshStandardMaterial({ roughness: 0.8 }), NC);
  cubes.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(NC * 3), 3); cubes.frustumCulled = false; root.add(cubes);
  const cd = Array.from({ length: NC }, () => ({ ph: Math.random(), x: (Math.random() - 0.5) * 0.9, z: (Math.random() - 0.5) * 0.9, r: Math.random() * 6 }));

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3(), pos = new THREE.Vector3(), col = new THREE.Color(), eu = new THREE.Euler();
  let cubeKey = "";
  const o = {
    group: root, nozzle, nozzleHit, hover: false, hinted: false, wasteColors: WASTE_COLORS,
    state: { ignited: false, burn: 0, flameAmt: 0, pulse: 0 },
    toggleIgnite() { o.state.ignited = !o.state.ignited; o.hinted = true; },
    moveNozzle(p) {   // stay out of the tank/dome and within the hose length
      const n = p.clone(); n.z = clamp(n.z, -4, 4); n.y = Math.max(0.5, n.y);
      const r = Math.hypot(n.x, n.z); if (n.y < 6.4 && r < 2.7) { const k = 2.7 / Math.max(r, 1e-3); n.x = r < 1e-3 ? 2.7 : n.x * k; n.z *= r < 1e-3 ? 1 : k; }
      if (n.distanceTo(PORT) > HOSE_LEN - 0.6) n.sub(PORT).setLength(HOSE_LEN - 0.6).add(PORT);
      nozzle.copy(n); dirty = true; o.hinted = true;
    },
    anchors: () => ({ hopper: V(-4.3, 4.95, 0), dome: V(0, 3.9 + 2.2 * dome.scale.y + 0.1, 0), tank: V(2.0, 1.5, 1.0), hose: gasCurve ? gasCurve.getPoint(0.3) : V(3, 4, 0) }),
    update(s, dt, t) {
      for (const { obj, dir, dist } of parts) { const k = 1 - s.assemble; obj.position.copy(obj.userData.home).addScaledVector(dir, k * k * dist); obj.rotation.y = k * 1.2 * (dir.x || 1); }
      tank.rotation.y = 0; tank.position.copy(tank.userData.home);
      sludge.scale.y = 0.15 + 1.3 * clamp(s.left); sludge.position.y = 0.3 + sludge.scale.y / 2;
      liqMat.uniforms.uAct.value = s.rate; liqMat.uniforms.uTemp.value = s.tempN;
      dome.scale.y = 0.18 + 0.82 * clamp(s.infl); dome.scale.x = dome.scale.z = 1 + 0.03 * s.infl;
      mixer.rotation.y += dt * (0.4 + 1.8 * s.tempN);
      const mh = 0.05 + 2.4 * s.tempN; merc.scale.y = mh; merc.position.set(-2.6, 0.75 + mh / 2, 2.4);

      const st = o.state; if (dirty) { rebuildHose(); dirty = false; }
      st.burn = st.ignited ? Math.min(1, st.burn + dt / 0.9) : Math.max(0, st.burn - dt / 0.35); hu.uBurn.value = st.burn;
      const want = st.ignited && st.burn > 0.9 && s.gas > 0.015 ? 1 : 0, prev = st.flameAmt;
      st.flameAmt += (want - st.flameAmt) * Math.min(1, dt * (want ? 9 : 5));
      if (want && prev < 0.2 && st.flameAmt >= 0.2) { st.pulse = 1; skAge = 0; }
      st.pulse = Math.max(0, st.pulse - dt * 2.2);
      const f = st.flameAmt, amt = (0.5 + 0.7 * s.rate) * (1 + 0.45 * st.pulse);
      flameMat.uniforms.uOn.value = f; flame.position.copy(nozzle).add(V(0, 0.28, 0)); flame.scale.set(0.55 * amt + 0.2, (0.3 + 1.0 * amt) * f + 0.01, 0.55 * amt + 0.2);
      flameLight.position.copy(nozzle).add(V(0, 1.1, 0.5)); flameLight.intensity = f * (6 + 14 * s.rate) * (1 + Math.sin(t * 31) * 0.1) + st.pulse * 12;
      nozzleMesh.position.copy(nozzle).add(V(0, 0.05, 0)); nozzleHit.position.copy(nozzle);
      grip.position.copy(nozzle).add(V(0, -0.15, 0)); grip.scale.setScalar(1 + (o.hover ? 0.22 : 0) + Math.sin(t * 2.4) * 0.04);
      grip.material.opacity = st.ignited ? 0.2 : o.hover ? 1 : 0.6; grip.material.color.copy(PAL.accent);
      hint.position.copy(nozzle).add(V(0, 2.6, 0)); hint.material.opacity += ((o.hinted || s.assemble < 0.95 ? 0 : 0.95) - hint.material.opacity) * Math.min(1, dt * 4);
      hoseLine.material.color.copy(PAL.ink);
      if (skAge < 0.8) { skAge += dt; const sa = skG.attributes.position.array;
        for (let i = 0; i < NSK; i++) sa.set([nozzle.x + skV[i].x * skAge, nozzle.y + 0.3 + skV[i].y * skAge - 4 * skAge * skAge, nozzle.z + skV[i].z * skAge], i * 3);
        sparks.material.opacity = 1 - skAge / 0.8; skG.attributes.position.needsUpdate = true;
      } else if (skAge < 9) { skAge = 9; skG.attributes.position.array.fill(-50); skG.attributes.position.needsUpdate = true; }

      const nAct = Math.floor(NB * clamp(s.rate));
      for (let i = 0; i < NB; i++) { const b = bd[i], y = 0.5 + ((t * 0.4 * b.s * (0.4 + s.rate) + b.ph) % 1) * 2.5;
        pos.set(b.x + Math.sin(t * 2 + i) * 0.05, y, b.z); sc.setScalar(i < nAct ? b.sz : 0); m.compose(pos, q.identity(), sc); bubbles.setMatrixAt(i, m); }
      bubbles.instanceMatrix.needsUpdate = true;

      const nC = s.assemble > 0.95 ? clamp(Math.round(6 + 8 * Math.log10(Math.max(1, s.kg))), 6, NC) : 0;
      if (s.cubeKey !== cubeKey) { cubeKey = s.cubeKey; for (let i = 0; i < NC; i++) { col.set(WASTE_COLORS[s.cubeWaste(i)]); cubes.setColorAt(i, col); } cubes.instanceColor.needsUpdate = true; }
      for (let i = 0; i < NC; i++) { const c = cd[i], k = (t * 0.4 + c.ph) % 1;
        pos.set(-4.3 + c.x * (1 - k * 0.7), 6.6 - k * 3.3, c.z * (1 - k * 0.7)); q.setFromEuler(eu.set(c.r + t, c.r * 2 + t * 1.3, 0)); sc.setScalar(i < nC ? 1 - k * 0.6 : 0);
        m.compose(pos, q, sc); cubes.setMatrixAt(i, m); }
      cubes.instanceMatrix.needsUpdate = true;
    },
  };
  return o;
}
