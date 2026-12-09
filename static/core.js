import * as THREE from "three";
export { THREE };

// Shared palette. Mutated in place on theme change; everything reads it every frame.
export const PAL = {
  bg: new THREE.Color("#e8e4dc"), surface: new THREE.Color("#f4f1ea"), ink: new THREE.Color("#101113"),
  mute: new THREE.Color("#4d4a44"), accent: new THREE.Color("#9c4522"), accent2: new THREE.Color("#2b5560"),
};
export const U = { time: { value: 0 } };
export const NOISE = `
float h31(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float vn(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
 return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),
            mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm3(vec3 p){float v=0.,a=.5;for(int i=0;i<4;i++){v+=a*vn(p);p*=2.02;a*=.5;}return v;}
`;

// Text labels in 3D. role = palette key, so labels recolour with the theme.
const SPRITES = [];
export function textSprite(text, { role = "ink", size = 0.4, weight = 500 } = {}) {
  const font = `${weight} 56px Switzer, system-ui, sans-serif`;
  const c = document.createElement("canvas"), x = c.getContext("2d");
  x.font = font; const w = Math.ceil(x.measureText(text).width) + 24; c.width = w; c.height = 88;
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  s.userData.redraw = () => { x.clearRect(0, 0, w, 88); x.font = font; x.fillStyle = "#" + PAL[role].getHexString(); x.textBaseline = "middle"; x.fillText(text, 12, 46); tex.needsUpdate = true; };
  s.userData.redraw(); s.scale.set((size * w) / 88, size, 1); SPRITES.push(s); return s;
}
export const redrawSprites = () => SPRITES.forEach(s => s.userData.redraw());

// "Drawing" mode: every fill mesh gets an ink outline child; the fill hides.
const LINES = [];
export function edges(mesh, angle = 25) {
  const m = new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.8 }), l = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, angle), m);
  l.userData.line = true; l.visible = false; mesh.add(l); mesh.userData.fill = true; LINES.push(m); return l;
}
export const tintLines = () => LINES.forEach(m => m.color.copy(PAL.ink));
export function setDrawing(root, on) {
  root.traverse(o => { if (o.userData.line) o.visible = on; else if (o.userData.fill && o.material) o.material.visible = !on; });
}
// Shadows on everything solid; glass/liquid/flame opt out with userData.noShadow.
export function shade(root) {
  root.traverse(o => { if ((o.isMesh) && !o.userData.noShadow && !(o.material && o.material.transparent && o.material.opacity < 0.9)) { o.castShadow = true; o.receiveShadow = true; } });
}
export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
