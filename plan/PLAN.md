# Envi_Cycle: frontend plan

## What the project is (read from the repo, not guessed)
Anaerobic digestion (AD): rotting waste -> biogas -> methane -> energy. Three layers:
1. **Simulator** (`app.py`): exponential-decay sim, 5 waste types, temperature correction, kWh / LPG / phone charges / cooking hours.
2. **Data pipeline** (`src/`, `run_pipeline.py`): 12 catalogued open datasets, 6 pulled, 5,611 rows combined (ds2 5,391 / ds5 64 / ds6 156), 7 validation checks PASS.
3. **ML research** (`models/`, `reports/`): Modified Gompertz vs ANN vs PINN on ds6 (thermally pre-treated digestate pulp: untreated/70/120/180 C, replicates R1-R3, 90 days). Test R2: Gompertz 0.952, ANN 0.986, PINN 0.970; PINN has 0% monotonicity violations and learns B_max / R_max / lambda per treatment.

## Concept: "The Digester" - one scroll-driven 3D story
A pinned WebGL canvas holds a procedurally modelled anaerobic digester. Scrolling moves the camera and swaps the chapter. Everything shown is real data from the repo (`static/data.json`, built by `build_data.py`).

| Ch | Name | 3D object | Real data |
|----|------|-----------|-----------|
| 0 | Intro | digester assembles from an exploded view, turntable | - |
| 1 | Feed it | cutaway tank: liquid shader, bubbles, inflating gas dome, flame; day scrubber + play | waste_list from app.py, sim ported to JS (checked vs Python) |
| 2 | What it becomes | LPG cylinders stack, phone with filling battery, stove pot + flame, all scaled to results | totals |
| 3 | The science | 3D Gompertz S-curve ribbons per treatment + measured data spheres | evaluation_metrics.json, ds6 rows |
| 4 | The data | orbiting constellation of the 12 catalogued datasets (6 ingested glow), pipeline steps, validation PASS list | dataset_catalog.csv, validation_report |

## How each of the 40 links is used
Only techniques I can build in code are used; I cannot import their hosted scenes or accounts.

- **Make graphics**: Geometric -> blueprint line-art view toggle (EdgesGeometry). ASCII Magic -> "ASCII vision" toggle that re-renders the live 3D scene as characters. Kojima -> giant outlined poster type + generative grid per chapter. Gradient Tools / Haikei -> mesh-gradient background + animated SVG wave dividers. Shaders / Alembic Shader Lab / Unicorn Studio -> custom GLSL for liquid, hero field, bloom + chromatic aberration + grain pass. Spline -> replaced by the code-modelled digester (no Spline account/scene to embed).
- **Motion & video**: Animatoa -> intro turntable camera move. freemockup.video / ls.graphics -> 3D phone mockup showing the phone-charges metric. Effect.app -> real-time post effects. ContentCore -> "Export result card" PNG. Annnimate / Jitter -> GSAP + ScrollTrigger timelines, easing. Rive -> state-machine-style gas gauge and flame (no .riv runtime/files). LottieFiles -> not used (needs animation files I do not have).
- **Build & mock up**: Cult UI / ReactDrops / Aceternity / Magic UI -> vanilla versions of border-beam, spotlight, 3D-tilt cards, marquee, number ticker, text scramble, aurora. Framer -> not used (hosting tool); scroll storytelling done with GSAP.
- **Type & colour**: Fontshare -> Clash Display + Satoshi. Fonts In Use -> pairing reference. Realtime Colors / Coolors / Huemint -> 3 live themes (Biogas lime, Methane blue flame, Compost amber) that retheme CSS and 3D lights at once.
- **Inspiration**: What Ships, Danilo De Marco, Ollivere, Thibaut Crepelle, 2xA, Bulbs, Godly, Awwwards, Mobbin, Land-book, Siteinspire -> preloader, sticky chapters, custom cursor, huge type, case-study layout. Laws of UX -> <=5 controls per chapter (Hick), big targets (Fitts), <400 ms feedback (Doherty), primary result highlighted (Von Restorff).

## Build
- `build_data.py` -> `static/data.json` (parses `waste_list` out of app.py with `ast`, so no duplicated constants).
- `static/sim.js` pure port of `run_simulation`; `check_sim.mjs` asserts it equals Python.
- `static/index.html`, `style.css`, `main.js` (three.js 0.160 + GSAP via pinned CDN).
- `app.py` becomes a thin Streamlit shell serving the page full-screen. `ui.py` is deleted.

## Not doing
Blender-exported GLB (the model is built procedurally in three.js); ANN/PINN network curves (torch is not installed, so the PINN curve shown is the Gompertz curve from its *learned parameters*, labelled as such).

---
# v2: design direction (after feedback: "childish, AI-generated, make it clean and elegant")
Removed: neon lime-on-black, bloom/glow, aurora + grain, gradient-border glass cards, scrambled text, neon grid floor, particles, custom cursor, emoji-style copy, mono type everywhere.
Now: editorial and restrained. One warm paper ground, ink text, ONE accent (burnt sienna) + one support colour (deep teal); hairline rules; Gambetta (serif) display + Switzer (sans) UI; flat sheets instead of glass; plain copy.
3D: matte studio materials (concrete, brushed steel, glass, rubber, brass), real soft shadows on a seamless paper floor, no bloom except HDR flame. Drawing mode (ink linework) and Halftone mode (print dots) replace Blueprint/ASCII. Labelled callouts on the digester like an engineering drawing.
Mockups kept: phone (charging screen), LPG cylinders, stove + pot, and a new open-lid laptop showing the real report figure (links: freemockup.video, ls.graphics, Animatoa-style lid-open move).
Themes (Realtime Colors / Coolors idea): Paper, Night, Moss.
