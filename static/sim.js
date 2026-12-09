// Port of run_simulation() in app.py. Keep identical; check_sim.mjs compares both.
export function simulate(p, vsInput, days, avgT, varT, C) {
  let prev = vsInput, tb = 0, tm = 0, te = 0;
  const rows = [];
  for (let d = 1; d <= days; d++) {
    const T = avgT + (d % 2 === 0 ? 1 : -1) * varT;
    const y = p.biogas_yield * (1 + 0.02 * (T - 35));
    const now = vsInput * Math.exp(-p.decay_rate * d);
    const biogas = y * (prev - now);
    const methane = biogas * p.methane_frac;
    const energy = methane * C.CH4_CALORIFIC_VALUE;
    rows.push({ day: d, T, biogas, methane, energy });
    tb += biogas; tm += methane; te += energy; prev = now;
  }
  return { rows, tb, tm, te, left: vsInput * Math.exp(-p.decay_rate * days) };
}

// Mixed waste: composition-weighted properties (same as app.py).
export function mix(waste, fr) {
  const s = k => waste.reduce((a, w, i) => a + fr[i] * w[k], 0);
  return { biogas_yield: s("biogas_yield"), methane_frac: s("methane_frac"),
           decay_rate: s("decay_rate"), vs_fraction: s("vs_fraction") };
}

export function equivalents(tb, te, C) {
  return { lpg: te / C.AVG_LPG_CYLINDER_KWH, phones: te / C.PHONE_CHARGE_KWH,
           cooking: tb / C.COOKING_BIOGAS_PER_HOUR };
}

// Modified Gompertz (reports/final_model_report.md eq. 2.1)
export const gompertz = (t, B, R, L) =>
  B * Math.exp(-Math.exp(Math.max(-50, Math.min(50, (R * Math.E / B) * (L - t) + 1))));
