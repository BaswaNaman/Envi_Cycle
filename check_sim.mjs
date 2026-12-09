// node check_sim.mjs  -> compares static/sim.js with app.py's run_simulation (via python).
import { simulate } from "./static/sim.js";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
const D = JSON.parse(readFileSync("static/data.json"));
const py = `
import ast,math,json,sys
src=open("app.py").read(); t=ast.parse(src)
ns={"math":math}
import pandas as pd; ns["pd"]=pd
for n in t.body:
    if isinstance(n,(ast.Assign,ast.FunctionDef)) and (isinstance(n,ast.FunctionDef) and n.name in("temperature_correction","run_simulation") or isinstance(n,ast.Assign) and n.targets[0].id=="CH4_CALORIFIC_VALUE"):
        exec(compile(ast.Module([n],[]),"app","exec"),ns)
out=[]
for w in json.loads(sys.argv[1]):
    r=ns["run_simulation"](w["biogas_yield"],w["methane_frac"],w["decay_rate"],50*w["vs_fraction"],30,35.0,2.0)
    out.append(r[1:])
print(json.dumps(out))`;
const exp = JSON.parse(execFileSync(".venv/bin/python", ["-c", py, JSON.stringify(D.waste)]).toString());
let bad = 0;
D.waste.forEach((w, i) => {
  const s = simulate(w, 50 * w.vs_fraction, 30, 35, 2, D.consts);
  [s.tb, s.tm, s.te].forEach((v, j) => { if (Math.abs(v - exp[i][j]) > 1e-9) { bad++; console.log("MISMATCH", w.name, j, v, exp[i][j]); } });
});
console.log(bad ? "FAIL" : `OK: JS sim == Python sim for ${D.waste.length} wastes`);
process.exit(bad ? 1 : 0);
