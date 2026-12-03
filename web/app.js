// EcoRoute web front end.
// The real engine (ecoroute/calculator.py) runs in the browser through Pyodide.
// This file only collects inputs, calls the engine, and draws the results.

const $ = (id) => document.getElementById(id);

let engine = null;          // Python function: (json args) -> json result
let tokens = null;          // { input, output } from the last measured call

// ---------- number formatting ----------

function scaled(value, units) {
  // units: [[factor, label], ...] from largest to smallest
  for (const [factor, label] of units) {
    if (Math.abs(value) >= factor) return `${trim(value / factor)} ${label}`;
  }
  const [factor, label] = units[units.length - 1];
  return `${trim(value / factor)} ${label}`;
}
function trim(n) {
  if (n === 0) return "0";
  const abs = Math.abs(n);
  const digits = abs >= 100 ? 0 : abs >= 10 ? 1 : 2;
  return n.toLocaleString(undefined, { maximumFractionDigits: digits });
}
const fmtCarbon = (g) => scaled(g, [[1e6, "t CO₂eq"], [1e3, "kg CO₂eq"], [1, "g CO₂eq"], [1e-3, "mg CO₂eq"], [1e-6, "µg CO₂eq"]]);
const fmtWater = (l) => scaled(l, [[1e3, "m³"], [1, "L"], [1e-3, "mL"], [1e-6, "µL"]]);
const fmtEnergy = (kwh) => scaled(kwh, [[1e3, "MWh"], [1, "kWh"], [1e-3, "Wh"], [1e-6, "mWh"]]);

// ---------- engine ----------

const ENGINE_GLUE = `
import json
from ecoroute import calculator as c

def run(args_json):
    a = json.loads(args_json)
    if a["op"] == "meta":
        return json.dumps(c.list_datacenter_regions())
    footprints = [
        c.calculate_inference_footprint(
            a["prompt_tokens"], a["completion_tokens"], r["id"], a["hardware"], a["params"]
        ) | {"latency_ms": r["baseline_latency_ms"]}
        for r in c.list_datacenter_regions()["regions"]
    ]
    try:
        best = c.get_optimal_region(
            a["prompt_tokens"], a["completion_tokens"], a["max_latency_ms"],
            a["hardware"], a["params"], a["baseline"],
        )
        error = None
    except c.EcoRouteError as exc:
        best, error = None, str(exc)
    return json.dumps({"footprints": footprints, "best": best, "error": error})
`;

async function loadEngine() {
  const pyodide = await loadPyodide();
  pyodide.FS.mkdirTree("/home/pyodide/ecoroute");
  for (const name of ["__init__.py", "calculator.py", "regions.json", "hardware.json"]) {
    const res = await fetch(`engine/${name}`);
    if (!res.ok) throw new Error(`engine/${name} missing (run scripts/build-web.sh)`);
    pyodide.FS.writeFile(`/home/pyodide/ecoroute/${name}`, await res.text());
  }
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  pyodide.runPython(ENGINE_GLUE);
  const run = pyodide.globals.get("run");
  return (args) => JSON.parse(run(JSON.stringify(args)));
}

// ---------- UI ----------

function fillSelects(meta) {
  $("hardware").innerHTML = meta.accelerators
    .map((a) => `<option value="${a.id}">${a.name}</option>`).join("");
  $("baseline").innerHTML = meta.regions
    .map((r) => `<option value="${r.id}">${r.name}</option>`).join("");
}

function showError(message) {
  $("call-error").textContent = message;
  $("call-error").hidden = !message;
}

function setMeasured({ input, output, ms, model, text }) {
  tokens = { input, output };
  $("m-in").textContent = input.toLocaleString();
  $("m-out").textContent = output.toLocaleString();
  $("m-ms").textContent = ms == null ? "n/a" : `${(ms / 1000).toFixed(1)} s`;
  $("m-model").textContent = model;
  $("answer").textContent = text;
  $("answer").hidden = !text;
  for (const id of ["measured", "settings", "results", "fleet"]) $(id).hidden = false;
  render();
}

function render() {
  if (!engine || !tokens) return;
  const latency = Number($("latency").value);
  $("latency-val").textContent = latency;
  const params = Math.max(1, Number($("params").value) || 70);

  const out = engine({
    op: "route",
    prompt_tokens: tokens.input,
    completion_tokens: tokens.output,
    hardware: $("hardware").value,
    params,
    max_latency_ms: latency,
    baseline: $("baseline").value,
  });

  const best = out.best;
  const maxCarbon = Math.max(...out.footprints.map((f) => f.carbon_g_co2eq));
  $("table-body").innerHTML = out.footprints
    .slice()
    .sort((a, b) => a.carbon_g_co2eq - b.carbon_g_co2eq)
    .map((f) => {
      const excluded = f.latency_ms > latency;
      const isBest = best && f.region === best.recommended_region;
      const tag = isBest ? `<span class="tag best">best</span>`
        : excluded ? `<span class="tag out">too slow</span>` : "";
      const width = maxCarbon ? (f.carbon_g_co2eq / maxCarbon) * 100 : 0;
      return `<tr class="${isBest ? "best" : ""} ${excluded ? "excluded" : ""}">
        <td>${f.region_name}${tag}</td>
        <td>${f.latency_ms} ms</td>
        <td>${fmtEnergy(f.energy_kwh)}</td>
        <td>${fmtCarbon(f.carbon_g_co2eq)}</td>
        <td>${fmtWater(f.water_liters)}</td>
        <td class="bar-cell"><div class="bar" style="width:${width}%"></div></td>
      </tr>`;
    }).join("");

  $("no-region").hidden = !out.error;
  $("no-region").textContent = out.error || "";

  if (!best) {
    $("recommendation").textContent = "No region meets this latency budget.";
    $("f-carbon").textContent = "–";
    $("f-water").textContent = "–";
    return;
  }

  const baseName = $("baseline").selectedOptions[0].textContent;
  $("recommendation").innerHTML = best.baseline_region === best.recommended_region
    ? `Run it in <strong>${best.recommended_region_name}</strong>. That's already the baseline, so there's nothing to save under a ${latency} ms budget.`
    : `Run it in <strong>${best.recommended_region_name}</strong> instead of ${baseName}: `
      + `<strong>${trim(best.carbon_reduction_pct)}% less carbon</strong> and `
      + `${trim(best.water_reduction_pct)}% less water, within a ${latency} ms budget.`;

  const baseline = out.footprints.find((f) => f.region === best.baseline_region);
  const perDay = Math.max(0, Number($("per-day").value) || 0);
  const perYear = perDay * 365;
  $("f-carbon").textContent = fmtCarbon(best.carbon_saved_g_co2eq * perYear);
  $("f-water").textContent = fmtWater((baseline.water_liters - best.water_liters) * perYear);
}

async function askClaude() {
  showError("");
  const button = $("ask");
  button.disabled = true;
  button.textContent = "Calling Claude…";
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: $("prompt").value, passcode: $("passcode").value }),
    });
    const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    setMeasured({
      input: data.input_tokens,
      output: data.output_tokens,
      ms: data.duration_ms,
      model: data.model,
      text: data.text,
    });
  } catch (err) {
    showError(`The live call failed: ${err.message}. You can still enter token counts by hand below.`);
  } finally {
    button.disabled = false;
    button.textContent = "Ask Claude";
  }
}

function useManual() {
  showError("");
  setMeasured({
    input: Math.max(0, Math.round(Number($("manual-in").value) || 0)),
    output: Math.max(0, Math.round(Number($("manual-out").value) || 0)),
    ms: null,
    model: "entered by hand",
    text: "",
  });
}

async function main() {
  try {
    engine = await loadEngine();
    fillSelects(engine({ op: "meta" }));
    $("engine-status").textContent = "Engine ready: ecoroute/calculator.py running in your browser.";
    $("ask").disabled = false;
    $("manual").disabled = false;
  } catch (err) {
    $("engine-status").textContent = `Could not load the engine: ${err.message}`;
    $("engine-status").classList.add("error");
    return;
  }
  $("ask").addEventListener("click", askClaude);
  $("manual").addEventListener("click", useManual);
  for (const id of ["latency", "hardware", "params", "baseline", "per-day"]) {
    $(id).addEventListener("input", render);
  }
}

main();
