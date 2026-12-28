import { useEffect, useRef, useState } from "react";
import "./styles.css";

async function api(path, options = {}) {
  let response;
  try { response = await fetch(path, options); } catch {
    throw new Error("Cannot reach the Noesis server. Start it on the GPU machine, or open a saved episode.");
  }
  const body = await response.json().catch(() => {
    throw new Error(`The Noesis server did not answer (${response.status}). Start it on the GPU machine, or open a saved episode.`);
  });
  if (!response.ok) {
    const err = new Error(body.detail || `Request failed (${response.status})`);
    err.status = response.status;
    throw err;
  }
  return body;
}
const integer = (n) => Number(n || 0).toLocaleString();
const pct = (x) => `${(100 * (x || 0)).toFixed(0)}%`;
const pad = (n) => String(n).padStart(2, "0");
const terminalLabel = (reason) => ({
  success: "Episode finished",
  context_overflow: "Stopped: context budget exceeded",
  step_limit: "Stopped: step limit reached",
  fatal_error: "Stopped: environment error",
  env_done: "Episode finished",
}[reason] || reason);
const memoryActions = (turn) => Object.entries(turn.actions || {}).filter(([, action]) => action !== "keep");
const decisionLabel = (turn) => {
  const changed = memoryActions(turn);
  return changed.length ? changed.map(([id, action]) => `${action.toUpperCase()} ${id}`).join(", ")
    : turn.edit ? "Keep items" : "Keep history";
};
const actionText = (t) => t.llm_text.match(/Action:\s*(.+)/i)?.[1] || (t.cost ? "No valid action" : "Prompt not sent");

const COST_PARTS = [
  ["input_cost", "Uncached input", "var(--c-input)"],
  ["cache_read_cost", "Cache read", "var(--c-read)"],
  ["cache_write_cost", "Cache write", "var(--c-write)"],
  ["output_cost", "Output", "var(--c-output)"],
];
const cachedShare = (turn) => (turn.cost?.prompt_tokens ? turn.cost.cached_tokens / turn.cost.prompt_tokens : null);
const isEditTurn = (turn) => memoryActions(turn).length > 0;
const turnCost = (turn) => COST_PARTS.reduce((sum, [key]) => sum + (turn.cost?.[key] || 0), 0);

const METHODS = [
  ["trained", "Noesis controller", "The trained PPO controller decides before every call whether to edit memory."],
  ["full_history", "No controller", "The usual agent: every past step is resent unchanged. Use this as the baseline."],
  ["sliding_window", "Sliding window", "Rule: drops every step older than the last two turns."],
  ["obs_masking", "Observation masking", "Rule: replaces observations older than two turns with a short placeholder."],
  ["threshold_compaction", "Threshold compaction", "Rule: above 3,500 prompt tokens, compresses and prunes old observations."],
  ["balanced_exploration", "Forced edits", "Above 80% prompt fill, compresses or prunes the oldest observation by coin flip."],
];
const SAMPLE = import.meta.env.VITE_SAMPLE === "1";
const methodName = (mode) => METHODS.find(([key]) => key === mode)?.[1] || mode;
const STORE_KEY = "noesis-comparison-v1";
const loadRuns = () => { try { return JSON.parse(localStorage.getItem(STORE_KEY)) || []; } catch { return []; } };

const PIPELINE = [
  ["Memory check", "The controller picks KEEP, COMPRESS or PRUNE for each old step, or leaves the history alone."],
  ["Model call", "The frozen Qwen 14B model reads the history and chooses the next action."],
  ["Environment", "ALFWorld, a text household simulator, carries out the action and reports back."],
  ["Bill", "A cache simulator prices the call. An unchanged prompt start is cheap; text after an edit is billed in full."],
];

const TABS = [["overview", "Overview"], ["run", "Run"], ["compare", "Compare"], ["guide", "Guide"]];
const tabFromHash = () => {
  const hash = window.location.hash.slice(1);
  if (hash.startsWith("episode=")) return "run";
  return TABS.some(([key]) => key === hash) ? hash : "overview";
};

function summarize(job) {
  const r = job.record;
  return {
    id: job.id, task: job.task?.id, seed: job.seed, mode: job.mode,
    reason: r.terminal_reason, calls: r.llm_calls, tokens: r.prompt_tokens_total,
    cached: r.prompt_tokens_total ? r.cached_tokens_total / r.prompt_tokens_total : 0,
    cost: r.total_cost, edits: r.edits, latency: r.latency_s,
    controllerMs: r.controller_decisions ? (1000 * r.controller_latency_s) / r.controller_decisions : null,
  };
}

function CostChart({ turns, selected, onSelect }) {
  const billed = turns.filter((t) => t.cost);
  if (!billed.length) return null;
  const max = Math.max(...turns.map(turnCost)) || 1;
  const tickEvery = turns.length <= 20 ? 1 : turns.length <= 60 ? 5 : 10;
  return (
    <figure className="chart">
      <figcaption>
        <h3>Cost per turn</h3>
        <ul className="legend">
          {COST_PARTS.map(([k, label, color]) => <li key={k}><i style={{ background: color }} />{label}</li>)}
          <li><b className="edit-dot" />Memory edit</li>
        </ul>
      </figcaption>
      {/* Mouse shortcut only; the turn list below is the keyboard path. */}
      <div className="plot" role="img"
        aria-label={`Per-turn simulated cost for ${billed.length} calls, ${turns.filter(isEditTurn).length} with memory edits.`}>
        {turns.map((t, i) => {
          const height = (100 * turnCost(t)) / max;
          return <div key={i} className={`col${selected === i ? " selected" : ""}`} aria-hidden="true"
            title={`Turn ${i + 1}: ${t.cost ? COST_PARTS.map(([k, l]) => `${l} ${(t.cost[k] || 0).toFixed(6)}`).join(" · ") : "prompt not sent"}`}
            onClick={() => onSelect(i)}>
            {isEditTurn(t) && <b className="edit-dot" style={{ bottom: `calc(${height}% + 6px)` }} />}
            {t.cost && [...COST_PARTS].reverse().map(([k, , color]) => {
              const h = (100 * (t.cost[k] || 0)) / max;
              return h > 0 ? <span key={k} style={{ height: `${h}%`, background: color }} /> : null;
            })}
          </div>;
        })}
      </div>
      <div className="ticks" aria-hidden="true">
        {turns.map((_, i) => <span key={i}>{(i + 1) % tickEvery === 0 || i === 0 ? i + 1 : ""}</span>)}
      </div>
      <p className="axis-note">Peak {max.toFixed(5)} units per call</p>
    </figure>
  );
}

function Logo({ busy = false, size }) {
  // Same mark as public/favicon.svg: two cached prompt blocks and the new one.
  return <svg className={`logo${busy ? " busy" : ""}`} viewBox="0 0 32 32" aria-hidden="true"
    style={size ? { width: size, height: size } : undefined}>
    <rect width="32" height="32" rx="8" fill="#0f766e" />
    <rect className="b1" x="7" y="8" width="18" height="4" rx="2" fill="#fff" />
    <rect className="b2" x="7" y="14" width="18" height="4" rx="2" fill="#fff" fillOpacity=".62" />
    <rect className="b3" x="7" y="20" width="10" height="4" rx="2" fill="#fbbf24" />
  </svg>;
}

// Schematic cache bill: every step is one unit; a cached unit costs 0.1.
const STACK_TURNS = 6;
const EDIT_TURN = 4;
function stackRows(mode, turn) {
  const rows = [];
  for (let step = 1; step <= turn; step += 1) {
    if (mode === "prune" && step === 2 && turn >= EDIT_TURN) {
      rows.push({ step, kind: "gone" });
      continue;
    }
    let kind = step === turn ? "new" : "read";
    if (mode === "prune" && turn === EDIT_TURN && step > 2 && step < turn) kind = "rebill";
    rows.push({ step, kind });
  }
  return rows;
}
const callCost = (rows) => rows.reduce((sum, r) => sum + (r.kind === "gone" ? 0 : r.kind === "read" ? 0.1 : 1), 0);
const episodeCost = (mode, turn) => {
  let total = 0;
  for (let t = 1; t <= turn; t += 1) total += callCost(stackRows(mode, t));
  return total;
};
const STACK_LABEL = { read: "cached, 0.1×", new: "new step, 1×", rebill: "re-billed, 1×", gone: "pruned" };

function PromptStack() {
  const reduced = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  const [mode, setMode] = useState("keep");
  const [turn, setTurn] = useState(reduced ? STACK_TURNS : 1);
  const [playing, setPlaying] = useState(!reduced);
  useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => setTurn((t) => (t >= STACK_TURNS ? 1 : t + 1)), 1400);
    return () => clearInterval(id);
  }, [playing]);
  const rows = stackRows(mode, turn);
  const keep = episodeCost("keep", turn);
  const prune = episodeCost("prune", turn);
  return (
    <figure className="stack-fig" aria-label="Animated schematic of the prompt sent on each turn">
      <div className="stack-top">
        <div className="seg" role="group" aria-label="Memory choice">
          <button aria-pressed={mode === "keep"} onClick={() => setMode("keep")}>History kept</button>
          <button aria-pressed={mode === "prune"} onClick={() => setMode("prune")}>Step 2 pruned at turn {EDIT_TURN}</button>
        </div>
        <div className="stack-ctl">
          <button className="ghost" aria-label="Previous turn" onClick={() => { setPlaying(false); setTurn((t) => Math.max(1, t - 1)); }}>‹</button>
          <button className="ghost" onClick={() => setPlaying((p) => !p)}>{playing ? "Pause" : "Play"}</button>
          <button className="ghost" aria-label="Next turn" onClick={() => { setPlaying(false); setTurn((t) => Math.min(STACK_TURNS, t + 1)); }}>›</button>
        </div>
      </div>
      <p className="stack-turn">Prompt sent at <b>turn {turn}</b></p>
      <ol className="stack" aria-live="polite">
        {rows.map((r) => <li key={`${mode}-${r.step}`} className={`sr ${r.kind}`}>
          <span className="sl">step {r.step}</span>
          <span className="sb"><i /></span>
          <span className="sk">{STACK_LABEL[r.kind]}</span>
        </li>)}
      </ol>
      <div className="stack-bill">
        <div><span>This call</span><b>{callCost(rows).toFixed(1)}</b></div>
        <div className={mode === "keep" ? "on" : ""}><span>Episode, history kept</span><b>{keep.toFixed(1)}</b></div>
        <div className={mode === "prune" ? "on" : ""}><span>Episode, step 2 pruned</span><b>{prune.toFixed(1)}</b></div>
      </div>
      <figcaption className="muted">Schematic: each step is one unit and a cached unit costs 0.1×, as in the pricing
        profile used here. Pruning shortens the prompt, but the steps after the edit are billed in full once more.</figcaption>
    </figure>
  );
}

// What each memory manager keeps of six past steps (oldest first). Pattern only, for reading the guide.
// k = kept, c = compressed, p = placeholder, x = dropped, ? = decided per turn by the controller.
const KEEPS = {
  trained: "??????",
  full_history: "kkkkkk",
  sliding_window: "xxxxkk",
  obs_masking: "ppppkk",
  threshold_compaction: "xxcckk",
  balanced_exploration: "ckkkkk",
};
const KEEP_NAME = { k: "kept", c: "compressed", p: "placeholder", x: "dropped", "?": "learned" };

const TERMS = [
  ["Turn", "One model call followed by one action in the household.", "turn"],
  ["KEEP · COMPRESS · PRUNE", "Leave a past step as is, shorten it to the first words of each line, or remove it from the prompt.", "actions"],
  ["Edit gate", "The controller's probability of editing this turn. It edits only at or above the threshold.", "gate"],
  ["Prompt cache", "Servers reuse a prompt start they have already seen and bill it at a discount. Editing an early step breaks that reuse for everything after it.", "cache"],
  ["Cached share", "The fraction of prompt tokens billed at the cheaper cached rate.", "share"],
  ["Simulated cost", "Illustrative units from the cache simulator, not money.", "cost"],
  ["Context budget", "The longest prompt allowed, 6,000 tokens. A run that outgrows it stops.", "budget"],
  ["Seed", "Fixes randomness, so runs on the same task and seed are directly comparable.", "seed"],
];

function Glyph({ kind }) {
  if (kind === "actions") return <span className="g g-actions"><i className="k">KEEP</i><i className="c">COMPRESS</i><i className="p">PRUNE</i></span>;
  if (kind === "gate") return <span className="g g-gate"><i style={{ width: "68%" }} /><b style={{ left: "50%" }} /></span>;
  if (kind === "cache") return <span className="g g-cache"><i className="r" /><i className="r" /><i className="r" /><i className="n" /></span>;
  if (kind === "share") return <span className="g g-share" />;
  if (kind === "cost") return <span className="g g-cost">{[3, 4, 4, 5, 6, 6, 7].map((h, i) => <i key={i} style={{ height: `${h * 12}%` }} />)}</span>;
  if (kind === "budget") return <span className="g g-budget"><i style={{ width: "82%" }} /><b /></span>;
  if (kind === "seed") return <span className="g g-seed"><i /><i /><i /><i /><i /></span>;
  return <span className="g g-turn"><i>Qwen</i><em>→</em><i>act</i></span>;
}

function CopyLine({ text }) {
  const [done, setDone] = useState(false);
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1400); } catch { /* clipboard refused */ }
  };
  return <div className="cmd"><code>{text}</code>
    <button className="ghost" onClick={copy} aria-label={`Copy ${text}`}>{done ? "Copied" : "Copy"}</button></div>;
}

const RUN_STEPS = [
  ["Start the model server", "On the GPU machine. Loads the frozen Qwen 14B model into vLLM.", "scripts/serve.sh start"],
  ["Start the web server", "Serves this website and the episode API on port 8080.", "python -m memory_rl.web --host 127.0.0.1 --port 8080"],
  ["Open it from your laptop", "Forward the port over SSH, then open localhost:18080.", "ssh -N -L 18080:127.0.0.1:8080 ubuntu@<vm-ip>"],
  ["Run the benchmark", "All memory managers on 15 validation tasks × 3 seeds.", "scripts/run_preliminary_eval.sh --include-token --baselines --overwrite"],
  ["Compare and re-price", "Tables with paired 95% intervals, and the same runs at other cache prices.", "python -m memory_rl.evaluation.compare results/preliminary_*/records.jsonl"],
];

function Guide({ onRun }) {
  return <>
    <section className="guide-hero">
      <Logo busy size={44} />
      <div>
        <p className="kicker">Guide</p>
        <h2>How to read Noesis</h2>
        <p>The words on these pages, the memory managers you can pick, and how to run everything yourself.</p>
      </div>
      <nav className="guide-nav" aria-label="Guide sections">
        <a href="#guide" onClick={(e) => { e.preventDefault(); document.getElementById("g-terms")?.scrollIntoView({ behavior: "smooth" }); }}>Terms</a>
        <a href="#guide" onClick={(e) => { e.preventDefault(); document.getElementById("g-managers")?.scrollIntoView({ behavior: "smooth" }); }}>Memory managers</a>
        <a href="#guide" onClick={(e) => { e.preventDefault(); document.getElementById("g-run")?.scrollIntoView({ behavior: "smooth" }); }}>Run it yourself</a>
      </nav>
    </section>

    <section className="band" id="g-terms" aria-labelledby="terms-title">
      <h2 id="terms-title">Terms</h2>
      <div className="terms">{TERMS.map(([term, text, kind], i) => <article key={term} className="term" style={{ "--i": i }}>
        <Glyph kind={kind} />
        <h3>{term}</h3>
        <p>{text}</p>
      </article>)}</div>
    </section>

    <section className="band" id="g-managers" aria-labelledby="managers-title">
      <h2 id="managers-title">Memory managers</h2>
      <p className="lede">Each row shows what a manager does with six past steps, oldest on the left. The pattern is
        a reading aid; the real decisions for a run appear turn by turn on the Run tab.</p>
      <div className="keeps-legend">{Object.entries(KEEP_NAME).map(([k, name]) =>
        <span key={k}><i className={`kb ${k === "?" ? "q" : k}`} />{name}</span>)}</div>
      <ul className="managers">{METHODS.map(([key, label, text]) => <li key={key}>
        <div className="mtext"><strong>{label}</strong><p>{text}</p></div>
        <div className="keeps" aria-label={`${label}: ${[...KEEPS[key]].map((k) => KEEP_NAME[k]).join(", ")}`}>
          {[...KEEPS[key]].map((k, i) => <i key={i} className={`kb ${k === "?" ? "q" : k}`} style={{ "--i": i }} />)}
          <i className="kb now" title="new step" />
        </div>
        <button className="ghost" onClick={() => onRun(key)}>Run this</button>
      </li>)}</ul>
    </section>

    <section className="band" id="g-run" aria-labelledby="run-title-g">
      <h2 id="run-title-g">Run it yourself</h2>
      <ol className="runsteps">{RUN_STEPS.map(([title, text, cmd]) => <li key={title}>
        <div><h3>{title}</h3><p>{text}</p></div>
        <CopyLine text={cmd} />
      </li>)}</ol>
    </section>
  </>;
}

function Bar({ value, max, label }) {
  return <span className="cell-bar"><span className="num">{label}</span>
    <span className="track" aria-hidden="true"><span style={{ width: `${max ? (100 * value) / max : 0}%` }} /></span></span>;
}

function Comparison({ runs, onClear }) {
  if (!runs.length) return null;
  const base = runs.find((r) => r.mode === "full_history");
  const maxTokens = Math.max(...runs.map((r) => r.tokens));
  const maxCost = Math.max(...runs.map((r) => r.cost));
  const delta = (value, ref) => (ref && value !== ref
    ? <em className={value < ref ? "down" : "up"}>{value > ref ? "+" : ""}{(100 * (value - ref) / ref).toFixed(0)}%</em> : null);
  return (
    <section aria-labelledby="compare-title" className="band compare">
      <div className="section-head">
        <div><h2 id="compare-title">Comparison</h2>
          <p>Finished runs on this task and seed. Run it once with <strong>No controller</strong> to get the
            baseline. One task is a single example, not a benchmark result.</p></div>
        <button className="ghost" onClick={onClear}>Clear</button>
      </div>
      <div className="table-wrap"><table>
        <thead><tr><th>Memory manager</th><th>Outcome</th><th className="r">Calls</th><th>Prompt tokens</th>
          <th className="r">Cached</th><th>Simulated cost</th><th className="r">Edits</th>
          <th className="r">Qwen / call</th><th className="r">Controller / decision</th></tr></thead>
        <tbody>{runs.map((r) => <tr key={r.id}>
          <th scope="row">{methodName(r.mode)}</th>
          <td className="muted">{terminalLabel(r.reason)}</td>
          <td className="r num">{r.calls}</td>
          <td><Bar value={r.tokens} max={maxTokens} label={integer(r.tokens)} />{base && delta(r.tokens, base.tokens)}</td>
          <td className="r num">{pct(r.cached)}</td>
          <td><Bar value={r.cost} max={maxCost} label={r.cost.toFixed(5)} />{base && delta(r.cost, base.cost)}</td>
          <td className="r num">{r.edits}</td>
          <td className="r num">{r.calls ? `${(r.latency / r.calls).toFixed(2)} s` : "–"}</td>
          <td className="r num">{r.controllerMs == null ? "–" : `${r.controllerMs.toFixed(2)} ms`}</td>
        </tr>)}</tbody>
      </table></div>
    </section>
  );
}

const signed = (x, digits = 1) => `${x > 0 ? "+" : ""}${x.toFixed(digits)}`;
const ciText = (ci, unit, digits = 1) => (ci ? `${signed(ci[0], digits)}${unit} [${signed(ci[1], digits)}, ${signed(ci[2], digits)}]` : "–");
const ciClass = (ci, lowerIsBetter = true) => {
  if (!ci || (ci[1] <= 0 && ci[2] >= 0)) return "flat";
  return (ci[0] < 0) === lowerIsBetter ? "down" : "up";
};

function Benchmark() {
  const [data, setData] = useState(null);
  useEffect(() => {
    fetch("./benchmark.json").then((r) => (r.ok ? r.json() : null)).then(setData).catch(() => setData(null));
  }, []);
  if (!data?.methods?.length) return null;
  const rows = data.methods;
  const maxTokens = Math.max(...rows.map((r) => r.tokens));
  const maxCost = Math.max(...rows.map((r) => r.cost));
  const ppo = rows.find((r) => r.method === "ppo_cache");
  const best = [...rows].sort((a, b) => a.cost - b.cost)[0];
  const pct1 = (x) => `${(100 * x).toFixed(1)}%`;
  return (
    <section aria-labelledby="bench-title" className="band bench">
      <div className="section-head">
        <div><p className="kicker">Benchmark · validation split</p>
          <h2 id="bench-title">Every memory manager against no controller</h2>
          <p>{data.tasks} ALFWorld validation tasks × seeds {data.seeds.join(", ")}, the same frozen Qwen model and
            pricing profile for every row. Differences are paired by task with 95% bootstrap intervals; an interval
            that crosses zero is not a measured difference. Preliminary, not a test-split result.</p></div>
      </div>
      <div className="headline">
        {ppo && <div className="hcard teal"><span>Noesis controller, success</span>
          <b>{pct1(ppo.success)}</b><small>vs no controller {ciText(ppo.vs_reference?.success_pp, " pp")}</small></div>}
        {ppo && <div className="hcard blue"><span>Noesis controller, cost / episode</span>
          <b>{ciText(ppo.vs_reference?.cost_pct, "%").split(" ")[0]}</b><small>95% CI {ciText(ppo.vs_reference?.cost_pct, "%").split(" ").slice(1).join(" ")}</small></div>}
        {ppo && <div className="hcard amber"><span>Controller overhead</span>
          <b>{ppo.controller_ms == null ? "–" : `${ppo.controller_ms.toFixed(2)} ms`}</b>
          <small>per decision, vs {ppo.llm_s_per_call.toFixed(2)} s per Qwen call</small></div>}
        {best && <div className="hcard coral"><span>Lowest cost / episode</span><b>{best.label.split(" (")[0]}</b>
          <small>{best.vs_reference ? `cost ${ciText(best.vs_reference.cost_pct, "%")}` : `${best.cost.toFixed(5)} units, the reference`}</small></div>}
      </div>
      <div className="table-wrap"><table>
        <thead><tr><th>Memory manager</th><th className="r">Success</th><th>Δ success</th><th>Prompt tokens / episode</th>
          <th>Cost / episode</th><th>Δ cost</th><th className="r">Cached</th><th className="r">Edits</th>
          <th className="r">Qwen / call</th><th className="r">Controller</th></tr></thead>
        <tbody>{rows.map((r) => <tr key={`${r.method}-${r.knob}`} className={r.method === data.reference ? "ref" : undefined}>
          <th scope="row">{r.label}</th>
          <td className="r num">{pct1(r.success)}</td>
          <td className={`num ci ${ciClass(r.vs_reference?.success_pp, false)}`}>{r.vs_reference ? ciText(r.vs_reference.success_pp, " pp") : "reference"}</td>
          <td><Bar value={r.tokens} max={maxTokens} label={integer(Math.round(r.tokens))} /></td>
          <td><Bar value={r.cost} max={maxCost} label={r.cost.toFixed(4)} /></td>
          <td className={`num ci ${ciClass(r.vs_reference?.cost_pct)}`}>{r.vs_reference ? ciText(r.vs_reference.cost_pct, "%") : "reference"}</td>
          <td className="r num">{pct(r.cached_share)}</td>
          <td className="r num">{r.edits.toFixed(2)}</td>
          <td className="r num">{r.llm_s_per_call.toFixed(2)} s</td>
          <td className="r num">{r.controller_ms == null ? "–" : `${r.controller_ms.toFixed(2)} ms`}</td>
        </tr>)}</tbody>
      </table></div>
    </section>
  );
}

function download(job) {
  const blob = new Blob([JSON.stringify(job, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: `noesis-episode-${job.id}.json` });
  a.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [meta, setMeta] = useState(null);
  const [task, setTask] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [mode, setMode] = useState("trained");
  const [seed, setSeed] = useState(0);
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [selected, setSelected] = useState(null);
  const [follow, setFollow] = useState(true);
  const [runs, setRuns] = useState(loadRuns);
  const [replay, setReplay] = useState(false);
  const [tab, setTabState] = useState(tabFromHash);
  function setTab(next) {
    setTabState(next);
    window.history.replaceState(null, "", `#${next}`);
    window.scrollTo({ top: 0 });
  }
  useEffect(() => {
    const onHash = () => setTabState(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const busy = starting || job?.status === "running";
  const lastTurn = useRef(0);

  useEffect(() => {
    let active = true;
    api("/api/meta").then((data) => {
      if (!active) return;
      setMeta(data);
      setTask(data.tasks[0]?.id || "");
      const best = data.checkpoints.find((c) => c.variant === "cache" && c.lam === 0.3)
        || data.checkpoints[0];
      setCheckpoint(best?.id || "");
      setError("");
    }).catch((e) => active && setError(e.message));
    return () => { active = false; };
  }, [refresh]);

  useEffect(() => {
    if (!meta) return;
    const key = window.location.hash.match(/^#episode=([a-f0-9]{32})$/)?.[1];
    if (!key) return;
    let active = true;
    api(`/api/episodes/${key}`).then((data) => {
      if (active) {
        setJob(data); setSelected(data.turns.length - 1);
        setMode(data.mode || "trained"); setSeed(data.seed ?? 0);
        if (data.task?.id) setTask(data.task.id);
        if (data.checkpoint) setCheckpoint(data.checkpoint);
      }
    }).catch((e) => active && setError(e.message));
    return () => { active = false; };
  }, [meta]);

  useEffect(() => {
    if (!job?.id || job.status !== "running") return;
    let disposed = false;
    let timer;
    let have = job.turns?.length || 0;
    async function poll() {
      try {
        // Only new turns come back, so each poll stays small as the episode grows.
        const data = await api(`/api/episodes/${job.id}?since=${have}`);
        if (disposed) return;
        setJob((prev) => {
          const turns = [...(prev?.turns || []).slice(0, data.turns_from || 0), ...(data.turns || [])];
          have = turns.length;
          return { ...data, turns };
        });
        if (data.status === "running") timer = setTimeout(poll, 1000);
      } catch (e) {
        if (disposed) return;
        setError(e.message);
        // A 404 means the server restarted or dropped the job: stop instead of
        // leaving Run disabled forever.
        if (e.status === 404) setJob((prev) => ({ ...prev, status: "error", error: e.message }));
        else timer = setTimeout(poll, 3000);
      }
    }
    poll();
    return () => { disposed = true; clearTimeout(timer); };
  }, [job?.id, job?.status]);

  useEffect(() => {
    if (replay || !job?.record || job.status !== "complete") return;
    setRuns((all) => {
      if (all.some((r) => r.id === job.id)) return all;
      const next = [...all, summarize(job)].slice(-30);
      localStorage.setItem(STORE_KEY, JSON.stringify(next));
      return next;
    });
  }, [job?.id, job?.status, job?.record, replay]);

  async function openSaved(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (!Array.isArray(data.turns)) throw new Error("not a Noesis episode file");
      setReplay(true); setJob({ ...data, status: data.status === "running" ? "complete" : data.status });
      setSelected(data.turns.length - 1); setFollow(false); setError("");
      setTab("run");
    } catch (e) { setError(`Could not open that file: ${e.message}`); }
  }
  async function openSample(which = "trained") {
    try {
      const data = await (await fetch("./sample-episodes.json")).json();
      setReplay(true); setRuns(data.episodes.map(summarize));
      setJob(data.episodes.find((e) => e.mode === which) || data.episodes[0]);
      setSelected(0); setFollow(false); setError("");
    } catch (e) { setError(`Could not load the sample: ${e.message}`); }
  }
  useEffect(() => { if (SAMPLE) openSample(); }, []);
  const compareRuns = runs.filter((r) => !job?.task || (r.task === job.task.id && r.seed === job.seed));
  function clearRuns() { localStorage.removeItem(STORE_KEY); setRuns([]); }

  const turns = job?.turns || [];
  useEffect(() => {
    if (follow && turns.length !== lastTurn.current) setSelected(turns.length - 1);
    lastTurn.current = turns.length;
  }, [turns.length, follow]);

  async function start(event) {
    event.preventDefault();
    if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
      setError("Seed must be an integer between 0 and 2147483647.");
      return;
    }
    setStarting(true); setError(""); setJob(null); setReplay(false); setSelected(null); setFollow(true);
    try {
      const result = await api("/api/episodes", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_id: task, checkpoint, seed, mode }),
      });
      window.history.replaceState(null, "", `#episode=${result.id}`);
      setJob({ id: result.id, status: "running", turns: [], phase: "loading", mode });
    } catch (e) { setError(e.message); }
    finally { setStarting(false); }
  }
  async function stop() {
    try {
      await api(`/api/episodes/${job.id}`, { method: "DELETE" });
      setJob((current) => ({ ...current, phase: "stopping_after_current_call" }));
    } catch (e) { setError(e.message); }
  }

  const index = selected ?? turns.length - 1;
  const current = turns[index];
  const billed = turns.filter((t) => t.cost);
  const totalCost = billed.reduce((sum, t) => sum + (t.cost.total_cost || 0), 0);
  const totalTokens = billed.reduce((sum, t) => sum + t.prompt_tokens, 0);
  const cachedTokens = billed.reduce((sum, t) => sum + (t.cost.cached_tokens || 0), 0);
  const edits = turns.filter(isEditTurn).length;
  const compressions = turns.reduce((n, t) => n + memoryActions(t).filter(([, a]) => a === "compress").length, 0);
  const prunes = turns.reduce((n, t) => n + memoryActions(t).filter(([, a]) => a === "prune").length, 0);
  const truncatedCount = turns.filter((t) => t.truncated).length;
  const qwenTime = turns.reduce((n, t) => n + (t.llm_latency_s || 0), 0);
  const waiting = job?.status === "running" && ["loading", "waiting_for_qwen"].includes(job.phase);
  const offline = !meta && Boolean(error);
  const statusText = { running: "Running", error: "Failed", cancelled: "Cancelled", complete: "Complete" }[job?.status] || job?.status;
  const methodInfo = METHODS.find(([key]) => key === mode)?.[2];

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-in">
          <a className="wordmark" href="#overview" onClick={(e) => { e.preventDefault(); setTab("overview"); }}>
            <Logo />Noesis</a>
          <nav className="tabs" aria-label="Sections">
            {TABS.map(([key, label]) => <a key={key} href={`#${key}`} aria-current={tab === key ? "page" : undefined}
              onClick={(e) => { e.preventDefault(); setTab(key); }}>{label}
              {key === "run" && job?.status === "running" && <span className="live-dot" aria-label="running" />}
              {key === "compare" && compareRuns.length > 0 && <span className="count">{compareRuns.length}</span>}
            </a>)}
          </nav>
          <span className={`conn ${meta ? "on" : SAMPLE ? "preview" : offline ? "off" : ""}`}>
            {meta ? `Connected · ${meta.model}` : SAMPLE ? "Static preview" : offline ? "Server offline" : "Connecting…"}
          </span>
        </div>
      </header>

      <main className="page">
      {tab === "overview" && <section className="hero">
        <div className="hero-copy">
          <p className="brand-chip"><Logo busy size={22} />Cache-aware memory control for LLM agents</p>
          <h1>Watch an AI agent work, with and without a <mark>memory controller</mark>.</h1>
          <p className="lead">An LLM agent resends its whole history on every step, so each call costs more than
            the last. Noesis adds a small trained controller that decides, before every call, whether to keep,
            shorten or drop old steps. The aim is a lower bill after prompt-cache discounts, with no drop in
            task success.</p>
          <ol className="pipeline" aria-label="What happens on every turn">
            {PIPELINE.map(([title, text], i) => <li key={title}>
              <span className="step">{i + 1}</span><strong>{title}</strong><p>{text}</p></li>)}
          </ol>
          <div className="cta">
            <button className="primary" onClick={() => setTab("run")}>Run an episode</button>
            <button className="ghost" onClick={() => setTab("guide")}>Read the guide</button>
          </div>
        </div>
        <aside className="try">
          <h2>Try this</h2>
          <ol>
            <li>Open <strong>Run</strong>, keep the defaults and press Run episode.</li>
            <li>Switch Memory manager to <strong>No controller</strong> and run the same task and seed.</li>
            <li>Open <strong>Compare</strong> to see tokens, cost and time side by side.</li>
          </ol>
          <p>One task is a single example. Benchmark numbers come from the evaluation scripts, not this page.</p>
        </aside>
      </section>}

      {tab === "overview" && <section className="band why" aria-labelledby="why-title">
        <div className="why-copy">
          <p className="kicker">The problem</p>
          <h2 id="why-title">A shorter prompt can cost more</h2>
          <p>Model servers cache the start of a prompt they have seen before and bill it at a discount. In this
            site's pricing profile a cached token costs 0.1× an uncached one. Removing an early step makes the prompt
            shorter, but every token after the edit leaves the cache and is billed in full again.</p>
          <p>So the question is not only <em>what</em> to remove but <em>when</em>. Noesis learns both.</p>
        </div>
        <PromptStack />
      </section>}

      {tab === "overview" && <section className="band" aria-labelledby="ctrl-title">
        <p className="kicker">The controller</p>
        <h2 id="ctrl-title">A small policy beside a frozen model</h2>
        <div className="cols3">
          <div><h3>Sees</h3><p>For each past step: its age, size, type and how much of the prompt follows it.
            For the call: how full the context is, how much was cached last turn and the provider's cache price.</p></div>
          <div><h3>Decides</h3><p>A gate chooses whether to edit at all this turn. If it edits, each past step
            gets KEEP, COMPRESS or PRUNE. Actions that are not allowed get probability zero.</p></div>
          <div><h3>Learns from</h3><p>Task success minus the simulated bill after cache discounts, trained with
            PPO. Only the controller has weights to train; Qwen is never fine-tuned.</p></div>
        </div>
      </section>}

      {tab === "overview" && <section className="band" aria-labelledby="mm-title">
        <p className="kicker">Compare against</p>
        <h2 id="mm-title">Memory managers you can run</h2>
        <ul className="mm">
          {METHODS.map(([key, label, text]) => <li key={key}>
            <div><strong>{label}</strong><p>{text}</p></div>
            <button className="ghost" onClick={() => { setMode(key); setTab("run"); }}>Run this</button>
          </li>)}
        </ul>
      </section>}

      {tab === "run" && <div className="workspace">
        <form className="console" onSubmit={start} aria-labelledby="run-title">
          <h2 id="run-title">Run an episode</h2>
          {SAMPLE && !meta && <p className="note">This preview has no model server, so live runs are off.
            A sample episode is shown instead.</p>}
          {error && !(SAMPLE && offline && !error.startsWith("Could not")) && <div className="alert" role="alert">{error}
            {!meta && !SAMPLE && <button type="button" className="ghost" onClick={() => setRefresh((n) => n + 1)}>Retry</button>}
          </div>}
          {!meta && !error && !SAMPLE && <p className="note" role="status">Loading tasks and checkpoints…</p>}
          <fieldset disabled={!meta || busy}>
            <label>Task
              <select value={task} onChange={(e) => setTask(e.target.value)}>
                {(meta?.tasks || [{ id: "", label: "No tasks loaded" }]).map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
              </select></label>
            <label>Memory manager
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                {METHODS.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
              </select>
              <small>{methodInfo}</small></label>
            <div className="row">
              <label>Controller checkpoint
                <select value={checkpoint} onChange={(e) => setCheckpoint(e.target.value)}>
                  {(meta?.checkpoints || [{ id: "", variant: "–" }]).map((c) => <option key={c.id} value={c.id}>
                    {c.id ? `PPO ${c.variant} · λ ${c.lam} · seed ${c.seed}` : "None loaded"}</option>)}
                </select></label>
              <label className="seed">Seed
                <input type="number" min="0" max="2147483647" step="1" value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))} /></label>
            </div>
            <button className="primary" type="submit" disabled={!task || !checkpoint}>
              {busy ? "Episode running…" : "Run episode"}</button>
          </fieldset>
          <div className="console-foot">
            <label className="file-open">Open a saved episode
              <input type="file" accept="application/json,.json" onChange={openSaved} /></label>
            {SAMPLE && <button type="button" className="link" onClick={() => openSample()}>Reload sample</button>}
          </div>
        </form>

      {job ? <section className="run" aria-label="Episode">
        <div className="section-head">
          <div>
            <p className="kicker">{job.sample ? "Sample episode" : replay ? "Saved episode" : "Live episode"}
              {" · "}{methodName(job.mode || "trained")}{job.seed != null && ` · seed ${job.seed}`}</p>
            <h2 className="with-logo">{waiting && <Logo busy size={26} />}{job.record ? terminalLabel(job.record.terminal_reason)
              : job.status === "error" ? "Episode failed"
              : job.status === "cancelled" ? "Episode cancelled"
              : job.phase === "waiting_for_qwen" ? `Waiting for Qwen · turn ${job.next_turn}` : "Starting episode…"}</h2>
          </div>
          <div className="actions">
            {waiting && <span className="spinner" aria-hidden="true" />}
            <span className={`pill ${job.status}`} role="status">{statusText}</span>
            {job.status === "running" && <button className="ghost" onClick={stop}>Stop after this call</button>}
            {!job.sample && <button className="ghost" onClick={() => download(job)}
              disabled={!turns.length && !job.record}>Download JSON</button>}
          </div>
        </div>

        {job.sample && <div className="sample-bar">
          <p>Recorded run of the real system (Qwen 14B on vLLM, ALFWorld validation task 1, seed 0), replayed
            without a server. One episode is a single example; see Compare for the benchmark.</p>
          <div className="seg" role="group" aria-label="Sample memory manager">
            {["trained", "full_history", "obs_masking"].map((m) => <button key={m} aria-pressed={job.mode === m}
              onClick={() => openSample(m)}>{methodName(m)}</button>)}
          </div>
        </div>}
        {job.error && <div className="alert" role="alert">{job.error}</div>}

        {job.task && <p className="goal"><span>Goal</span>{job.task.instruction}</p>}

        <dl className="kpis">
          <div><dt>Model calls</dt><dd>{billed.length}</dd></div>
          <div><dt>Prompt tokens sent</dt><dd>{integer(totalTokens)}</dd></div>
          <div><dt>Cached share</dt><dd>{pct(totalTokens ? cachedTokens / totalTokens : 0)}</dd></div>
          <div><dt>Simulated cost</dt><dd>{totalCost.toFixed(5)}</dd></div>
        </dl>
        <p className="kpi-line">
          <span><b>{edits}</b> edit turns</span><span><b>{compressions}</b> compressed</span>
          <span><b>{prunes}</b> pruned</span>
          {qwenTime > 0 && <span><b>{qwenTime.toFixed(1)} s</b> Qwen time</span>}
          {truncatedCount > 0 && <span className="warn"><b>{truncatedCount}</b> replies cut at max tokens</span>}
        </p>

        <CostChart turns={turns} selected={selected} onSelect={(i) => { setSelected(i); setFollow(false); }} />

        {job.initial_observation && <details className="quiet"><summary>Initial room description</summary>
          <pre>{job.initial_observation}</pre></details>}

        {turns.length > 0 && <div className="trace">
          <div className="trace-list">
            <div className="list-head"><h3>Turns</h3>
              {!replay && <label className="toggle"><input type="checkbox" checked={follow}
                onChange={(e) => { setFollow(e.target.checked); if (e.target.checked) setSelected(turns.length - 1); }} />
                Follow latest</label>}</div>
            <nav aria-label="Episode turns">
              {turns.map((t, i) => <button key={i} aria-current={index === i ? "true" : undefined}
                onClick={() => { setSelected(i); setFollow(false); }}>
                <span className="tn">{pad(i + 1)}</span>
                <span className="tb"><strong>{actionText(t)}</strong>
                  <small>{integer(t.prompt_tokens)} tok{cachedShare(t) != null && ` · ${pct(cachedShare(t))} cache`}
                    {t.llm_latency_s != null && ` · ${t.llm_latency_s.toFixed(1)}s`}</small></span>
                {isEditTurn(t) && <b className="edit-dot" title="Memory edit" />}
                {t.truncated && <span className="tag">cut</span>}
              </button>)}
            </nav>
          </div>

          {current && <article className="detail">
            <header><h3>Turn {index + 1}</h3>
              <span className={`decision${isEditTurn(current) ? " edit" : ""}`}>{decisionLabel(current)}</span></header>

            <h4>Qwen output</h4>
            {current.truncated && <p className="note">This reply hit the max-token limit; the action was parsed from cut-off text.</p>}
            <pre>{current.llm_text || "Not sent: the full prompt exceeded the context budget."}</pre>
            <h4>ALFWorld response</h4>
            <pre>{current.observation || "No environment step."}</pre>

            <h4>Memory decision</h4>
            {current.p_edit != null ? <div className="gate">
              <div className="gate-row"><span>Edit gate</span><span className="num">{current.p_edit.toFixed(3)}
                <small> / threshold {(current.edit_threshold ?? .5).toFixed(2)}</small></span></div>
              <span className="gatebar" role="meter" aria-valuemin="0" aria-valuemax="1" aria-valuenow={current.p_edit}
                aria-label="Controller edit probability">
                <span style={{ width: `${100 * current.p_edit}%` }} />
                <i style={{ left: `${100 * (current.edit_threshold ?? .5)}%` }} />
              </span>
            </div> : <p className="muted small">The trained controller's gate was not consulted this turn.</p>}
            <dl className="facts">
              <div><dt>Decided by</dt><dd>{methodName(current.decision_source === "trained_controller" ? "trained" : current.decision_source)}</dd></div>
              {current.decision_source !== "trained_controller" && current.trained_decision && <div>
                <dt>Controller would have</dt><dd>{current.trained_decision.edit
                  ? JSON.stringify(current.trained_decision.actions) : "kept the history"}</dd></div>}
              {current.prompt_fill_before != null && <div><dt>Prompt fill before</dt>
                <dd className="num">{(current.prompt_fill_before * 100).toFixed(1)}%</dd></div>}
              <div><dt>Prompt size</dt><dd className="num">{integer(current.total_prompt_tokens)}
                <small> = {integer(current.fixed_prompt_tokens)} fixed + {integer(current.memory_tokens)} memory · budget {integer(job.context_limit)}</small></dd></div>
              {current.llm_latency_s != null && current.cost && <div><dt>Timing</dt><dd className="num">
                Qwen {current.llm_latency_s.toFixed(2)} s
                {current.controller_latency_s != null && ` · decision ${(1000 * current.controller_latency_s).toFixed(2)} ms`}</dd></div>}
            </dl>
            {current.selection_reason === "no_eligible_observation" && <p className="muted small">
              No older observation supports both operations, so the trained recommendation was used.</p>}

            <details className="quiet"><summary>Memory items ({current.items.length})</summary>
              {current.items.map((item) => <div className="memory" key={item.id}>
                <p><b>{item.id}</b> {item.type} · {current.actions[item.id] ||
                  (item.status === "pruned" ? "archived" : "keep")} · {item.status}</p>
                <pre>{item.text}</pre>
              </div>)}
            </details>
            <details className="quiet"><summary>Cache accounting for this call</summary>
              <pre>{JSON.stringify(current.cost, null, 2)}</pre></details>
            {current.provider_usage && <details className="quiet"><summary>Provider-reported usage</summary>
              <pre>{JSON.stringify(current.provider_usage, null, 2)}</pre></details>}
          </article>}
        </div>}
      </section> : <section className="run empty">
        <h2 className="with-logo"><Logo busy size={30} />No episode yet</h2>
        <p>Pick a task and a memory manager, then press <strong>Run episode</strong>. Each model call appears here as
          soon as it finishes. You can also open an episode file saved from an earlier run.</p>
        <p className="picked"><span>Selected</span><strong>{methodName(mode)}</strong>
          {METHODS.find(([key]) => key === mode)?.[2]}</p>
        <dl className="kpis ghost-kpis" aria-label="Measures shown after a run">
          {["Model calls", "Prompt tokens sent", "Cached share", "Simulated cost"].map((label) =>
            <div key={label}><dt>{label}</dt><dd>—</dd></div>)}
        </dl>
        <div className="ghost-chart" aria-hidden="true">
          {[2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8.5, 9].map((h, i) => <span key={i} style={{ height: `${h * 10}%` }} />)}
        </div>
        <p className="muted small">Cost per model call, split into uncached input, cache read, cache write and output,
          fills in here. Click any bar to open that turn's prompt, reply and memory decision.</p>
      </section>}
      </div>}

      {tab === "compare" && <Benchmark />}
      {tab === "compare" && (compareRuns.length ? <Comparison runs={compareRuns} onClear={clearRuns} />
        : <section className="band empty compare-empty">
          <div>
            <h2 className="with-logo"><Logo busy size={30} />Nothing to compare yet</h2>
            <p>Finished runs on the same task and seed collect here. Run one episode with the Noesis controller and
              one with <strong>No controller</strong>, then come back.</p>
            <ol className="steps">
              <li>Run the default task with <strong>Noesis controller</strong>.</li>
              <li>Run the same task and seed with <strong>No controller</strong>.</li>
              <li>Add a rule such as <strong>Observation masking</strong> to see a third point.</li>
            </ol>
            <button className="primary" onClick={() => setTab("run")}>Go to Run</button>
          </div>
          <div className="ghost-table" aria-hidden="true">
            <div className="gt-head"><span>Memory manager</span><span>Prompt tokens</span><span>Simulated cost</span><span>Qwen / call</span></div>
            {["Noesis controller", "No controller", "Observation masking"].map((name) =>
              <div key={name} className="gt-row"><span>{name}</span><i /><i /><i /></div>)}
            <p>Each column also shows the change against <strong>No controller</strong>.</p>
          </div>
        </section>)}

      {tab === "guide" && <Guide onRun={(key) => { setMode(key); setTab("run"); }} />}
      </main>

      <footer>Noesis · cache-aware memory control for LLM agents · Only ALFWorld validation tasks are exposed.</footer>
    </div>
  );
}
