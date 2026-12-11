import { useEffect, useRef, useState } from "react";
import "./styles.css";

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}
const integer = (n) => Number(n || 0).toLocaleString();
const terminalLabel = (reason) => ({
  success: "Task solved",
  context_overflow: "Stopped: context budget exceeded",
  step_limit: "Stopped: step limit reached",
  fatal_error: "Stopped: environment error",
  env_done: "Task ended without success",
}[reason] || reason);
const memoryActions = (turn) => Object.entries(turn.actions || {}).filter(([, action]) => action !== "keep");
const decisionLabel = (turn) => {
  const changed = memoryActions(turn);
  return changed.length ? changed.map(([id, action]) => `${action.toUpperCase()} ${id}`).join(", ")
    : turn.edit ? "KEEP items (EDIT gate)" : "KEEP history (NO_EDIT)";
};

const COST_PARTS = [
  ["input_cost", "Uncached input", "var(--c-input)"],
  ["cache_read_cost", "Cache read", "var(--c-read)"],
  ["cache_write_cost", "Cache write", "var(--c-write)"],
  ["output_cost", "Output", "var(--c-output)"],
];
const cachedShare = (turn) => (turn.cost?.prompt_tokens ? turn.cost.cached_tokens / turn.cost.prompt_tokens : null);
const isEditTurn = (turn) => memoryActions(turn).length > 0;
const turnCost = (turn) => COST_PARTS.reduce((sum, [key]) => sum + (turn.cost?.[key] || 0), 0);

function CostChart({ turns, selected, onSelect }) {
  const billed = turns.filter((t) => t.cost);
  if (!billed.length) return null;
  const max = Math.max(...turns.map(turnCost)) || 1;
  const editTurns = turns.filter(isEditTurn).length;
  const tickEvery = turns.length <= 20 ? 1 : turns.length <= 60 ? 5 : 10;
  return (
    <figure className="chart">
      <figcaption>
        <span><strong>Simulated cost per turn</strong> · split by cache outcome · ▲ memory edit</span>
        <span>Tallest bar: {max.toFixed(5)} units</span>
      </figcaption>
      {/* Mouse shortcut only; the turn list below is the keyboard path. */}
      <div className="plot" role="img"
        aria-label={`Per-turn simulated cost for ${billed.length} calls, ${editTurns} with memory edits.`}>
        {turns.map((t, i) => {
          const height = (100 * turnCost(t)) / max;
          return <div key={i} className={`col ${selected === i ? "selected" : ""}`} aria-hidden="true"
            title={`Turn ${i + 1}: ${t.cost ? COST_PARTS.map(([k, l]) => `${l} ${(t.cost[k] || 0).toFixed(6)}`).join(" · ") : "prompt not sent"}`}
            onClick={() => onSelect(i)}>
            {isEditTurn(t) && <span className="mark" style={{ bottom: `calc(${height}% + 3px)` }}>▲</span>}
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
      <ul className="legend">{COST_PARTS.map(([k, label, color]) =>
        <li key={k}><span style={{ background: color }} />{label}</li>)}</ul>
    </figure>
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
    async function poll() {
      try {
        const data = await api(`/api/episodes/${job.id}`);
        if (disposed) return;
        setJob(data);
        if (data.status === "running") timer = setTimeout(poll, 1000);
      } catch (e) {
        if (!disposed) { setError(e.message); timer = setTimeout(poll, 3000); }
      }
    }
    poll();
    return () => { disposed = true; clearTimeout(timer); };
  }, [job?.id, job?.status]);

  const turns = job?.turns || [];
  useEffect(() => {
    if (follow && turns.length !== lastTurn.current) setSelected(turns.length - 1);
    lastTurn.current = turns.length;
  }, [turns.length, follow]);

  async function start() {
    if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
      setError("Seed must be an integer between 0 and 2147483647.");
      return;
    }
    setStarting(true); setError(""); setJob(null); setSelected(null); setFollow(true);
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

  const current = turns[selected ?? turns.length - 1];
  const totalCost = turns.reduce((sum, t) => sum + (t.cost?.total_cost || 0), 0);
  const totalTokens = turns.reduce((sum, t) => sum + (t.cost ? t.prompt_tokens : 0), 0);
  const edits = turns.filter((t) => t.edit && Object.values(t.actions).some((a) => a !== "keep")).length;
  const keepTurns = turns.filter((t) => memoryActions(t).length === 0).length;
  const compressions = turns.reduce((n, t) => n + memoryActions(t).filter(([, a]) => a === "compress").length, 0);
  const prunes = turns.reduce((n, t) => n + memoryActions(t).filter(([, a]) => a === "prune").length, 0);
  const truncatedCount = turns.filter((t) => t.truncated).length;
  const waiting = job?.status === "running" && ["loading", "waiting_for_qwen"].includes(job.phase);
  return (
    <main className="frame">
      <header className="masthead">
        <div><h1>Noesis</h1><p>Live ALFWorld task execution</p></div>
        <span className="environment">ALFWorld · valid_seen</span>
      </header>
      <section aria-labelledby="run-title">
        <h2 id="run-title">Watch the agent solve a household task.</h2>
        <p className="intro">Your trained MLP manages memory before each call. The frozen Qwen model
          reads that memory and selects an action. ALFWorld executes it and returns the next observation.
          Nothing runs until you press Run.</p>
        {error && <div className="error" role="alert">{error}
          {!meta && <button onClick={() => setRefresh((n) => n + 1)}>Retry connection</button>}
        </div>}
        {!meta && !error && <p role="status">Loading ALFWorld tasks and trained checkpoints…</p>}
        {meta && <>
          <div className="controls">
            <label>Task<select value={task} disabled={busy} onChange={(e) => setTask(e.target.value)}>
              {meta.tasks.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
            </select></label>
            <label className="checkpoint">Trained controller
              <select value={checkpoint} disabled={busy} onChange={(e) => setCheckpoint(e.target.value)}>
                {meta.checkpoints.map((c) => <option key={c.id} value={c.id}>
                  PPO {c.variant} · λ={c.lam} · seed {c.seed}
                </option>)}
              </select>
            </label>
            <label>Decision mode
              <select value={mode} disabled={busy} onChange={(e) => setMode(e.target.value)}>
                <option value="trained">Trained controller (unchanged)</option>
                <option value="balanced_exploration">Balanced exploration (50/50 rule)</option>
              </select>
            </label>
            <label>Episode seed
              <input type="number" min="0" max="2147483647" step="1" value={seed}
                disabled={busy} onChange={(e) => setSeed(Number(e.target.value))} />
            </label>
            <button className="primary" onClick={start} disabled={busy || !task || !checkpoint}>
              {busy ? "Episode running…" : "Run live episode"}
            </button>
          </div>
          <p className="provenance">Frozen agent: <strong>{meta.model}</strong> · Controller inference:
            CPU MLP</p>
          {mode === "balanced_exploration" && <p className="notice">
            Balanced exploration uses a 50/50 rule; it is not learned behavior.</p>}
        </>}
      </section>
      {job && <section aria-label="Live episode">
        <div className="run-heading">
          <h2>{job.record ? terminalLabel(job.record.terminal_reason)
            : job.status === "error" ? "Episode failed"
            : job.status === "cancelled" ? "Episode cancelled"
            : job.phase === "waiting_for_qwen" ? `Waiting for Qwen · turn ${job.next_turn}` : "Starting episode…"}</h2>
          <div className="run-actions">
            {waiting && <span className="spinner" aria-hidden="true" />}
            <span className={`status ${job.record?.success ? "success" : job.record || job.status === "error" ? "failed" : ""}`}
              role="status">{job.record ? (job.record.success ? "Solved" : "Not solved")
                : { running: "Running", error: "Failed", cancelled: "Cancelled", complete: "Complete" }[job.status] || job.status}</span>
            {job.status === "running" && <button onClick={stop}>Stop after current call</button>}
            <button onClick={() => download(job)} disabled={!turns.length && !job.record}>Download episode (JSON)</button>
          </div>
        </div>
        {job.error && <p className="error" role="alert">{job.error}</p>}
        <p className={job.mode === "balanced_exploration" ? "notice" : "provenance"}>
          <strong>Run mode: {job.mode === "balanced_exploration" ? "Balanced exploration (50/50 rule, not learned)" : "Trained controller"}</strong>
          {job.exploration_seed != null && <> · Episode seed {job.seed} · Effective sampling seed {job.exploration_seed}</>}
        </p>
        {job.task && <div className="goal"><h3>Task goal</h3><p>{job.task.instruction}</p></div>}
        {job.initial_observation && <details open={!turns.length}><summary>Initial room observation</summary>
          <pre>{job.initial_observation}</pre></details>}
        <dl className="metrics">
          <div><dt>Completed calls</dt><dd>{turns.filter((t) => t.cost).length}</dd></div>
          <div><dt>Input tokens sent, cumulative</dt><dd>{integer(totalTokens)}</dd></div>
          <div><dt>Memory-edit turns</dt><dd>{edits}</dd></div>
          <div><dt>KEEP-history turns</dt><dd>{keepTurns}</dd></div>
          <div><dt>COMPRESS operations</dt><dd>{compressions}</dd></div>
          <div><dt>PRUNE operations</dt><dd>{prunes}</dd></div>
          <div><dt>Simulated cost units</dt><dd>{totalCost.toFixed(5)}</dd></div>
          {truncatedCount > 0 && <div className="warn-tile"><dt>Replies cut at max tokens</dt><dd className="warn">{truncatedCount}</dd></div>}
        </dl>
        <CostChart turns={turns} selected={selected} onSelect={(i) => { setSelected(i); setFollow(false); }} />
        <p className="disclosure">Simulated cost units, not USD or measured vLLM cache hits.</p>
        {turns.length > 0 && <>
          <div className="trace-heading"><h3>Live action trace</h3>
            <label className="follow"><input type="checkbox" checked={follow}
              onChange={(e) => { setFollow(e.target.checked); if (e.target.checked) setSelected(turns.length - 1); }} />
              Follow latest turn</label></div>
          <div className="trace-layout">
            <nav className="turns" aria-label="Episode turns">
              {turns.map((t, i) => <button key={i} className={selected === i ? "selected" : ""}
                onClick={() => { setSelected(i); setFollow(false); }}>
                <strong>Turn {i + 1}</strong>
                <span>{t.llm_text.match(/Action:\s*(.+)/i)?.[1] || (t.cost ? "No valid action" : "Prompt not sent")}</span>
                <small>{integer(t.prompt_tokens)} tokens · {decisionLabel(t)}</small>
                {cachedShare(t) != null && <span className="bar" aria-hidden="true">
                  <span style={{ width: `${100 * cachedShare(t)}%` }} /></span>}
                {t.cost && <small>{(100 * (cachedShare(t) || 0)).toFixed(0)}% cached
                  {t.llm_latency_s != null && <> · {t.llm_latency_s.toFixed(1)} s</>}</small>}
                {(isEditTurn(t) || t.truncated || t.decision_source === "balanced_exploration") && <span>
                  {isEditTurn(t) && <span className="tag edit">Edit</span>}{" "}
                  {t.truncated && <span className="tag">Truncated</span>}{" "}
                  {t.decision_source === "balanced_exploration" && <span className="tag">50/50 rule</span>}
                </span>}
              </button>)}
            </nav>
            {current && <article className="turn-detail">
              <h3>Turn {(selected ?? turns.length - 1) + 1}</h3>
              <h4>Qwen output</h4>
              {current.truncated && <p className="notice" role="note">This reply hit the max-token limit and was cut off;
                the action below was parsed from incomplete text.</p>}
              <pre>{current.llm_text || "Not sent: full prompt exceeded the context budget."}</pre>
              {current.llm_latency_s != null && current.cost && <p className="accounting">Qwen call latency: {current.llm_latency_s.toFixed(2)} s</p>}
              <h4>ALFWorld response</h4><pre>{current.observation || "No environment step."}</pre>
              <h4>Executed memory decision</h4>
              <p><strong>{decisionLabel(current)}</strong></p>
              {current.p_edit != null ? <div className="gate">
                <span>Controller p(EDIT) <strong>{current.p_edit.toFixed(3)}</strong> · edit threshold {(current.edit_threshold ?? .5).toFixed(2)}</span>
                <span className="gatebar" role="meter" aria-valuemin="0" aria-valuemax="1" aria-valuenow={current.p_edit}
                  aria-label="Controller edit probability">
                  <span style={{ width: `${100 * current.p_edit}%` }} />
                  <i style={{ left: `${100 * (current.edit_threshold ?? .5)}%` }} />
                </span>
                <small>Red line marks the threshold; the gate edits at or above it.</small>
              </div> : <p className="accounting">No editable memory item this turn; the edit gate was not consulted.</p>}
              <p>Source: {current.decision_source === "balanced_exploration"
                ? "Balanced exploration (50/50 rule)."
                : "Trained controller."}
                {current.prompt_fill_before != null && <> Prompt fill before edits: {(current.prompt_fill_before * 100).toFixed(1)}%.</>}
              </p>
              {current.decision_source === "balanced_exploration" && <p>
                Original trained recommendation: {current.trained_decision?.edit
                  ? JSON.stringify(current.trained_decision.actions) : "NO_EDIT (keep history)"}.
              </p>}
              {current.selection_reason === "no_eligible_observation" && <p>
                No older observation supports both valid operations; used the trained recommendation.
              </p>}
              <p className="accounting">Full serialized input: {integer(current.total_prompt_tokens)} tokens =
                {" "}{integer(current.fixed_prompt_tokens)} protected + {integer(current.memory_tokens)} memory.
                {" "}Budget: {integer(job.context_limit)}.</p>
              <details><summary>Memory items and actions ({current.items.length})</summary>
                {current.items.map((item) => <div className="memory" key={item.id}>
                  <strong>{item.id} · {item.type} · {current.actions[item.id] ||
                    (item.status === "pruned" ? "archived (not in prompt)" : "keep")} · {item.status}</strong>
                  <pre>{item.text}</pre>
                </div>)}
              </details>
              <details><summary>Per-call simulated cache accounting</summary><pre>{JSON.stringify(current.cost, null, 2)}</pre></details>
              {current.provider_usage && <details><summary>Provider-reported usage (separate measurement)</summary>
                <pre>{JSON.stringify(current.provider_usage, null, 2)}</pre></details>}
            </article>}
          </div>
        </>}
      </section>}
      {!job && <section className="empty"><h3>Ready when you are</h3><p>Select a validation task and a trained
        checkpoint. Actions and observations will appear here as each real model call finishes.</p></section>}
      <footer>Only validation tasks are exposed.</footer>
    </main>
  );
}
