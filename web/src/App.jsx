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
            {job?.status === "running" && <button onClick={stop}>Stop after current call</button>}
          </div>
          <p className="provenance">Frozen agent: <strong>{meta.model}</strong> · Controller inference:
            CPU MLP · No training or threshold tuning during this demonstration.</p>
          {mode === "balanced_exploration" && <p className="exploration-notice">
            <strong>Automatic demonstration rule—not learned behavior.</strong> At ≥80% prompt-budget
            usage, choose COMPRESS or PRUNE with equal probability for one eligible older observation.
            Otherwise use the trained controller. Masks and protected content remain enforced.
            Neither both sampled actions nor task success is guaranteed.
          </p>}
        </>}
      </section>
      {job && <section aria-label="Live episode">
        <div className="run-heading">
          <h2>{job.record ? terminalLabel(job.record.terminal_reason)
            : job.status === "error" ? "Episode failed"
            : job.status === "cancelled" ? "Episode cancelled"
            : job.phase === "waiting_for_qwen" ? `Waiting for Qwen · turn ${job.next_turn}` : "Starting episode…"}</h2>
          <span className={`status ${job.record?.success ? "success" : ""}`} role="status">{job.status}</span>
        </div>
        {job.error && <p className="error" role="alert">{job.error}</p>}
        <p className={job.mode === "balanced_exploration" ? "exploration-notice" : "provenance"}>
          <strong>Run mode: {job.mode === "balanced_exploration" ? "Balanced exploration (automatic 50/50 rule)" : "Trained controller"}</strong>
          {job.exploration_seed != null && <> · Episode seed {job.seed} · Effective sampling seed {job.exploration_seed}</>}
          {job.mode === "balanced_exploration" && <> · Trigger: {Math.round((job.exploration_threshold || .8) * 100)}% of prompt budget.
            Sampled edits are not decisions learned by the checkpoint. Identical states and seeds reproduce sampling;
            model outputs may still vary.</>}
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
        </dl>
        <p className="disclosure">Cost and cached-token estimates come from the configured prefix-cache
          simulator. They are not a dollar bill or measured vLLM cache hits. A shorter prompt need not
          be cheaper. Failed episodes stay visible; success is not guaranteed.</p>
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
                <small>{t.decision_source === "balanced_exploration" ? "50/50 exploration rule" : "Trained controller"}</small>
              </button>)}
            </nav>
            {current && <article className="turn-detail">
              <h3>Turn {(selected ?? turns.length - 1) + 1}</h3>
              <h4>Qwen output</h4><pre>{current.llm_text || "Not sent: full prompt exceeded the context budget."}</pre>
              <h4>ALFWorld response</h4><pre>{current.observation || "No environment step."}</pre>
              <h4>Executed memory decision</h4>
              <p><strong>{decisionLabel(current)}</strong></p>
              <p>Source: {current.decision_source === "balanced_exploration"
                ? "Balanced exploration—automatic 50/50 rule, not learned."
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
      <footer>Only validation tasks are exposed. Context overflow and environment failures are reported, never silently repaired.</footer>
    </main>
  );
}
