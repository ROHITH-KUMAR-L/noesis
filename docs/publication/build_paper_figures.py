#!/usr/bin/env python3
"""Paper figure set for the Noesis memory controller.

Every label is read from the repository: module paths, dataclass fields, tensor
shapes, reward terms, config values and measured aggregates. Nothing here is a
placeholder.

    python docs/publication/build_paper_figures.py > /tmp/paper.json
"""

from __future__ import annotations

import json
import sys

# --------------------------------------------------------------------- tokens
INK = "#101820"
MUTED = "#47586A"
FAINT = "#5A6B7C"
LINE = "#D6DFE7"
HAIR = "#E8EDF2"
PANEL = "#F5F8FA"
WHITE = "#FFFFFF"
ACC = "#0C6B5D"
ACC_SOFT = "#E2F0EC"
MODEL = "#2A4A7F"
MODEL_SOFT = "#E6EDF8"
RISK = "#8C3A2B"
RISK_SOFT = "#FAEAE6"
EVID = "#7A5B12"
EVID_SOFT = "#FBF2DA"

W, H = 1500, 940
M = 56
CW = W - 2 * M
COL = [0, 1560]
ROW = [0, 1040, 2080, 3120]

# type scale — nothing below 10px (review floor)
T_LABEL = 10
T_BODY = 10.4
T_MONO = 10.3
T_TITLE = 13
T_SUB = 10
T_FOOT = 10


class B:
    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, action: str, **args) -> None:
        self.steps.append({"action": action, "args": args})

    def text(
        self,
        p,
        name,
        x,
        y,
        w,
        h,
        body,
        size=T_BODY,
        weight=500,
        color=INK,
        align="left",
        lh="140%",
        tracking=0,
        v="top",
    ):
        self.add(
            "canvas.create-node",
            type="text",
            name=f"{p}/{name}",
            parentId=p,
            x=x,
            y=y,
            w=w,
            h=h,
            text=body,
            fontSize=size,
            fontWeight=weight,
            fill=color,
            align=align,
            lineHeight=lh,
            letterSpacing=tracking,
            vAlign=v,
        )

    def rect(self, p, name, x, y, w, h, fill, radius=0, stroke=None, width=0):
        self.add(
            "canvas.create-node",
            type="rect",
            name=f"{p}/{name}",
            parentId=p,
            x=x,
            y=y,
            w=w,
            h=h,
            fill=fill,
            stroke=stroke or fill,
            strokeWidth=width,
            radius=radius,
        )

    def rule(self, p, name, x, y, w, color=LINE, t=1):
        self.rect(p, name, x, y, w, t, color)

    def vrule(self, p, name, x, y, h, color=LINE, t=1):
        self.rect(p, name, x, y, t, h, color)

    def box(
        self,
        p,
        name,
        x,
        y,
        w,
        h,
        title,
        sub="",
        body="",
        fill=WHITE,
        accent=LINE,
        title_color=INK,
        size=T_BODY,
        radius=8,
        pad=12,
        title_size=T_TITLE,
    ):
        self.rect(p, name, x, y, w, h, fill, radius=radius, stroke=accent, width=1.2)
        self.rect(p, f"{name}/bar", x, y, 3, h, accent, radius=1.5)
        self.text(
            p, f"{name}/t", x + pad, y + 7, w - 2 * pad, 20, title, title_size, 700, title_color
        )
        dy = y + 29
        if sub:
            self.text(p, f"{name}/s", x + pad, dy, w - 2 * pad, 16, sub, T_SUB, 500, FAINT)
            dy += 18
        if body:
            self.text(
                p,
                f"{name}/b",
                x + pad,
                dy,
                w - 2 * pad,
                h - (dy - y) - 6,
                body,
                size,
                500,
                MUTED,
                lh="150%",
            )

    def mono(self, p, name, x, y, w, h, body, size=T_MONO, color=INK):
        self.text(p, name, x, y, w, h, body, size, 600, color, lh="152%")

    def arrow(self, p, name, x1, y1, x2, y2, color=MUTED, dashed=False, t=1.6):
        dash = [6, 5] if dashed else None
        self.add(
            "vector.create",
            name=f"{p}/{name}/l",
            parentId=p,
            d=f"M {x1} {y1} L {x2} {y2}",
            stroke=color,
            strokeWidth=t,
            strokeCap="round",
            strokeDash=dash,
        )
        s = 8
        if abs(y2 - y1) < 1:
            d = 1 if x2 > x1 else -1
            head = f"M {x2} {y2} L {x2 - s * d} {y2 - 4.5} L {x2 - s * d} {y2 + 4.5} Z"
        elif abs(x2 - x1) < 1:
            d = 1 if y2 > y1 else -1
            head = f"M {x2} {y2} L {x2 - 4.5} {y2 - s * d} L {x2 + 4.5} {y2 - s * d} Z"
        else:
            import math

            a = math.atan2(y2 - y1, x2 - x1)
            left = (x2 - s * math.cos(a - 0.45), y2 - s * math.sin(a - 0.45))
            right = (x2 - s * math.cos(a + 0.45), y2 - s * math.sin(a + 0.45))
            head = f"M {x2} {y2} L {left[0]:.1f} {left[1]:.1f} L {right[0]:.1f} {right[1]:.1f} Z"
        self.add(
            "vector.create",
            name=f"{p}/{name}/h",
            parentId=p,
            d=head,
            fill=color,
            stroke=color,
            strokeWidth=1,
        )

    def head(self, p, num, title, sub):
        self.rect(p, "num", M, 38, 48, 48, INK, radius=10)
        self.text(p, "num/t", M, 48, 48, 30, num, 15, 700, WHITE, align="center")
        self.text(p, "title", M + 64, 32, 1180, 40, title, 30, 700, INK, lh="112%", tracking=-0.8)
        self.text(p, "sub", M + 64, 82, 1200, 28, sub, 11, 500, MUTED, lh="145%")
        self.rule(p, "rule", M, 126, CW, LINE, 1)

    def footer(self, p, text):
        self.text(p, "foot", M, 892, CW, 24, text, T_FOOT, 500, FAINT)


def frame(b: B, name, x, y, fill=WHITE):
    b.add(
        "frame.create",
        name=name,
        x=x,
        y=y,
        w=W,
        h=H,
        fill=fill,
        stroke="#DFE6EC",
        strokeWidth=1,
        radius=0,
    )


# ---------------------------------------------------------------- pre-flight
def audit(steps: list[dict]) -> list[str]:
    """Estimate wrapped height per text node and text-vs-text overlap, per frame.

    Cheap pre-flight: the canvas reviewer measures with the real font, but this
    catches the gross errors before a 600-step round trip.
    """
    import math

    frames: dict[str, dict] = {}
    for s in steps:
        if s["action"] == "frame.create":
            frames[s["args"]["name"]] = {"texts": [], "rects": []}
    for s in steps:
        a, g = s["action"], s["args"]
        if a != "canvas.create-node" or g.get("parentId") not in frames:
            continue
        f = frames[g["parentId"]]
        if g["type"] == "rect":
            f["rects"].append((g["name"], g["x"], g["y"], g["w"], g["h"]))
        elif g["type"] == "text":
            size = g["fontSize"]
            cw = size * 0.53 * (1.04 if g["fontWeight"] >= 700 else 1.0)
            lines = 0
            for line in g["text"].split("\n"):
                lines += max(1, math.ceil(len(line) * cw / max(g["w"] - 2, 1)))
            lh = float(str(g["lineHeight"]).rstrip("%")) / 100
            need = lines * size * lh
            f["texts"].append((g["name"], g["x"], g["y"], g["w"], g["h"], need, lines, size))

    out = []
    for fname, f in frames.items():
        for name, _x, _y, _w, h, need, lines, size in f["texts"]:
            if size < 10:
                out.append(f"{fname}: {name} is {size}px")
            if need > h + 1:
                out.append(
                    f"{fname}: {name} needs {need:.0f}px, box is {h}px ({lines} lines @ {size}px)"
                )
        ts = f["texts"]
        for i in range(len(ts)):
            n1, x1, y1, w1, h1, need1, _, _ = ts[i]
            for j in range(i + 1, len(ts)):
                n2, x2, y2, w2, h2, need2, _, _ = ts[j]
                ox = min(x1 + w1, x2 + w2) - max(x1, x2)
                oy = min(y1 + max(h1, need1), y2 + max(h2, need2)) - max(y1, y2)
                if ox > 4 and oy > 4:
                    out.append(f"{fname}: {n1} ✕ {n2} overlap {ox:.0f}×{oy:.0f}px")
        for _name, _x, _y, _w, _h in f["rects"]:
            pass
    return out


# ======================================================= P1 · system ownership
def p1(b: B):
    p = "P1 · System map"
    frame(b, p, COL[0], ROW[0], "#FFFFFF")
    b.head(
        p,
        "P1",
        "What owns state, and what is a pure function of it",
        "Three modules hold mutable state; everything below them is called with state in "
        "and returns a value out. Arrows name the payload, not the control flow.",
    )

    b.text(
        p, "r1", M, 142, 400, 18, "ENTRY POINTS  ·  CONFIG IN", T_LABEL, 700, FAINT, tracking=1.2
    )
    ent = [
        ("configs/*.yaml", "ppo_alfworld · evaluation · pricing", 56, 166, 300),
        ("controller/train.py", "rollout · PPO update · checkpoint", 380, 166, 320),
        ("evaluation/run_eval.py", "plan · workers · records", 724, 166, 340),
        ("web/app.py", "FastAPI live demo (uvicorn)", 1088, 166, 356),
    ]
    for title, sub, x, y, w in ent:
        b.box(p, f"ent/{title}", x, y, w, 66, title, sub, accent=LINE, fill=WHITE)

    b.text(p, "r2", M, 252, 150, 18, "LOOP STATE", T_LABEL, 700, ACC, tracking=1.2)
    b.box(
        p,
        "ControllerEnv",
        56,
        288,
        400,
        128,
        "ControllerEnv",
        "controller/env.py  ·  the RL wrapper",
        "reset(task, seed) -> Observation\nstep(gate, actions)\n  -> (obs, reward, done, info)",
        fill=ACC_SOFT,
        accent=ACC,
        title_color=ACC,
    )
    b.box(
        p,
        "AgentEpisode",
        480,
        288,
        520,
        128,
        "AgentEpisode",
        "envs/agent_loop.py  ·  owns turn counter, store, meters",
        "begin() · advance(decision) · record(method)\none instance = one "
        "(task_id, seed)\nand exactly one terminal reason",
        fill=ACC_SOFT,
        accent=ACC,
        title_color=ACC,
    )
    b.box(
        p,
        "MemoryStore",
        1024,
        288,
        420,
        128,
        "MemoryStore",
        "memory/store.py",
        "add · get · active_items\n"
        "apply(op, id, compressor) -> OperationResult\nprovenance() · archived_items()",
        fill=ACC_SOFT,
        accent=ACC,
        title_color=ACC,
    )

    b.text(
        p,
        "r3",
        M,
        442,
        900,
        18,
        "CALLED OBJECTS  ·  NO STATE OF THEIR OWN  ·  ORDERED AS IN P2",
        T_LABEL,
        700,
        MODEL,
        tracking=1.2,
    )
    row3 = [
        (
            "build_observation",
            "controller/features.py",
            "128 × 12 item feats\n+ 11 global feats\naction_mask",
        ),
        (
            "ControllerNet",
            "controller/policy.py",
            "item 23 → 128\ncontext 267 → 128\ngate · item · value",
        ),
        (
            "AgentPromptSerializer",
            "envs/agent_prompt.py",
            "prefix + active items\ntoken_ids + spans",
        ),
        ("LLMBackend", "llm/backend.py", "vLLM · Qwen2.5-14B\ntemperature 0"),
        ("AlfWorldEnv", "envs/alfworld.py", "text observations\nstep → obs, reward"),
    ]
    for i, (title, sub, body) in enumerate(row3):
        b.box(
            p,
            f"svc/{i}",
            56 + i * 280,
            466,
            268,
            118,
            title,
            sub,
            body,
            fill=MODEL_SOFT,
            accent=MODEL,
            title_color=MODEL,
            title_size=11.5,
        )

    b.text(
        p,
        "r4",
        M,
        620,
        900,
        18,
        "ARTIFACTS  ·  WRITTEN BY AgentEpisode.record() AND save_checkpoint()",
        T_LABEL,
        700,
        EVID,
        tracking=1.2,
    )
    arts = [
        ("records.jsonl", "one row per (method, task, seed)", 56, 644, 380),
        ("summary.json", "aggregates + protocol identity", 460, 644, 340),
        ("checkpoints/*.pt", "best.pt · last.pt · recovery.pt", 824, 644, 320),
        ("figures / tables", "rebuilt from records, never edited", 1168, 644, 276),
    ]
    for title, sub, x, y, w in arts:
        b.box(
            p,
            f"art/{title}",
            x,
            y,
            w,
            74,
            title,
            sub,
            fill=EVID_SOFT,
            accent=EVID,
            title_color=EVID,
            title_size=11.5,
        )

    # entry → loop (short, straight, no crossing)
    b.arrow(p, "a1", 206, 232, 206, 288, ACC)
    b.text(p, "a1/t", 214, 246, 260, 20, "LoopConfig · RewardConfig", T_LABEL, 600, MUTED)
    b.arrow(p, "a2", 540, 232, 540, 288, ACC)
    b.text(p, "a2/t", 548, 246, 300, 20, "tasks · seeds · ppo block", T_LABEL, 600, MUTED)
    b.arrow(p, "a3", 894, 232, 894, 288, ACC)
    b.text(p, "a3/t", 902, 246, 220, 20, "task ids · split", T_LABEL, 600, MUTED)
    b.arrow(p, "a4", 1266, 232, 1266, 288, ACC, dashed=True)
    b.text(p, "a4/t", 1274, 246, 200, 20, "checkpoint", T_LABEL, 600, MUTED)

    # loop → services: one band, because P2 is the order
    b.arrow(p, "band/l", 700, 424, 700, 452, MODEL, t=1.2)
    b.arrow(p, "band/r", 800, 424, 800, 452, MODEL, t=1.2)
    b.text(p, "band/t", 820, 420, 560, 20, "one turn calls these in order", T_LABEL, 600, MUTED)

    b.text(
        p,
        "r5",
        M,
        748,
        900,
        18,
        "TERMINAL REASON  ·  A CLOSED SET  ·  EXACTLY ONE PER EPISODE",
        T_LABEL,
        700,
        RISK,
        tracking=1.2,
    )
    reasons = [
        "SUCCESS",
        "ENV_DONE",
        "STEP_LIMIT",
        "CONTEXT_OVERFLOW",
        "BUDGET_VIOLATION",
        "FATAL_ERROR",
    ]
    for i, name in enumerate(reasons):
        x = 56 + i * 228
        hot = name == "CONTEXT_OVERFLOW"
        b.rect(
            p,
            f"tr/{i}",
            x,
            772,
            220,
            52,
            RISK_SOFT if hot else PANEL,
            radius=6,
            stroke=RISK if hot else LINE,
            width=1.2,
        )
        b.mono(p, f"tr/{i}/n", x + 12, 780, 196, 22, name, 10.2, INK)
        b.mono(
            p,
            f"tr/{i}/v",
            x + 12,
            802,
            196,
            20,
            '"' + name.lower() + '"',
            10.0,
            RISK if hot else FAINT,
        )

    b.footer(
        p,
        "Paths and signatures read from src/memory_rl at commit 50925e0. "
        "Qwen2.5-14B-Instruct-AWQ is the served model named in configs/ppo_alfworld.yaml.",
    )


# ============================================================ P2 · turn pipeline
def p2(b: B):
    p = "P2 · Turn pipeline"
    frame(b, p, COL[1], ROW[0], "#FFFFFF")
    b.head(
        p,
        "P2",
        "One turn, stage by stage, with the object each stage returns",
        "A turn is: edit memory, serialize once, call the model once, step the "
        "simulator once, score once. The right column is the exact payload, not a summary.",
    )

    steps = [
        (
            "01",
            "episode.begin()",
            "ControllerState",
            "turn · max_turns · instruction · prefix_tokens · context_limit\n"
            "items: ItemView[n] each with span_start, span_end, valid_actions\n"
            "prompt_tokens = tokens of the current prompt before this edit",
        ),
        (
            "02",
            "build_observation(state)",
            "Observation",
            "items float32[128, 12] · item_present bool[128]\n"
            "action_mask bool[128, 3] · global_features float32[11]\n"
            "item_ids: tuple[str] — slots only, never a model input",
        ),
        (
            "03",
            "policy.decide(state)",
            "Decision",
            "ControllerNet: gate logits[2] → NO_EDIT | EDIT\n"
            "item logits[128, 3] over (KEEP, COMPRESS, PRUNE), masked\n"
            "actions: dict[memory_id, OperationKind], missing ids default KEEP",
        ),
        (
            "04",
            "store.apply(op, id, compressor)",
            "OperationResult",
            "runs only for candidates, and only when gate = EDIT\n"
            "COMPRESS must be non-empty, changed, valid and shorter under the tokenizer\n"
            "PRUNE archives the original; a masked op raises, it is never repaired",
        ),
        (
            "05",
            "serializer.serialize(state)",
            "AgentPrompt",
            "messages: system + task + one message per active item\n"
            "token_ids · prefix_tokens · memory_tokens · total_prompt_tokens\n"
            "item_spans: memory_id -> [start, end) in token positions\n"
            "overflow is decided HERE: total > context_limit ends the episode, no call",
        ),
        (
            "06",
            "llm.generate(messages)",
            "LLMResponse",
            "served vLLM, Qwen2.5-14B-Instruct-AWQ, temperature 0\n"
            "text · latency_s · usage (provider counters, when returned)\n"
            "the response is appended as a MemoryItem of type ASSISTANT",
        ),
        (
            "07",
            "meter.call(token_ids, out)",
            "CallCost",
            "charged after the call, on the exact ids that were sent\n"
            "read = cached × 0.10 · write = new × 1.00 · output × 1.00\n"
            "cached_fraction · total_cost (illustrative normalized units)",
        ),
        (
            "08",
            "env.step(text)",
            "observation text",
            "ALFWorld text env returns (obs, reward, done, info)\n"
            "obs is appended as a MemoryItem of type TOOL_RESULT\n"
            "done sets exactly one terminal reason; overflow is recorded, not truncated",
        ),
    ]
    top = 146
    for i, (num, call, obj, detail) in enumerate(steps):
        y = top + i * 90
        if i % 2 == 0:
            b.rect(p, f"z{i}", 48, y - 6, CW + 16, 86, "#FAFCFD", radius=6)
        b.text(p, f"n{i}", 60, y + 18, 34, 22, num, T_LABEL + 1, 700, ACC)
        b.mono(p, f"c{i}", 100, y + 8, 272, 22, call, 10.6, INK)
        b.text(p, f"o{i}", 100, y + 32, 272, 18, obj, T_SUB, 600, MODEL)
        b.vrule(p, f"v{i}", 386, y + 2, 66, HAIR, 1)
        b.mono(p, f"d{i}", 404, y + 6, 1030, 68, detail, T_MONO, MUTED)

    b.arrow(p, "flow", 84, 196, 84, 828, ACC, t=1.2)
    b.footer(
        p,
        "Signatures from controller/env.py, envs/agent_loop.py, envs/agent_prompt.py, "
        "memory/store.py, cost/cache_sim.py. Only 05 (overflow) and 08 (env done) "
        "can end the episode.",
    )


# ======================================================== P3 · observation schema
def p3(b: B):
    p = "P3 · Observation schema"
    frame(b, p, COL[0], ROW[1], "#FFFFFF")
    b.head(
        p,
        "P3",
        "The observation the controller sees — 12 item features, 11 global",
        "SCHEMA_VERSION = memory-ctrl-v2-128. Every field is inference-available; the "
        "simulator's gold labels are not in this tensor and cannot be.",
    )

    item = [
        ("age", "(turn − item.turn_index) / max_turns"),
        ("position", "index / (n_items − 1)"),
        ("log_tokens", "log1p(tokens) / log1p(4096)"),
        ("is_assistant", "memory_type is ASSISTANT"),
        ("is_tool_result", "memory_type is TOOL_RESULT"),
        ("is_compressed", "compression_count > 0"),
        ("compression_gain", "tokens saved by COMPRESS / item tokens"),
        ("instruction_overlap", "Jaccard(item words, instruction words)"),
        ("suffix_share", "(prompt − span_start) / prompt tokens"),
        ("token_share", "item rendered tokens / prompt tokens"),
        ("can_compress", "COMPRESS is in valid_actions"),
        ("is_candidate", "valid_actions is non-empty"),
    ]
    b.text(
        p,
        "h1",
        M,
        140,
        700,
        18,
        "ITEM FEATURES  ·  float32[128, 12]",
        T_LABEL,
        700,
        ACC,
        tracking=1.1,
    )
    for i, (name, formula) in enumerate(item):
        y = 164 + i * 39
        if i % 2 == 0:
            b.rect(p, f"iz{i}", M - 6, y - 5, 664, 38, "#FAFCFD", radius=4)
        b.mono(p, f"if{i}", M, y + 3, 210, 20, name, 10.2, INK)
        b.mono(p, f"iv{i}", M + 218, y + 3, 440, 20, formula, 10.2, MUTED)

    b.text(
        p,
        "h2",
        760,
        140,
        600,
        18,
        "GLOBAL FEATURES  ·  float32[11]",
        T_LABEL,
        700,
        MODEL,
        tracking=1.1,
    )
    glob = [
        ("turn_progress", "turn / max_turns"),
        ("context_fill", "prompt tokens / context limit"),
        ("last_cached_fraction", "from the previous call's cost"),
        ("cache_read_multiplier", "pricing profile, e.g. 0.10"),
        ("cache_write_multiplier_half", "write multiplier × 0.5"),
        ("breakpoint_mode", "profile mode is breakpoint"),
        ("item_fill", "items / MAX_ITEMS (128)"),
        ("prefix_share", "prefix tokens / prompt tokens"),
        ("budget_norm", "0 when the budget is unconstrained"),
        ("budget_remaining", "normalised remaining budget"),
        ("cap_headroom", "per-call token cap headroom"),
    ]
    for i, (name, note) in enumerate(glob):
        y = 164 + i * 39
        if i % 2 == 0:
            b.rect(p, f"gz{i}", 754, y - 5, 702, 38, "#FAFCFD", radius=4)
        b.mono(p, f"gf{i}", 760, y + 3, 268, 20, name, 10.2, INK)
        b.mono(p, f"gn{i}", 1032, y + 3, 420, 20, note, 10.2, MUTED)

    b.rect(p, "note", 760, 608, 696, 96, PANEL, radius=8, stroke=LINE, width=1)
    b.text(
        p,
        "note/t",
        776,
        618,
        660,
        18,
        "WHY THE MASK IS PART OF THE OBSERVATION",
        T_LABEL,
        700,
        INK,
        tracking=1,
    )
    b.text(
        p,
        "note/b",
        776,
        640,
        664,
        58,
        "action_mask[slot, a] is False for an operation the memory store would refuse. "
        "The network masks those logits to −1e9, so an illegal edit has zero probability "
        "rather than being sampled and corrected afterwards.",
        10.2,
        500,
        MUTED,
        lh="150%",
    )

    b.rect(p, "shape", 760, 718, 268, 108, ACC_SOFT, radius=8, stroke=ACC, width=1)
    b.text(p, "shape/t", 774, 726, 240, 18, "TENSOR BATCH", T_LABEL, 700, ACC, tracking=1)
    b.rect(p, "forbid", 1044, 718, 412, 108, RISK_SOFT, radius=8, stroke=RISK, width=1)
    b.text(
        p, "forbid/t", 1058, 726, 380, 18, "NOT IN THE OBSERVATION", T_LABEL, 700, RISK, tracking=1
    )
    b.mono(
        p,
        "shape/b",
        774,
        748,
        240,
        70,
        "items   [B,128,12]\npresent [B,128]\nmask    [B,128,3]\nglobal  [B,11]",
        10.0,
        INK,
    )
    b.text(
        p,
        "forbid/b",
        1058,
        748,
        386,
        72,
        "is_critical · reference_answer · importance · expert plan · pre-termination "
        "success. SIMULATOR_ONLY_LABELS raises if one reaches MemoryItem.metadata.",
        10.0,
        500,
        "#5E3B33",
        lh="148%",
    )

    b.rect(p, "forbidden", M, 628, 664, 198, WHITE, radius=8, stroke=LINE, width=1)
    b.text(p, "forbidden/t", M + 14, 638, 620, 20, "THE THREE MASKS", T_LABEL, 700, INK, tracking=1)
    b.text(
        p,
        "forbidden/b",
        M + 14,
        662,
        636,
        156,
        "item_present   the slot holds an item\n"
        "action_mask    which of the 3 operations the store would accept\n"
        "gate mask      EDIT is masked when no item is a candidate\n\n"
        "A mask is computed by the store, never by the network, so the policy cannot "
        "invent an operation the store would refuse. All three are recomputed by "
        "build_observation() every turn — nothing is carried over from the previous "
        "turn, so a mask can only ever describe the state it was built from.",
        10.2,
        500,
        MUTED,
        lh="155%",
    )

    b.footer(
        p,
        "controller/features.py (SCHEMA_VERSION, ITEM_FEATURE_NAMES, GLOBAL_FEATURE_NAMES), "
        "memory/models.py (SIMULATOR_ONLY_LABELS), controller/policy.py (NEG_INF = −1e9).",
    )


# ========================================================= P4 · item lifecycle
def p4(b: B):
    p = "P4 · Memory item lifecycle"
    frame(b, p, COL[1], ROW[1], "#FFFFFF")
    b.head(
        p,
        "P4",
        "One memory item, from observation to archive",
        "Status is a function of the last successful operation. Original text is kept for "
        "diagnostics and is never serialised into a later prompt.",
    )

    b.box(
        p,
        "create",
        56,
        160,
        300,
        100,
        "MemoryItem.create()",
        "memory/models.py",
        "memory_id m001… · text · original_text\ntoken_count · turn_index · memory_type\n"
        "status = ACTIVE · compression_count = 0",
        fill=WHITE,
        accent=LINE,
    )
    b.box(
        p,
        "active",
        430,
        160,
        300,
        100,
        "ACTIVE",
        "contributes to the prompt",
        "rendered as one chat message\nassistant → role assistant\ntool result → role user",
        fill=ACC_SOFT,
        accent=ACC,
        title_color=ACC,
    )
    b.box(
        p,
        "cand",
        804,
        160,
        300,
        100,
        "candidate or not",
        "ItemView.valid_actions",
        "non-empty → the policy may pick it\nempty → mask is all False\n"
        "no candidate means NO_EDIT only",
        fill=MODEL_SOFT,
        accent=MODEL,
        title_color=MODEL,
    )

    b.arrow(p, "f1", 356, 210, 430, 210, ACC)
    b.arrow(p, "f2", 730, 210, 804, 210, MODEL)

    b.rect(p, "dec", 56, 286, 1388, 66, PANEL, radius=8, stroke=LINE, width=1)
    b.text(p, "dec/t", 72, 296, 110, 20, "Decision", 12, 700, INK)
    b.mono(
        p,
        "dec/b",
        190,
        298,
        1240,
        22,
        "gate = NO_EDIT or EDIT  ·  item_actions[slot] = KEEP | COMPRESS | PRUNE  ·  "
        "ignored for non-candidates and when gate = 0",
        10.2,
        MUTED,
    )
    b.mono(
        p,
        "dec/b2",
        190,
        322,
        1240,
        22,
        "a masked choice raises InvalidDecisionError  ·  the loop never repairs it to KEEP",
        10.2,
        MUTED,
    )
    b.arrow(p, "f3", 954, 260, 954, 286, MODEL)
    b.text(p, "f3/t", 966, 262, 240, 20, "this turn's decision", T_LABEL, 600, MUTED)

    ops = [
        ("KEEP", "no write; counter.keep += 1", ACC, ACC_SOFT, 56, 430),
        ("COMPRESS", "text replaced; compression_count += 1", MODEL, MODEL_SOFT, 500, 430),
        ("PRUNE", "status = PRUNED; text leaves the prompt", RISK, RISK_SOFT, 944, 500),
    ]
    for _i, (name, note, color, fill, x, w) in enumerate(ops):
        b.box(
            p,
            f"op/{name}",
            x,
            388,
            w,
            88,
            name,
            note,
            "",
            fill=fill,
            accent=color,
            title_color=color,
        )
    b.arrow(p, "o1", 271, 352, 271, 388, ACC)
    b.arrow(p, "o2", 715, 352, 715, 388, MODEL)
    b.arrow(p, "o3", 1194, 352, 1194, 388, RISK)

    b.box(
        p,
        "r/keep",
        56,
        504,
        430,
        84,
        "counter.keep += 1",
        "no store write",
        "the item is re-serialised unchanged",
        fill=WHITE,
        accent=ACC,
    )
    b.box(
        p,
        "r/compress",
        500,
        504,
        430,
        84,
        "Operations.compress_item",
        "guard",
        "reject if empty, unchanged, invalid,\nor not shorter under the tokenizer",
        fill=RISK_SOFT,
        accent=RISK,
        title_color=RISK,
    )
    b.box(
        p,
        "r/prune",
        944,
        504,
        500,
        84,
        "ARCHIVED · diagnostics only",
        "archived_items() · provenance()",
        "original_text kept; absent from every later answer prompt",
        fill=EVID_SOFT,
        accent=EVID,
        title_color=EVID,
    )
    b.arrow(p, "p1", 271, 476, 271, 504, ACC)
    b.arrow(p, "p2", 715, 476, 715, 504, MODEL)
    b.arrow(p, "p3", 1194, 476, 1194, 504, RISK)

    b.rect(p, "inv", 56, 612, 1388, 118, PANEL, radius=8, stroke=LINE, width=1)
    b.text(
        p,
        "inv/t",
        72,
        622,
        700,
        20,
        "INVARIANTS ENFORCED IN CODE, NOT IN A REVIEW",
        T_LABEL,
        700,
        INK,
        tracking=1,
    )
    b.text(
        p,
        "inv/b",
        72,
        646,
        1356,
        76,
        "①  an item with compression_count > 0 cannot still be ACTIVE "
        "(MemoryItem.__post_init__)\n"
        "②  metadata may not contain a simulator-only label "
        "(SIMULATOR_ONLY_LABELS intersection raises)\n"
        "③  a masked operation raises; the loop does not fall back to KEEP\n"
        "④  the pruned original stays readable for diagnostics but is never sent on",
        10.2,
        500,
        MUTED,
        lh="152%",
    )

    b.rect(p, "counts", 56, 744, 1388, 122, WHITE, radius=8, stroke=LINE, width=1)
    b.text(
        p,
        "counts/t",
        72,
        754,
        700,
        20,
        "COUNTERS CARRIED INTO EVERY RECORD",
        T_LABEL,
        700,
        EVID,
        tracking=1,
    )
    names = ["edits", "edit_turns", "keep", "compress", "prune", "tokens_removed", "forced_edits"]
    subs = [
        "turns with an edit",
        "which turns",
        "items kept",
        "items compressed",
        "items pruned",
        "active savings",
        "counterfactual rule",
    ]
    for i, (name, sub) in enumerate(zip(names, subs, strict=False)):
        x = 72 + i * 192
        b.mono(p, f"cnt/{i}", x, 782, 184, 22, name, 10.2, INK)
        b.text(p, f"cnt/{i}/s", x, 808, 184, 34, sub, 10.0, 500, FAINT, lh="130%")

    b.footer(
        p,
        "memory/models.py, memory/operations.py, memory/store.py, envs/agent_loop.py "
        "(_apply, counters).",
    )


# ========================================================== P5 · reward & PPO
def p5(b: B):
    p = "P5 · Reward and PPO loop"
    frame(b, p, COL[0], ROW[2], "#FFFFFF")
    b.head(
        p,
        "P5",
        "The reward is cost, plus task success at the terminal turn",
        "One MDP step is one agent turn: edit memory, one LLM call, one simulator step. "
        "Returns are summed (gamma = 1.0); the cost term is normalised by Z.",
    )

    b.rect(p, "formula", 56, 146, 700, 196, "#0F1A24", radius=10)
    b.text(
        p,
        "formula/t",
        76,
        158,
        500,
        18,
        "controller/reward.py · turn_reward",
        T_LABEL,
        700,
        "#8FB3AE",
        tracking=1,
    )
    b.mono(
        p,
        "formula/b",
        76,
        182,
        660,
        152,
        "cost  = −λ · step_cost(trace) / Z\n"
        "task  = +1.0  if terminal and success else 0\n"
        "over  = −overflow_penalty if context_overflow\n"
        "r_t   = cost + task + over\n\n"
        "step_cost = total_cost  (variant cache)\n"
        "          = token_cost  (variant token)",
        10.6,
        WHITE,
    )

    b.box(
        p,
        "z",
        780,
        146,
        664,
        92,
        "Z · calibration on TRAIN tasks only",
        "controller/reward.py · calibrate_z",
        "mean full-history episode cost on the first calibration_tasks = 16 TRAIN tasks "
        "(AlwaysKeepPolicy), so one reward unit is one average episode; the code default "
        "when no id list is given is CALIBRATION_TASKS = 32.",
        fill=PANEL,
        accent=LINE,
    )
    b.box(
        p,
        "cfg",
        780,
        250,
        664,
        92,
        "RewardConfig used in the sweep",
        "configs/ppo_alfworld.yaml",
        "variant = cache | token  ·  λ = 0.3 | 1 | 3  ·  z = measured  ·  "
        "task_reward = 1.0  ·  overflow_penalty = 0.0",
        fill=ACC_SOFT,
        accent=ACC,
        title_color=ACC,
    )

    b.text(
        p,
        "lh",
        M,
        362,
        700,
        18,
        "ROLLOUT AND UPDATE  ·  120 UPDATES, 24 EPISODES EACH",
        T_LABEL,
        700,
        MODEL,
        tracking=1.1,
    )
    nodes = [
        ("ControllerEnv.reset", "task, seed", 56, 300),
        ("policy.act", "seeded, masked", 380, 300),
        ("episode.advance", "one turn", 704, 300),
        ("GAE", "γ=1.0, λ=0.95", 1028, 220),
        ("PPO update", "clip 0.2, 4 epochs", 1272, 204),
    ]
    for title, sub, x, w in nodes:
        b.box(p, f"n/{title}", x, 386, w, 74, title, sub, "", fill=WHITE, accent=MODEL)
    b.arrow(p, "l1", 356, 423, 380, 423, MODEL)
    b.arrow(p, "l2", 680, 423, 704, 423, MODEL)
    b.arrow(p, "l3", 1004, 423, 1028, 423, MODEL)
    b.arrow(p, "l4", 1248, 423, 1272, 423, MODEL)
    b.arrow(p, "l5", 1374, 460, 1374, 528, MODEL)
    b.arrow(p, "l6", 1272, 528, 206, 528, MODEL)
    b.arrow(p, "l7", 206, 528, 206, 460, MODEL)
    b.text(p, "l6/t", 520, 536, 420, 18, "next batch of 24 episodes", T_LABEL, 600, MUTED)

    b.text(p, "cell", 56, 576, 300, 18, "MEMORY CELL", T_LABEL, 700, INK, tracking=1)
    b.rect(p, "cell/b", 56, 598, 400, 106, PANEL, radius=8, stroke=LINE, width=1)
    b.mono(
        p,
        "cell/m",
        70,
        606,
        372,
        92,
        "state  ControllerState\nobs    Observation\nact    (gate, actions)\n"
        "logp   gate + item log-probs\nvalue  V(ctx)\nrew    RewardTerms.total",
        10.0,
        INK,
    )

    b.text(p, "hp", 476, 576, 300, 18, "PPO BLOCK, AS CONFIGURED", T_LABEL, 700, INK, tracking=1)
    hp = [
        ("episodes_per_update", "24"),
        ("epochs", "4"),
        ("minibatch_size", "64"),
        ("clip", "0.2"),
        ("gamma", "1.0"),
        ("gae_lambda", "0.95"),
        ("entropy_coef", "0.01"),
        ("value_coef", "0.5"),
        ("lr", "3e-4"),
        ("max_grad_norm", "0.5"),
        ("hidden", "128"),
        ("keep_bias", "1.0"),
    ]
    for i, (k, v) in enumerate(hp):
        x = 476 + (i % 3) * 300
        y = 598 + (i // 3) * 34
        b.mono(p, f"hp/{i}/k", x, y, 200, 20, k, 10.0, MUTED)
        b.mono(p, f"hp/{i}/v", x + 204, y, 80, 20, v, 10.1, INK)

    b.rect(p, "bias", 56, 724, 1388, 104, MODEL_SOFT, radius=8, stroke=MODEL, width=1)
    b.text(
        p,
        "bias/t",
        72,
        734,
        1300,
        18,
        "WHY THE CHECKPOINTS BARELY EDIT — AN INITIALISATION CHOICE, NOT A BUG",
        T_LABEL,
        700,
        MODEL,
        tracking=1,
    )
    b.text(
        p,
        "bias/b",
        72,
        756,
        1356,
        66,
        "NetConfig defaults set keep_bias = 3.0 and no_edit_bias = 1.0, which is p(KEEP) ≈ 0.92 "
        "per item and p(EDIT) ≈ 0.27 at initialisation; configs/ppo_alfworld.yaml lowers "
        "keep_bias to 1.0. The measured 0-edit result is consistent with a policy that never "
        "left the KEEP basin. That is a hypothesis about this run, not a finding about the "
        "method, and the run that would distinguish them has not been done.",
        10.2,
        500,
        "#22375C",
        lh="152%",
    )

    b.footer(
        p,
        "controller/reward.py, controller/train.py, controller/policy.py (NetConfig), "
        "configs/ppo_alfworld.yaml.",
    )


# ====================================================== P6 · evaluation protocol
def p6(b: B):
    p = "P6 · Evaluation protocol"
    frame(b, p, COL[1], ROW[2], "#FFFFFF")
    b.head(
        p,
        "P6",
        "Three arms, one frozen plan, one record per episode",
        "The plan is materialised before any episode runs, so records are identical in "
        "order and content to a sequential run.",
    )

    b.text(p, "armh", M, 138, 400, 18, "ARMS", T_LABEL, 700, ACC, tracking=1.1)
    arms = [
        ("full_history", "AlwaysKeepPolicy", "no controller", "45 episodes"),
        ("ppo_cache", "PPOMemoryPolicy", "variant = cache", "45 episodes"),
        ("ppo_token", "PPOMemoryPolicy", "variant = token", "45 episodes"),
    ]
    for i, (name, cls, note, n) in enumerate(arms):
        y = 162 + i * 80
        color = ACC if i == 0 else MODEL
        b.rect(
            p,
            f"arm/{name}",
            56,
            y,
            420,
            68,
            ACC_SOFT if i == 0 else MODEL_SOFT,
            radius=8,
            stroke=color,
            width=1.2,
        )
        b.rect(p, f"arm/{name}/bar", 56, y, 3, 68, color, radius=1.5)
        b.text(p, f"arm/{name}/t", 70, y + 8, 170, 24, name, 12, 700, color)
        b.mono(p, f"arm/{name}/n", 70, y + 34, 222, 22, cls, 10.0, MUTED)
        b.mono(p, f"arm/{name}/c", 300, y + 8, 150, 22, note, 10.0, INK)
        b.mono(p, f"arm/{name}/d", 300, y + 34, 150, 22, n, 10.0, MUTED)

    b.text(
        p,
        "pln",
        520,
        138,
        440,
        18,
        "PLAN  ·  run_policy_on_tasks",
        T_LABEL,
        700,
        MODEL,
        tracking=1.1,
    )
    b.mono(
        p,
        "pln/b",
        520,
        164,
        440,
        96,
        "plan = [(seed, task_id) for seed in seeds for task_id in task_ids]\n"
        "for each arm: 15 valid_seen tasks × seeds 0,1,2 = 45 episodes\n"
        "workers share one vLLM server; results are re-sorted by plan index\n"
        "one AgentEpisode per pair, one CacheAwareCostMeter per pair",
        10.2,
        MUTED,
    )

    cells = [("45", "pairs per arm"), ("135", "episodes in the plan"), ("15", "distinct tasks")]
    for i, (num, label) in enumerate(cells):
        x = 520 + i * 148
        b.text(p, f"sz/{i}/n", x, 272, 140, 44, num, 26, 700, INK, tracking=-0.8)
        b.text(p, f"sz/{i}/l", x, 314, 140, 40, label, 10.0, 500, MUTED, lh="135%")
    b.text(
        p,
        "rec",
        M,
        404,
        600,
        18,
        "RECORD  ·  one JSON object per episode",
        T_LABEL,
        700,
        EVID,
        tracking=1.1,
    )
    fields = [
        ("identity", "method · variant · knob · seed · task_id · split"),
        ("outcome", "success · terminal_reason · score · turns"),
        ("tokens", "prompt_tokens_total · cached_tokens_total · written_tokens_total"),
        ("cost", "cache_read/write · output · total · pricing_profile · cost_is_illustrative"),
        ("edits", "edits · edit_turns · actions_keep/compress/prune · tokens_removed"),
        ("quality", "unparseable_actions · nothing_happens_turns · budget_compliant"),
        ("provenance", "git_commit · config_hash · tokenizer · llm · provider_usage_available"),
    ]
    for i, (k, v) in enumerate(fields):
        y = 430 + i * 38
        if i % 2 == 0:
            b.rect(p, f"rz{i}", M - 6, y - 5, 900, 36, "#FAFCFD", radius=4)
        b.mono(p, f"rf{i}", M, y + 3, 130, 20, k, 10.1, EVID)
        b.mono(p, f"rv{i}", M + 136, y + 3, 760, 20, v, 10.0, MUTED)

    b.rect(p, "guar", 984, 138, 460, 152, WHITE, radius=8, stroke=LINE, width=1)
    b.text(
        p, "guar/t", 1000, 148, 420, 20, "WHAT THE PLAN GUARANTEES", T_LABEL, 700, INK, tracking=1
    )
    b.text(
        p,
        "guar/b",
        1000,
        174,
        428,
        108,
        "· same (seed, task) pairs, in the same order\n"
        "· results re-sorted by plan index, not finish\n"
        "· one AgentEpisode and one meter per pair\n"
        "· no arm sees another arm's records\n"
        "· workers differ only in which task they hold",
        10.2,
        500,
        MUTED,
        lh="150%",
    )

    b.rect(p, "agg", 984, 396, 460, 190, PANEL, radius=8, stroke=LINE, width=1)
    b.text(p, "agg/t", 1000, 406, 420, 18, "AGGREGATION", T_LABEL, 700, INK, tracking=1)
    b.text(
        p,
        "agg/b",
        1000,
        430,
        428,
        146,
        "mean success and mean cost per arm\npaired contrast on (task_id, seed)\n"
        "cluster bootstrap over 15 tasks, seeds\nkept inside a task\n\n"
        "At temperature 0 the three seeds are exact\nreplicates, so the effective sample is "
        "15 tasks.\nReport that, not an n of 45.",
        10.2,
        500,
        MUTED,
        lh="152%",
    )

    b.rect(p, "res", M, 704, 1388, 154, ACC_SOFT, radius=8, stroke=ACC, width=1)
    b.text(
        p,
        "res/t",
        72,
        714,
        800,
        18,
        "MEASURED RESULT, PRELIMINARY_*_VALID15",
        T_LABEL,
        700,
        ACC,
        tracking=1,
    )
    stats = [
        ("73.3%", "success, all three arms"),
        ("33 / 45", "solved per arm"),
        ("12 / 45", "context overflow"),
        ("0", "memory edits"),
        ("0.000", "paired Δ on all 45 pairs"),
    ]
    for i, (v, label) in enumerate(stats):
        x = 72 + i * 272
        b.text(p, f"rs/{i}/v", x, 738, 250, 44, v, 26, 700, INK, tracking=-0.8)
        b.text(p, f"rs/{i}/l", x, 788, 250, 40, label, 10.0, 500, MUTED, lh="140%")

    b.footer(
        p,
        "evaluation/run_eval.py, envs/agent_loop.py (record), "
        "results_from_vm/preliminary_*_valid15/records.jsonl.",
    )


# ============================================================== P7 · cost model
def p7(b: B):
    p = "P7 · Cost model"
    frame(b, p, COL[0], ROW[3], "#FFFFFF")
    b.head(
        p,
        "P7",
        "Cost is charged on the serialized token sequence, per call",
        "local-vllm-illustrative is a normalized cache-weighted unit, not a bill. The two "
        "controllers differ only in which of these terms enters the reward.",
    )

    b.rect(p, "rates", 56, 144, 660, 210, WHITE, radius=8, stroke=LINE, width=1)
    b.text(
        p,
        "rates/t",
        72,
        154,
        620,
        18,
        "PRICING PROFILE  ·  local-vllm-illustrative",
        T_LABEL,
        700,
        INK,
        tracking=0.8,
    )
    rows = [
        ("input_per_mtok", "1.0", "normalised"),
        ("cache_read_multiplier", "0.1", "a cached token costs 10%"),
        ("cache_write_multiplier", "1.0", "a new token costs 100%"),
        ("output_per_mtok", "1.0", "completion tokens"),
        ("block_size", "16", "cache block granularity"),
        ("mode", "automatic", "not breakpoint"),
    ]
    for i, (k, v, note) in enumerate(rows):
        y = 180 + i * 28
        b.mono(p, f"r/{i}/k", 72, y, 258, 20, k, 10.0, MUTED)
        b.mono(p, f"r/{i}/v", 336, y, 76, 20, v, 10.0, INK)
        b.mono(p, f"r/{i}/n", 426, y, 274, 20, note, 10.0, FAINT)

    b.rect(p, "warn", 56, 366, 660, 100, RISK_SOFT, radius=8, stroke=RISK, width=1)
    b.text(p, "warn/t", 72, 376, 620, 18, "illustrative: true", T_LABEL, 700, RISK, tracking=1)
    b.text(
        p,
        "warn/b",
        72,
        398,
        628,
        62,
        "Does not measure vLLM cache hits, GPU time, electricity or money. Any external "
        "comparison needs a versioned profile with a source and a date, recomputed from the "
        "same serialized sequences.",
        10.2,
        500,
        "#5E3B33",
        lh="150%",
    )

    b.rect(p, "why", 56, 480, 660, 132, PANEL, radius=8, stroke=LINE, width=1)
    b.text(
        p,
        "why/t",
        72,
        490,
        620,
        18,
        "WHY THE READ : WRITE RATIO IS THE DESIGN LEVER",
        T_LABEL,
        700,
        INK,
        tracking=1,
    )
    b.text(
        p,
        "why/b",
        72,
        514,
        628,
        90,
        "Editing below the cached prefix is almost free; rewriting the prefix invalidates "
        "it and re-bills every later turn at the write rate. A policy trained only on task "
        "success can win the benchmark and lose here.",
        10.2,
        500,
        MUTED,
        lh="152%",
    )

    b.text(
        p,
        "anat",
        756,
        138,
        600,
        18,
        "PROMPT ANATOMY  ·  AgentPrompt",
        T_LABEL,
        700,
        MODEL,
        tracking=1.1,
    )
    segs = [
        ("system", 0, 150, MODEL_SOFT, MODEL, "protected"),
        ("task", 156, 105, ACC_SOFT, ACC, "protected"),
        ("active memory", 267, 290, "#F1E7F5", "#5E356C", "mutating"),
        ("observation", 563, 107, EVID_SOFT, EVID, "this turn"),
    ]
    for label, dx, w, fill, color, tag in segs:
        x = 756 + dx
        b.rect(p, f"seg/{tag}", x, 164, w, 74, fill, radius=6, stroke=color, width=1)
        b.text(p, f"seg/{tag}/l", x + 3, 176, w - 6, 20, label, 10.0, 700, color, align="center")
        b.text(
            p,
            f"seg/{tag}/g",
            x + 3,
            200,
            w - 6,
            20,
            tag.upper(),
            10.0,
            700,
            FAINT,
            align="center",
            tracking=0.8,
        )

    b.mono(
        p,
        "anat/n",
        756,
        250,
        700,
        60,
        "prefix_tokens  = protected messages\nmemory_tokens  = active items\n"
        "total_prompt_tokens = prefix + memory + this turn's observation",
        10.0,
        MUTED,
    )

    b.text(p, "meas", 756, 320, 500, 18, "MEASURED, 135 EPISODES", T_LABEL, 700, ACC, tracking=1.1)
    mrows = [
        ("mean prompt tokens / episode", "47,772"),
        ("median · p90 · max", "41k · 96k · 124k"),
        ("cached share of prompt tokens", "88.1%"),
        ("cache-read share of cost", "48.0%"),
        ("cache-write share of cost", "47.0%"),
        ("mean episode cost", "0.00906 units"),
        ("overflow episodes per arm", "12  (mean 89k tokens)"),
    ]
    for i, (k, v) in enumerate(mrows):
        y = 344 + i * 32
        b.mono(p, f"m/{i}/k", 756, y, 380, 20, k, 10.0, MUTED)
        b.mono(p, f"m/{i}/v", 1150, y, 300, 20, v, 10.1, INK)

    b.rect(p, "sep", 740, 596, 704, 96, WHITE, radius=8, stroke=LINE, width=1)
    b.text(p, "sep/t", 756, 606, 660, 18, "TWO METERS, TWO MEANINGS", T_LABEL, 700, INK, tracking=1)
    b.mono(
        p,
        "sep/b",
        756,
        626,
        672,
        60,
        "CacheAwareCostMeter  →  total_cost   (variant = cache)\n"
        "   rewards prefix stability, the deployment metric\n"
        "TokenCostMeter       →  token_cost   (variant = token)\n"
        "   rewards raw length, the counterfactual control",
        10.0,
        MUTED,
    )

    b.text(
        p,
        "anatc",
        M,
        700,
        1200,
        18,
        "COST ANATOMY OF THE MEAN MEASURED EPISODE  ·  0.009061 NORMALIZED UNITS",
        T_LABEL,
        700,
        INK,
        tracking=1.1,
    )
    bar = [
        ("cache read", 0.4802, ACC, WHITE),
        ("cache write", 0.4703, MODEL, WHITE),
        ("output", 0.0494, EVID, WHITE),
    ]
    x = 56
    for i, (label, share, color, ink) in enumerate(bar):
        w = int(round(1388 * share))
        b.rect(p, f"cb/{i}", x, 726, w, 46, color, radius=0)
        if w > 120:
            b.text(p, f"cb/{i}/p", x + 12, 738, w - 24, 22, f"{share * 100:.1f}%", 12, 700, ink)
            b.text(p, f"cb/{i}/l", x + 12, 756, w - 24, 16, label, 10.0, 500, ink)
        x += w
    legend = [
        ("cache read", "0.004351", ACC),
        ("cache write", "0.004262", MODEL),
        ("output", "0.000448", EVID),
    ]
    for i, (label, value, color) in enumerate(legend):
        lx = 56 + i * 462
        b.rect(p, f"cl/{i}/s", lx, 790, 12, 12, color, radius=2)
        b.text(
            p, f"cl/{i}/t", lx + 20, 786, 420, 22, f"{label}  ·  {value} units", 10.2, 500, MUTED
        )
    b.text(
        p,
        "cnote",
        56,
        818,
        1388,
        40,
        "Shares are of total_cost in the mean measured episode. The profile is "
        "illustrative: these are normalized cache weights, not a provider bill, so the "
        "split says where the reward pressure sits — not what was spent.",
        10.2,
        500,
        FAINT,
        lh="150%",
    )

    b.footer(
        p,
        "cost/cache_sim.py, cost/pricing.py, envs/agent_prompt.py, "
        "comparison_artifacts/detailed15/detailed_stats.json.",
    )


# ========================================================== P8 · evidence boundary
def p8(b: B):
    p = "P8 · What the evidence supports"
    frame(b, p, COL[1], ROW[3], "#FFFFFF")
    b.head(
        p,
        "P8",
        "What this figure set supports, and what it refuses to",
        "Stated once, so no downstream slide can upgrade a schematic into a measurement.",
    )

    widths = [250, 130, 490, 500]
    heads = ["CLAIM", "STATUS", "SUPPORTED BY", "WOULD BE WRONG BECAUSE"]
    x = M
    for w, h in zip(widths, heads, strict=False):
        b.text(p, f"h/{h}", x, 140, w - 14, 18, h, 10.0, 700, FAINT, tracking=1)
        x += w
    b.rule(p, "hrule", M, 160, CW, LINE, 1.2)

    entries = [
        (
            "Controller is wired end to end",
            "measured",
            "P1–P4: real classes, real call sites",
            "It is not exercised on these tasks — 0 edits",
        ),
        (
            "Three arms are identical here",
            "measured",
            "45/45 paired ties in P6",
            "That the controller is useless in general",
        ),
        (
            "Cost grows with turns",
            "measured",
            "4.1k tokens/turn, R² 0.970 on 135 episodes",
            "That compression is possible without loss",
        ),
        (
            "Overflow sets the ceiling",
            "measured",
            "12/45 overflow per arm, P6",
            "That a turn cap would rescue those tasks",
        ),
        (
            "Seeds add evidence",
            "refuted",
            "P6: seeds 0,1,2 are exact replicates",
            "An effective sample of 45 runs",
        ),
        (
            "PPO + active edits would win",
            "hypothesis",
            "P5 reward design, not a run",
            "Any number; nothing measured in that regime",
        ),
        (
            "Baselines would lose",
            "unmeasured",
            "No sliding window / masking run exists",
            "Any ranking of techniques",
        ),
    ]
    y = 176
    for i, (claim, status, support, wrong) in enumerate(entries):
        h = 70
        if i % 2 == 0:
            b.rect(p, f"z{i}", M - 6, y - 6, CW + 12, h + 4, "#FAFCFD", radius=4)
        color = {"measured": ACC, "refuted": RISK, "hypothesis": MODEL, "unmeasured": FAINT}[status]
        b.text(p, f"c{i}", M, y, 244, 46, claim, 10.2, 600, INK, lh="140%")
        b.text(p, f"s{i}", M + 250, y + 2, 120, 20, status.upper(), 10.0, 700, color, tracking=0.8)
        b.text(p, f"p{i}", M + 380, y, 480, 62, support, 10.2, 500, MUTED, lh="145%")
        b.text(p, f"w{i}", M + 870, y, 500, 62, wrong, 10.2, 500, "#6E4436", lh="145%")
        b.rule(p, f"r{i}", M, y + h, CW, HAIR, 1)
        y += h + 8

    b.rect(p, "rule", M, 786, CW, 68, PANEL, radius=8, stroke=LINE, width=1)
    b.text(
        p,
        "rule/b",
        M + 16,
        796,
        CW - 32,
        48,
        "Measured = read from the 135 records. Refuted = a stated assumption the records "
        "contradict. Hypothesis = a designed mechanism with no run. Unmeasured = a baseline "
        "that does not exist yet.",
        10.2,
        500,
        MUTED,
        lh="150%",
    )

    b.footer(
        p,
        "Self-audit of this figure set against results_from_vm/preliminary_*_valid15 and "
        "comparison_artifacts/detailed15/detailed_stats.json.",
    )


def main() -> None:
    b = B()
    b.add("canvas.delete", ids=sys.argv[1:])
    p1(b)
    p2(b)
    p3(b)
    p4(b)
    p5(b)
    p6(b)
    p7(b)
    p8(b)
    names = [
        "P1 · System map",
        "P2 · Turn pipeline",
        "P3 · Observation schema",
        "P4 · Memory item lifecycle",
        "P5 · Reward and PPO loop",
        "P6 · Evaluation protocol",
        "P7 · Cost model",
        "P8 · What the evidence supports",
    ]
    b.add("canvas.review-many", ids=names, preview="files")
    problems = audit(b.steps)
    for line in problems:
        print(line, file=sys.stderr)
    print(f"[audit] {len(problems)} problems", file=sys.stderr)
    print(json.dumps({"batch": b.steps, "stopOnError": True}, separators=(",", ":")))


if __name__ == "__main__":
    main()
