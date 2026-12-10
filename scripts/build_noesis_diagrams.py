#!/usr/bin/env python3
"""Emit a Clearly canvas-act payload for the detailed Noesis diagram set.

Usage: python scripts/build_noesis_diagrams.py > /tmp/noesis-diagrams.json
"""
from __future__ import annotations

import json

# ---------------------------------------------------------------- design tokens
INK = "#0F1A24"
MUTED = "#4E5C6A"        # >= 4.5:1 on all light grounds used here
FAINT = "#51606C"        # captions; still >= 4.5:1 on white and panel
LINE = "#D3DCE4"
PANEL = "#F7F9FB"
WHITE = "#FFFFFF"
ACCENT = "#0E6B5E"       # darkened so it passes on ACCENT_SOFT
ACCENT_SOFT = "#E4F1EC"
MODEL = "#E7EDF7"
MODEL_INK = "#24406B"
CTRL = "#F3E9F6"
CTRL_INK = "#5E356C"
RISK = "#FBE7E4"
RISK_INK = "#7E3226"
EVID = "#FFF3D6"
EVID_INK = "#7A5D12"
NEUTRAL = "#EDF2F6"

W, H = 1500, 940
COL_X = [0, 1600]
ROW_Y = [0, 1040, 2080, 3120]


class Builder:
    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, action: str, **args) -> None:
        self.steps.append({"action": action, "args": args})

    def text(self, parent, name, x, y, w, h, body, size=16, weight=500,
             color=INK, align="left", lh="140%", tracking=0, v_align="top"):
        self.add("canvas.create-node", type="text", name=f"{parent}/{name}",
                 parentId=parent, x=x, y=y, w=w, h=h, text=body,
                 fontSize=size, fontWeight=weight, fill=color, align=align,
                 lineHeight=lh, letterSpacing=tracking, vAlign=v_align)

    def block(self, parent, name, x, y, w, h, fill=WHITE, stroke=LINE,
              radius=12, width=1.5):
        # Rectangles, not frames: caption-ownership only applies to frames, and these
        # are visual panels whose labels are intentionally siblings.
        self.add("canvas.create-node", type="rect", name=f"{parent}/{name}",
                 parentId=parent, x=x, y=y, w=w, h=h, fill=fill,
                 stroke=stroke, strokeWidth=width, radius=radius)

    def rect(self, parent, name, x, y, w, h, fill, radius=8, stroke=None,
             width=0):
        self.add("canvas.create-node", type="rect", name=f"{parent}/{name}",
                 parentId=parent, x=x, y=y, w=w, h=h, fill=fill,
                 stroke=stroke or fill, strokeWidth=width, radius=radius)

    def rule(self, parent, name, x, y, w, color=LINE, thickness=1):
        self.rect(parent, name, x, y, w, thickness, color, radius=0)

    def pill(self, parent, name, x, y, w, h, label, fill, color, size=11):
        self.rect(parent, name, x, y, w, h, fill, radius=h / 2)
        self.text(parent, f"{name}/t", x + 4, y + 5, w - 8, h - 8, label, size,
                  weight=700, color=color, align="center", tracking=0.9)

    def arrow(self, parent, name, x1, y1, x2, y2, color=MUTED, dashed=False,
              thickness=2):
        dash = [7, 6] if dashed else None
        self.add("vector.create", name=f"{parent}/{name}/line", parentId=parent,
                 d=f"M {x1} {y1} L {x2} {y2}", stroke=color,
                 strokeWidth=thickness, strokeCap="round", strokeDash=dash)
        horizontal = abs(y2 - y1) < 1
        vertical = abs(x2 - x1) < 1
        s = 9
        if horizontal:
            d = 1 if x2 > x1 else -1
            head = f"M {x2} {y2} L {x2 - s * d} {y2 - 5} L {x2 - s * d} {y2 + 5} Z"
        elif vertical:
            d = 1 if y2 > y1 else -1
            head = f"M {x2} {y2} L {x2 - 5} {y2 - s * d} L {x2 + 5} {y2 - s * d} Z"
        else:
            head = f"M {x2} {y2} L {x2 - 8} {y2 - 4} L {x2 - 8} {y2 + 4} Z"
        self.add("vector.create", name=f"{parent}/{name}/head", parentId=parent,
                 d=head, fill=color, stroke=color, strokeWidth=1)

    def card(self, parent, name, x, y, w, h, title, body, fill=WHITE,
             title_color=INK, body_color=MUTED, accent=LINE, size=15,
             title_size=17, pad=18):
        self.block(parent, name, x, y, w, h, fill=fill)
        self.rect(parent, f"{name}/accent", x, y, 4, h, accent, radius=2)
        self.text(parent, f"{name}/title", x + pad, y + pad - 2, w - 2 * pad, 24,
                  title, size=title_size, weight=700, color=title_color)
        self.text(parent, f"{name}/body", x + pad, y + pad + 26, w - 2 * pad,
                  h - pad - 32, body, size=size, weight=500, color=body_color,
                  lh="150%")

    def header(self, parent, number, title, subtitle, tag=None):
        self.rect(parent, "number", 56, 48, 64, 64, INK, radius=16)
        self.text(parent, "number/t", 56, 64, 64, 34, number, 22, weight=700,
                  color=WHITE, align="center")
        self.text(parent, "title", 140, 44, 980, 52, title, 38, weight=700,
                  color=INK, lh="110%", tracking=-1.2)
        self.text(parent, "subtitle", 140, 96, 1040, 30, subtitle, 16,
                  weight=500, color=MUTED)
        if tag:
            fill, color, label = tag
            self.pill(parent, "tag", 1252, 46, 192, 34, label, fill, color)

    def legend(self, parent, x, y, items):
        for index, (label, fill, color) in enumerate(items):
            dx = x + index * 215
            self.rect(parent, f"legend/{index}", dx, y, 14, 14, fill, radius=4)
            self.text(parent, f"legend/{index}/t", dx + 22, y - 5, 180, 24,
                      label.upper(), 10, weight=700, color=color, tracking=1.1)


def frame(b: Builder, name, x, y, fill=WHITE):
    b.add("frame.create", name=name, x=x, y=y, w=W, h=H, fill=fill,
          stroke="#E2E8EE", strokeWidth=1, radius=0)


# ============================================================== frame 1: layered
def frame_architecture(b: Builder):
    p = "01 · Layered architecture"
    frame(b, p, COL_X[0], ROW_Y[0], "#FCFDFE")
    b.header(p, "01", "Layered architecture",
             "Browser → transport → application → intelligence → environment, with every "
             "state boundary named.")
    bands = [
        ("CLIENT", NEUTRAL, INK,
         "Laptop browser  ·  task picker  ·  live transcript  ·  cancel"),
        ("TRANSPORT", NEUTRAL, INK,
         "SSH tunnel 127.0.0.1:18080  →  VM loopback only, never a public port"),
        ("APPLICATION", WHITE, INK,
         "FastAPI  ·  Uvicorn  ·  job manager  ·  SSE stream  ·  health endpoint"),
        ("INTELLIGENCE", CTRL, CTRL_INK,
         "PPO controller  ·  memory engine  ·  prompt serializer  ·  tokenizer  ·  valid-action masks  ·  archive"),
        ("ENVIRONMENT", ACCENT_SOFT, ACCENT,
         "ALFWorld text environment  ·  immutable simulator state  ·  terminal reasons"),
        ("MODEL", MODEL, MODEL_INK,
         "vLLM  ·  Qwen2.5-14B-Instruct-AWQ  ·  prefix caching  ·  temperature 0"),
        ("EVIDENCE", EVID, EVID_INK,
         "records.jsonl  ·  summary.json  ·  metrics.csv  ·  manifests  ·  checksums"),
    ]
    top = 150
    for index, (name, fill, color, body) in enumerate(bands):
        y = top + index * 92
        b.block(p, name, 56, y, 1388, 84, fill)
        b.text(p, f"{name}/label", 78, y + 13, 200, 22, name, 10, weight=700,
               color=color, tracking=1.6)
        b.text(p, f"{name}/body", 78, y + 38, 1330, 38, body, 14, weight=600,
               color=INK)
    b.arrow(p, "flow", 1436, 168, 1436, 786, ACCENT, thickness=2)

    facts = [
        ("Frozen LLM", "no gradient reaches Qwen"),
        ("Frozen policy", "checkpoint loaded read-only"),
        ("Loopback only", "no paid endpoint contacted"),
        ("Per episode", "one record, one terminal reason"),
    ]
    for index, (label, body) in enumerate(facts):
        x = 56 + index * 350
        b.text(p, f"fact/{index}", x, 812, 320, 24, label.upper(), 10, weight=700,
               color=FAINT, tracking=1.4)
        b.text(p, f"fact/{index}/b", x, 834, 320, 24, body, 13, weight=500,
               color=MUTED)
    b.legend(p, 56, 890, [("client", NEUTRAL, INK), ("controller", CTRL, CTRL_INK),
                          ("model", MODEL, MODEL_INK), ("evidence", EVID, EVID_INK)])


# =========================================================== frame 2: sequence
def frame_sequence(b: Builder):
    p = "02 · Turn-level sequence"
    frame(b, p, COL_X[1], ROW_Y[0], "#FCFDFE")
    b.header(p, "02", "One turn, in detail",
             "Every numbered step is an observable boundary; nothing crosses from the "
             "simulator into the prompt.")
    actors = [
        ("Browser", 96, 220, NEUTRAL, INK),
        ("FastAPI", 300, 200, WHITE, INK),
        ("Runner", 500, 200, WHITE, INK),
        ("Controller", 700, 200, CTRL, CTRL_INK),
        ("Memory", 900, 200, CTRL, CTRL_INK),
        ("vLLM", 1100, 200, MODEL, MODEL_INK),
        ("ALFWorld", 1300, 170, ACCENT_SOFT, ACCENT),
    ]
    for name, x, w, fill, color in actors:
        b.rect(p, f"actor/{name}", x, 150, w, 50, fill, radius=8, stroke=LINE,
               width=1.5)
        b.text(p, f"actor/{name}/t", x + 4, 163, w - 8, 26, name, 14, weight=700,
               color=color, align="center")
        b.rect(p, f"life/{name}", x + w / 2 - 1, 200, 2, 480, "#DCE4EB", radius=0)

    xs = {i: x + w / 2 for i, (_, x, w, _, _) in enumerate(actors)}
    messages = [
        (0, 1, "1  POST /api/episode", 232, None),
        (1, 2, "2  create job + seed", 270, None),
        (2, 2, "3  validate tokenizer + checkpoint", 308, "self"),
        (2, 6, "4  env.reset(task)", 346, None),
        (6, 2, "5  protected prefix", 384, "dashed"),
        (2, 3, "6  ControllerState", 422, None),
        (3, 4, "7  gate + item actions", 460, None),
        (4, 4, "8  apply · archive · COMPRESS guard", 498, "self"),
        (4, 5, "9  serialized prompt", 536, None),
        (5, 5, "10  decode, temperature 0", 574, "self"),
        (5, 2, "11  thought + action", 612, "dashed"),
        (2, 6, "12  env.step(action)", 650, None),
        (6, 2, "13  observation item", 688, "dashed"),
    ]
    for src, dst, label, y, style in messages:
        x1, x2 = xs[src], xs[dst]
        if style == "self":
            b.add("vector.create", name=f"{p}/msg/{label}/loop", parentId=p,
                  d=f"M {x1} {y} L {x1 + 40} {y} L {x1 + 40} {y + 16} L {x1} {y + 16}",
                  stroke=MUTED, strokeWidth=1.5, strokeJoin="round")
            b.arrow(p, f"msg/{label}/h", x1 + 40, y + 16, x1 + 5, y + 16,
                    thickness=1.5)
            # Self-loop labels sit to the right of the loop; clamp the box so a loop
            # on the right-most lifeline cannot spill outside the frame.
            lx = x1 + 52
            lw = min(260, W - 56 - lx)
            b.text(p, f"msg/{label}/t", lx, y - 1, lw, 20, label, 10.5,
                   weight=600, color=MUTED)
            continue
        dashed = style == "dashed"
        b.arrow(p, f"msg/{label}", x1, y, x2, y,
                color=ACCENT if not dashed else MUTED, dashed=dashed, thickness=1.5)
        mid = (x1 + x2) / 2
        b.text(p, f"msg/{label}/t", mid - 160, y - 21, 320, 18, label, 10.5,
               weight=600, color=MUTED, align="center")

    b.text(p, "legend/t", 56, 800, 1388, 56,
           "SOLID = request    DASHED = returned data    LOOP = internal validation or "
           "guarded mutation.\nSteps 3 and 8 are the only places a run can abort before "
           "an LLM call.", 13, weight=500, color=MUTED, lh="160%")


# ======================================================= frame 3: state machine
def frame_state(b: Builder):
    p = "03 · Controller state machine"
    frame(b, p, COL_X[0], ROW_Y[1], "#FCFDFE")
    b.header(p, "03", "Controller state machine",
             "A deterministic shell around a stochastic policy: masks remove illegal "
             "actions before sampling.")
    nodes = [
        ("OBSERVE", 90, 190, 170, 78, WHITE, INK, "items, sizes, fill"),
        ("FEATURIZE", 330, 190, 180, 78, WHITE, INK, "no labels, no gold"),
        ("GATE", 580, 190, 150, 78, CTRL, CTRL_INK, "NO_EDIT | EDIT"),
        ("SCORE", 800, 190, 170, 78, CTRL, CTRL_INK, "per-item logits"),
        ("MASK", 1040, 190, 160, 78, CTRL, CTRL_INK, "valid actions"),
        ("SAMPLE", 1250, 190, 150, 78, CTRL, CTRL_INK, "seeded draw"),
        ("APPLY", 1230, 320, 170, 78, WHITE, INK, "KEEP | COMPRESS | PRUNE"),
        ("ARCHIVE", 1040, 320, 160, 78, EVID, EVID_INK, "pruned originals"),
        ("SERIALIZE", 800, 320, 170, 78, WHITE, INK, "protected + active"),
        ("TOOL RESULT", 580, 320, 150, 78, ACCENT_SOFT, ACCENT, "new observation"),
        ("NO-OP", 330, 320, 180, 78, NEUTRAL, INK, "prompt unchanged"),
        ("BALANCED RULE", 820, 468, 220, 74, RISK, RISK_INK, "≥ 80% fill only"),
        ("COPY REFUSED", 1060, 468, 220, 74, RISK, RISK_INK, "COMPRESS not shorter"),
    ]
    for name, x, y, w, h, fill, color, body in nodes:
        b.rect(p, name, x, y, w, h, fill, radius=12, stroke=LINE, width=1.5)
        b.text(p, f"{name}/t", x + 8, y + 13, w - 16, 24, name, 13, weight=700,
               color=color, align="center")
        b.text(p, f"{name}/b", x + 8, y + 42, w - 16, 24, body, 10.5, weight=600,
               color=MUTED, align="center")

    edges = [
        (260, 229, 330, 229), (510, 229, 580, 229), (730, 229, 800, 229),
        (970, 229, 1040, 229), (1200, 229, 1250, 229),
        (1325, 268, 1325, 320), (1230, 359, 1200, 359), (1040, 359, 970, 359),
        (800, 359, 730, 359), (510, 359, 330, 359),
        (580, 268, 580, 320),
        (690, 359, 820, 468),
        (1060, 505, 1040, 505),
    ]
    for index, (x1, y1, x2, y2) in enumerate(edges):
        b.arrow(p, f"edge/{index}", x1, y1, x2, y2, color="#6F7E8C", thickness=1.6)
    b.text(p, "edge/10/l", 592, 276, 90, 20, "EDIT", 10, weight=700, color=MUTED)
    b.text(p, "edge/11/l", 700, 430, 120, 20, "override", 10, weight=700,
           color=RISK_INK)
    b.text(p, "edge/12/l", 946, 528, 110, 20, "guard", 10, weight=700,
           color=RISK_INK)

    b.block(p, "guard", 56, 590, 660, 300, PANEL)
    b.text(p, "guard/t", 78, 608, 620, 26, "HARD GUARDS", 11, weight=700,
           color=INK, tracking=1.6)
    guards = [
        "COMPRESS succeeds only if the output is non-empty, changed, valid and shorter "
        "under the configured tokenizer. Otherwise the original is kept.",
        "System prompt, task instruction and few-shot examples never enter the candidate set.",
        "PRUNE moves an item to the archive; it is absent from every later answer prompt.",
        "A context-limit overflow is a recorded failure, never a silent truncation.",
        "Every episode ends with exactly one terminal reason.",
    ]
    for index, line in enumerate(guards):
        y = 644 + index * 46
        b.text(p, f"guard/{index}/dot", 78, y, 16, 20, "—", 13, weight=700,
               color=ACCENT)
        b.text(p, f"guard/{index}", 100, y, 600, 42, line, 12.5, weight=500,
               color=MUTED, lh="140%")

    b.block(p, "balanced", 744, 590, 700, 300, "#FDF7F6")
    b.text(p, "balanced/t", 766, 608, 660, 26,
           "BALANCED EXPLORATION — RULE-BASED, NOT LEARNED", 11, weight=700,
           color=RISK_INK, tracking=1.1)
    b.text(p, "balanced/b", 766, 644, 656, 220,
           "At ≥ 80% prompt fill the wrapper may override the policy: take the oldest "
           "eligible tool-result observation that supports both COMPRESS and PRUNE with "
           "positive gain, then make a seeded 50/50 draw.\n\nBelow 80%, or with no eligible "
           "item, the trained decision is returned unchanged.\n\nResults from this branch "
           "are reported separately and are never pooled with PPO benchmark numbers.",
           12.5, weight=500, color="#5E3B33", lh="155%")


# ============================================================== frame 4: protocol
def frame_protocol(b: Builder):
    p = "04 · Evaluation protocol"
    frame(b, p, COL_X[1], ROW_Y[1], "#FCFDFE")
    b.header(p, "04", "Evaluation protocol",
             "Four lanes, one frozen protocol, three matched methods, one separate "
             "supplementary branch.")
    lanes = [
        ("PROTOCOL", 150, NEUTRAL, INK),
        ("EXECUTION", 300, WHITE, INK),
        ("ARTIFACTS", 450, EVID, EVID_INK),
        ("ANALYSIS", 600, ACCENT_SOFT, ACCENT),
    ]
    for name, y, fill, color in lanes:
        b.block(p, f"lane/{name}", 56, y, 1388, 140, fill)
        b.text(p, f"lane/{name}/l", 74, y + 13, 150, 24, name, 10, weight=700,
               color=color, tracking=1.6)

    def step(name, x, y, w, title, body, fill=WHITE, accent=LINE, size=11.5):
        b.block(p, name, x, y, w, 100, fill, accent)
        b.text(p, f"{name}/t", x + 12, y + 12, w - 24, 22, title, 13.5, weight=700,
               color=INK)
        b.text(p, f"{name}/b", x + 12, y + 38, w - 24, 54, body, size, weight=500,
               color=MUTED, lh="145%")

    step("p1", 220, 170, 250, "Frozen config",
         "valid split · 15 tasks · seeds 0,1,2\nprofile local-vllm-illustrative")
    step("p2", 486, 170, 250, "Frozen model",
         "Qwen2.5-14B-Instruct-AWQ\npinned tokenizer revision")
    step("p3", 752, 170, 250, "Frozen prompt",
         "one serializer, one budget,\none scoring rule")
    step("p4", 1018, 170, 250, "Frozen plan",
         "identical (task_id, seed) list\nfor every method")
    step("p5", 1284, 170, 140, "Gate",
         "protocol mismatch\naborts the run", "#FDF7F6", "#E8CFC9")

    step("e1", 220, 320, 250, "full_history", "no controller\n45 episodes")
    step("e2", 486, 320, 250, "PPO cache",
         "cache-trained checkpoint\nsame tasks and seeds", CTRL, "#DCCDE4")
    step("e3", 752, 320, 250, "PPO token",
         "token-trained checkpoint\nsame tasks and seeds", CTRL, "#DCCDE4")
    step("e4", 1018, 320, 250, "Balanced rule",
         "separate directory\nnot pooled with PPO", "#FDF7F6", "#E8CFC9")
    step("e5", 1284, 320, 140, "Abort",
         "any failed episode\nfails the job", "#FDF7F6", "#E8CFC9")

    step("a1", 220, 470, 250, "records.jsonl",
         "one row per episode\nterminal reason + cost", EVID, "#EBD9AC")
    step("a2", 486, 470, 250, "summary.json",
         "aggregates, intervals,\nprotocol identity", EVID, "#EBD9AC")
    step("a3", 752, 470, 250, "metrics.csv",
         "flat table for audits\nand replots", EVID, "#EBD9AC")
    step("a4", 1018, 470, 250, "manifest",
         "commit, tokenizer, model,\ncost interpretation", EVID, "#EBD9AC")
    step("a5", 1284, 470, 140, "Checksums",
         "records never\nsilently overwritten", EVID, "#EBD9AC")

    step("n1", 220, 620, 250, "Task-clustered CI",
         "4000 resamples over tasks,\nseeds kept inside a task", ACCENT_SOFT, ACCENT)
    step("n2", 486, 620, 250, "Paired contrast",
         "same (task, seed) pairs;\nzero is a real result", ACCENT_SOFT, ACCENT)
    step("n3", 752, 620, 250, "Figure set",
         "success, cost, tokens, tails,\nterminal mix, frontier", ACCENT_SOFT, ACCENT)
    step("n4", 1018, 620, 250, "Labeling",
         "measured vs illustrative,\nnever merged", ACCENT_SOFT, ACCENT)
    step("n5", 1284, 620, 140, "Report",
         "local only,\nno downloads", ACCENT_SOFT, ACCENT)

    for index in range(3):
        b.arrow(p, f"down/{index}", 145, 250 + index * 150, 145, 310 + index * 150,
                color="#6F7E8C", dashed=True, thickness=1.4)
    b.text(p, "note", 220, 772, 1204, 52,
           "Measured block: 15 tasks × 3 seeds = 45 episodes per method. The balanced "
           "branch has no batch records and is reported as unavailable, not estimated.",
           12, weight=500, color=FAINT)


# ============================================================ frame 5: cost model
def frame_cost(b: Builder):
    p = "05 · Cache-adjusted cost model"
    frame(b, p, COL_X[0], ROW_Y[2], "#FCFDFE")
    b.header(p, "05", "Cache-adjusted cost model",
             "Cost is charged on the exact serialized token sequence, not on a guessed "
             "prompt length.")
    b.block(p, "formula", 56, 150, 690, 210, PANEL)
    b.text(p, "formula/t", 78, 166, 640, 24, "EPISODE COST", 10, weight=700,
           color=FAINT, tracking=1.6)
    b.text(p, "formula/b", 78, 198, 646, 150,
           "Σ over calls  [  cached_prefix × read_rate\n"
           "                + new_prefix × write_rate\n"
           "                + output_tokens × output_rate  ]\n\n"
           "read_rate is far below write_rate  →  a stable prefix is cheap; churn is not.",
           16, weight=600, color=INK, lh="165%")

    b.block(p, "prompt", 766, 150, 678, 210, WHITE)
    b.text(p, "prompt/t", 788, 166, 620, 24, "PREFIX ANATOMY", 10, weight=700,
           color=FAINT, tracking=1.6)
    segs = [
        ("system + few-shot", 788, 200, 210, MODEL, MODEL_INK, "cached"),
        ("task instruction", 1002, 200, 160, ACCENT_SOFT, ACCENT, "cached"),
        ("history items", 1166, 200, 180, CTRL, CTRL_INK, "mutating"),
        ("observation", 1350, 200, 74, EVID, EVID_INK, "new"),
    ]
    for label, x, y, w, fill, color, tag in segs:
        b.rect(p, f"seg/{tag}", x, y, w, 66, fill, radius=6, stroke=LINE,
               width=1)
        b.text(p, f"seg/{tag}/t", x + 6, y + 14, w - 12, 20, label, 10.5,
               weight=700, color=color, align="center")
        b.text(p, f"seg/{tag}/s", x + 6, y + 36, w - 12, 18, tag.upper(), 10,
               weight=700, color=FAINT, align="center", tracking=1)
    b.text(p, "prompt/n", 788, 280, 620, 60,
           "Only the mutating tail changes per turn; a controller that rewrites the head "
           "pays cache-write on every call.", 12.5, weight=500, color=MUTED)

    b.block(p, "measured", 56, 386, 1388, 240, WHITE)
    b.text(p, "measured/t", 78, 402, 900, 24, "MEASURED ON THE 45-EPISODE VALIDATION RUN",
           10, weight=700, color=FAINT, tracking=1.6)
    stats = [
        ("$0.00906", "mean episode cost", "illustrative units"),
        ("91.1%", "cached token fraction", "prefix stability"),
        ("47,772", "mean prompt tokens", "per episode"),
        ("12 / 45", "context overflows", "26.7% of episodes"),
    ]
    for index, (value, label, sub) in enumerate(stats):
        x = 78 + index * 336
        b.text(p, f"stat/{index}/v", x, 436, 300, 54, value, 38, weight=700,
               color=INK, tracking=-1.4)
        b.text(p, f"stat/{index}/l", x, 498, 300, 22, label, 13.5, weight=600,
               color=MUTED)
        b.text(p, f"stat/{index}/s", x, 522, 300, 20, sub, 11.5, weight=500,
               color=FAINT)
    b.text(p, "measured/n", 78, 552, 1340, 60,
           "Identical across full history, PPO cache and PPO token: the frozen checkpoints "
           "emitted no edits on these tasks, so the cost differences are exactly zero. "
           "That is a measured null result, not a formatting accident.", 12.5, weight=500,
           color=MUTED, lh="150%")

    b.block(p, "warn", 56, 650, 1388, 200, "#FDF7F6")
    b.text(p, "warn/t", 78, 666, 1340, 24, "WHAT THE COST NUMBER IS NOT", 10,
           weight=700, color=RISK_INK, tracking=1.6)
    b.text(p, "warn/b", 78, 696, 1336, 140,
           "local-vllm-illustrative is a normalized cache-weighted unit. It is not a dollar "
           "invoice, not a provider bill, and not a measurement of real vLLM cache hits. Any "
           "external comparison must use a versioned pricing profile with a source and date, "
           "and must recompute cost from the same serialized token sequences.", 12.5,
           weight=500, color="#5E3B33", lh="155%")


# =========================================================== frame 6: provenance
def frame_provenance(b: Builder):
    p = "06 · Provenance and trust boundaries"
    frame(b, p, COL_X[1], ROW_Y[2], "#FCFDFE")
    b.header(p, "06", "Provenance and trust boundaries",
             "Three zones, two one-way doors, zero gold labels inside a prompt.")
    zones = [
        ("ZONE A · SIMULATOR ONLY", 56, 420, RISK, RISK_INK,
         ["is_critical", "required_fact_ids", "reference_answer", "importance",
          "expert plan", "pre-termination success"]),
        ("ZONE B · INFERENCE VISIBLE", 530, 420, ACCENT_SOFT, ACCENT,
         ["item text and type", "status and position", "token counts", "valid actions",
          "compression gain", "prompt fill"]),
        ("ZONE C · EVIDENCE", 1004, 440, EVID, EVID_INK,
         ["records.jsonl", "summary.json", "metrics.csv", "pruned archive",
          "manifest + checksums", "figures"]),
    ]
    for name, x, w, fill, color, items in zones:
        b.block(p, name, x, 150, w, 430, fill)
        b.text(p, f"{name}/l", x + 18, 168, w - 36, 22, name, 10, weight=700,
               color=color, tracking=1.3)
        for index, item in enumerate(items):
            b.text(p, f"{name}/i{index}", x + 18, 208 + index * 52, w - 36, 40,
                   item, 14.5, weight=600, color=INK)
            b.rule(p, f"{name}/r{index}", x + 18, 250 + index * 52, w - 36,
                   "#FFFFFF99")

    b.arrow(p, "door1", 478, 330, 528, 330, ACCENT, thickness=2.5)
    b.text(p, "door1/t", 486, 292, 40, 30, "B", 18, weight=700, color=ACCENT,
           align="center")
    b.text(p, "door1/s", 372, 368, 130, 56, "only masked,\nlabel-free state", 10.5,
           weight=500, color=FAINT, align="center")

    b.arrow(p, "door2", 952, 330, 1002, 330, EVID_INK, thickness=2.5)
    b.text(p, "door2/t", 960, 292, 40, 30, "C", 18, weight=700, color=EVID_INK,
           align="center")
    b.text(p, "door2/s", 846, 368, 120, 56, "append-only\nrecord of what ran", 10.5,
           weight=500, color=FAINT, align="center")

    b.block(p, "forbidden", 56, 606, 1388, 120, "#FDF7F6")
    b.text(p, "forbidden/t", 78, 622, 1340, 24, "FORBIDDEN PATHS", 10, weight=700,
           color=RISK_INK, tracking=1.6)
    b.text(p, "forbidden/b", 78, 652, 1340, 64,
           "Zone A → prompt   ·   Zone A → features   ·   Zone A → candidate ordering   ·   "
           "Zone A → filenames or logs.   PRUNE keeps originals in the immutable archive for "
           "diagnostics, but the archive is never serialized into the answerer prompt.",
           12.5, weight=500, color="#5E3B33", lh="150%")

    b.text(p, "foot", 56, 750, 1388, 110,
           "Why this page exists: the plan treats a single leaked label as a disqualifying "
           "result. The diagram is the review artifact — if a proposed change adds an arrow "
           "from Zone A into Zone B, the change is rejected regardless of its measured score.",
           13.5, weight=500, color=MUTED, lh="155%")


# ============================================================ frame 7: matrix
def frame_matrix(b: Builder):
    p = "07 · Experiment matrix"
    frame(b, p, COL_X[0], ROW_Y[3], "#FCFDFE")
    b.header(p, "07", "Experiment matrix",
             "What is measured, what is planned, and what must never be pooled.")
    cols = [("METHOD", 68, 310), ("FAMILY", 398, 190), ("TRAINING SIGNAL", 608, 310),
            ("STATUS", 938, 170), ("REPORTING", 1128, 300)]
    for name, x, w in cols:
        b.text(p, f"col/{name}", x, 156, w, 22, name, 10.5, weight=700,
               color=FAINT, tracking=1.5)
    b.rule(p, "colrule", 56, 182, 1388, "#C9D4DE", 2)

    rows = [
        ("full_history", "no controller", "none", "MEASURED · 45 ep", ACCENT_SOFT, ACCENT,
         "main benchmark baseline"),
        ("ppo_cache", "learned PPO", "success − cache cost", "MEASURED · 45 ep", CTRL, CTRL_INK,
         "main benchmark treatment"),
        ("ppo_token", "learned PPO", "success − token cost", "MEASURED · 45 ep", CTRL, CTRL_INK,
         "main benchmark control"),
        ("balanced_exploration", "rule-based wrapper", "no training", "UNAVAILABLE", RISK, RISK_INK,
         "supplementary only, never pooled"),
        ("sliding window", "fixed heuristic", "none", "PLANNED", NEUTRAL, MUTED,
         "baseline grid"),
        ("observation masking", "fixed heuristic", "none", "PLANNED", NEUTRAL, MUTED,
         "baseline grid"),
        ("threshold compaction", "fixed heuristic", "none", "PLANNED", NEUTRAL, MUTED,
         "baseline grid"),
        ("LLMLingua-2 compression", "external compressor", "none", "PLANNED", NEUTRAL, MUTED,
         "needs licence + version pin"),
        ("CADOC-style analytical", "analytical rule", "none", "PLANNED", NEUTRAL, MUTED,
         "baseline grid"),
        ("random valid action", "sanity floor", "none", "PLANNED", NEUTRAL, MUTED,
         "must not beat PPO"),
        ("always KEEP", "sanity floor", "none", "PLANNED", NEUTRAL, MUTED,
         "must equal full history"),
    ]
    for index, (method, family, signal, status, fill, color, note) in enumerate(rows):
        y = 194 + index * 60
        if index % 2 == 0:
            b.rect(p, f"zebra/{index}", 56, y - 8, 1388, 56, "#FAFCFD", radius=0)
        b.text(p, f"row/{index}/m", 68, y + 6, 310, 24, method, 13.5, weight=700,
               color=INK)
        b.text(p, f"row/{index}/f", 398, y + 7, 190, 22, family, 11.5, weight=500,
               color=MUTED)
        b.text(p, f"row/{index}/s", 608, y + 7, 310, 22, signal, 11.5, weight=500,
               color=MUTED)
        b.pill(p, f"row/{index}/p", 940, y + 3, 164, 28, status, fill, color, size=10)
        b.text(p, f"row/{index}/n", 1128, y + 7, 300, 22, note, 11.5, weight=500,
               color=FAINT)

    b.text(p, "matrixnote", 56, 880, 1388, 24,
           "Unmeasured rows are plans, not results. This table is the guard against quoting a "
           "baseline number nobody ran.", 11.5, weight=500, color=FAINT)


# ============================================================ frame 8: findings
def frame_findings(b: Builder):
    p = "08 · Findings and next actions"
    frame(b, p, COL_X[1], ROW_Y[3], "#FCFDFE")
    b.header(p, "08", "Findings and next actions",
             "What the 45-episode run actually supports, and what it does not.")
    b.block(p, "measured", 56, 150, 660, 290, PANEL)
    b.text(p, "measured/t", 78, 166, 620, 24, "MEASURED · 15 TASKS × 3 SEEDS", 10,
           weight=700, color=FAINT, tracking=1.5)
    b.text(p, "measured/v", 78, 196, 320, 96, "73.3%", 64, weight=700, color=INK,
           tracking=-3)
    b.text(p, "measured/c", 78, 296, 620, 40,
           "success, identical for full history, PPO cache and PPO token", 13.5,
           weight=600, color=MUTED)
    b.text(p, "measured/b", 78, 340, 616, 92,
           "33 successes · 12 context overflows per method · 0 memory edits · "
           "paired contrast 0.0 on all 45 pairs.", 12.5, weight=500, color=MUTED,
           lh="150%")

    b.block(p, "reading", 744, 150, 700, 290, "#FDF7F6")
    b.text(p, "reading/t", 766, 166, 660, 24, "READING IT HONESTLY", 10, weight=700,
           color=RISK_INK, tracking=1.5)
    b.text(p, "reading/b", 766, 198, 656, 226,
           "The frozen checkpoints made no edits on this task sample, so the controller had "
           "no opportunity to change cost or success. This is a null result for the "
           "controller, not evidence that it is harmful, and not evidence that it works. "
           "A credible win needs episodes where the controller actually acts — deeper "
           "histories, tighter budgets, or a lower edit threshold — plus the planned "
           "baseline grid under the same protocol.", 13, weight=500, color="#5E3B33",
           lh="160%")

    b.block(p, "next", 56, 470, 1388, 390, WHITE)
    b.text(p, "next/t", 78, 486, 1340, 24, "NEXT ACTIONS, IN ORDER", 10, weight=700,
           color=FAINT, tracking=1.5)
    actions = [
        ("01", "Raise edit pressure", "Re-run with a lower gate threshold or a tighter token "
                                      "budget so EDIT is actually sampled."),
        ("02", "Run the baseline grid", "Sliding window, masking, threshold compaction, "
                                        "random and always-KEEP on identical tasks."),
        ("03", "Add the balanced batch", "Implement the rule-based policy in the batch "
                                         "evaluator before any claim about it."),
        ("04", "Freeze then test", "Select checkpoint and reward weight on validation; touch "
                                   "valid_unseen only once."),
    ]
    for index, (num, title, body) in enumerate(actions):
        x = 78 + (index % 2) * 690
        y = 528 + (index // 2) * 152
        b.text(p, f"act/{index}/n", x, y, 40, 32, num, 19, weight=700, color=ACCENT)
        b.text(p, f"act/{index}/t", x + 46, y, 590, 28, title, 15.5, weight=700,
               color=INK)
        b.text(p, f"act/{index}/b", x + 46, y + 32, 580, 90, body, 12.5, weight=500,
               color=MUTED, lh="150%")

    b.text(p, "sig", 78, 870, 1340, 22,
           "Sources: results_from_vm/preliminary_*_valid15 · 45 episodes per method · "
           "cost profile local-vllm-illustrative · commit a32f6d1", 10.5, weight=500,
           color=FAINT)


def main() -> None:
    b = Builder()
    frame_architecture(b)
    frame_sequence(b)
    frame_state(b)
    frame_protocol(b)
    frame_cost(b)
    frame_provenance(b)
    frame_matrix(b)
    frame_findings(b)
    names = ["01 · Layered architecture", "02 · Turn-level sequence",
             "03 · Controller state machine", "04 · Evaluation protocol",
             "05 · Cache-adjusted cost model", "06 · Provenance and trust boundaries",
             "07 · Experiment matrix", "08 · Findings and next actions"]
    b.add("canvas.review-many", ids=names, preview="files")
    print(json.dumps({"batch": b.steps, "stopOnError": True}, indent=None))


if __name__ == "__main__":
    main()
