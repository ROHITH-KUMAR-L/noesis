#!/usr/bin/env python3
"""Build the two Noesis submissions from prose and measured local records.

Document-only dependencies: python-docx, matplotlib, numpy, Pillow.
Verification additionally uses PyMuPDF. No model, dataset or inference download.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent
OUT = ROOT / "publication_artifacts"
TITLE = (
    "Noesis: Cache-Aware Memory Management for Language-Model Agents Using Reinforcement Learning"
)
AUTHORS = [
    ("Rohith Kumar L", "1RV24CS233"),
    ("Rohith S Panchamukhi", "1RV24CS234"),
    ("Ramakrishna V Bhat", "1RV24CS222"),
]
GUIDE = "Prof. Savitri Kulkarni"
COLLEGE = "RV College of Engineering"
FONT = "Liberation Serif"
INK = "#172630"
GREEN = "#176d61"
BLUE = "#34517b"
GOLD = "#947024"
REFERENCES = [
    "[1] M. Shridhar, X. Yuan, M.-A. Côté, Y. Bisk, A. Trischler, and M. Hausknecht, "
    "“ALFWorld: Aligning Text and Embodied Environments for Interactive Learning,” "
    "ICLR, 2021. arXiv:2010.03768. https://arxiv.org/abs/2010.03768",
    "[2] S. Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” "
    "ICLR, 2023. arXiv:2210.03629. https://arxiv.org/abs/2210.03629",
    "[3] H. Jiang, Q. Wu, C.-Y. Lin, Y. Yang, and L. Qiu, "
    "“LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models,” "
    "EMNLP, 2023. arXiv:2310.05736. https://arxiv.org/abs/2310.05736",
    "[4] Z. Pan et al., “LLMLingua-2: Data Distillation for Efficient and Faithful "
    "Task-Agnostic Prompt Compression,” Findings of ACL, 2024. arXiv:2403.12968. "
    "https://arxiv.org/abs/2403.12968",
    "[5] W. Kwon et al., “Efficient Memory Management for Large Language Model Serving "
    "with PagedAttention,” SOSP, 2023. arXiv:2309.06180. https://arxiv.org/abs/2309.06180",
    "[6] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "
    "“Proximal Policy Optimization Algorithms,” arXiv:1707.06347, 2017. "
    "https://arxiv.org/abs/1707.06347",
    "[7] J. Schulman, P. Moritz, S. Levine, M. I. Jordan, and P. Abbeel, "
    "“High-Dimensional Continuous Control Using Generalized Advantage Estimation,” "
    "ICLR, 2016. arXiv:1506.02438. https://arxiv.org/abs/1506.02438",
    "[8] Qwen Team, “Qwen2.5-14B-Instruct-AWQ,” official model card, 2024. "
    "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-AWQ",
]
ABSTRACT = (
    "A language-model agent repeatedly reads its earlier actions and observations before "
    "choosing a new action. That history is useful, but retaining it also increases the "
    "input sent across an episode. Noesis treats memory management as a sequential "
    "control problem around a frozen language model. A lightweight Proximal Policy "
    "Optimization controller first decides whether to edit history and then selects "
    "KEEP, COMPRESS or PRUNE for eligible items. The memory engine validates every "
    "operation, protects the task and system instructions, and excludes pruned originals "
    "from subsequent prompts. A shared serializer supplies exact token IDs to a "
    "configurable prefix-cache cost simulator, keeping cumulative input volume distinct "
    "from cache-adjusted cost. The implementation runs real ALFWorld text tasks with "
    "Qwen2.5-14B-Instruct-AWQ and exposes turn-level decisions through a live inspection "
    "interface. A preliminary validation comparison contains 135 episode records across "
    "15 distinct tasks, three evaluation seeds and three methods. Each method achieves "
    "73.3% completion, with mean cumulative input of 47,772.3 tokens and mean simulated "
    "cost of 0.0090607 normalized units. The selected controllers retain history on this "
    "sample, matching the full-history reference. The resulting contribution is an "
    "operational, auditable framework for studying cache-priced memory decisions, with "
    "clear separation between implemented mechanisms and measured efficiency outcomes."
)


def records():
    groups = {}
    for method in ("full_history", "ppo_cache", "ppo_token"):
        path = ROOT / f"results_from_vm/preliminary_{method}_valid15/records.jsonl"
        groups[method] = [json.loads(line) for line in path.read_text().splitlines() if line]
    assert all(len(rows) == 45 for rows in groups.values())
    for rows in groups.values():
        assert sum(bool(r["success"]) for r in rows) == 33
        assert sum(r["edits"] for r in rows) == 0
        assert len({r["task_id"] for r in rows}) == 15
    rows = groups["full_history"]
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], r)
    unique = list(by_task.values())
    assert len(unique) == 15
    fit = np.polyfit([r["turns"] for r in unique], [r["prompt_tokens_total"] for r in unique], 1)
    aggregate = json.loads(
        (ROOT / "comparison_artifacts/detailed15/detailed_stats.json").read_text()
    )
    assert np.isclose(fit[0], aggregate["regression"]["slope_tokens_per_turn"])
    for key in ("prompt_tokens_total", "cached_tokens_total", "written_tokens_total"):
        assert np.isclose(np.mean([r[key] for r in rows]), aggregate["token_components"][key])
    for method, rs in groups.items():
        for r in rs:
            ref = by_task[r["task_id"]]
            for k in ("success", "turns", "prompt_tokens_total", "total_cost", "edits"):
                assert r[k] == ref[k], (method, k)
    return groups, unique, fit, aggregate


def savefig(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "figures" / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def diagram_box(ax, xy, w, h, title, subtitle="", color=BLUE, fontsize=9):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            linewidth=0.9,
            edgecolor=color,
            facecolor="#f5f8fa",
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.65 if subtitle else y + h * 0.5,
        title,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.26,
            subtitle,
            ha="center",
            va="center",
            fontsize=fontsize - 0.7,
            color="#394957",
        )


def figures(unique, fit, aggregate):
    plt.rcParams.update(
        {
            "font.family": "Liberation Serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "svg.fonttype": "none",
        }
    )
    # Print adaptations of ONLY Clearly P2 and P4; no new architecture panels.
    fig, ax = plt.subplots(figsize=(3.35, 4.25))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    stages = [
        ("1  Observe memory state", "Items, spans, costs and legal operations"),
        ("2  Decide gate and item actions", "NO_EDIT / EDIT; KEEP / COMPRESS / PRUNE"),
        ("3  Execute legal memory operations", "Failed compression preserves the original"),
        ("4  Serialize protected + active content", "Exact tokenizer IDs; check context limit"),
        ("5  Generate with the frozen model", "Qwen action from the serialized input"),
        ("6  Meter the completed call", "Input, cached, written and output tokens"),
        ("7  Execute action in ALFWorld", "Record observation and terminal outcome"),
        ("8  Continue or finish the episode", "Append history; return next state or record"),
    ]
    for i, (title, sub) in enumerate(stages):
        y = 0.89 - i * 0.122
        diagram_box(ax, (0.035, y), 0.93, 0.095, title, sub, fontsize=8.8)
        if i < 7:
            ax.annotate(
                "",
                xy=(0.5, y - 0.021),
                xytext=(0.5, y - 0.003),
                arrowprops={"arrowstyle": "-|>", "color": GREEN, "lw": 0.85},
            )
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    savefig(fig, "p2")

    fig, ax = plt.subplots(figsize=(3.35, 3.25))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    diagram_box(
        ax,
        (0.18, 0.855),
        0.64,
        0.12,
        "Active memory item",
        "Current text + diagnostic original",
        fontsize=9.5,
    )
    diagram_box(
        ax,
        (0.18, 0.66),
        0.64,
        0.12,
        "Eligibility and policy decision",
        "Protected content is outside this path",
        fontsize=9.2,
    )
    ax.annotate(
        "", xy=(0.5, 0.785), xytext=(0.5, 0.85), arrowprops={"arrowstyle": "-|>", "color": GREEN}
    )
    for x, title, sub, color in [
        (0.015, "KEEP", "Unchanged", GREEN),
        (0.35, "COMPRESS", "Validate shortening", BLUE),
        (0.685, "PRUNE", "Exclude from prompt", "#944335"),
    ]:
        diagram_box(ax, (x, 0.40), 0.30, 0.13, title, sub, color, 9.0)
        ax.annotate(
            "",
            xy=(x + 0.15, 0.54),
            xytext=(0.5, 0.65),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.8},
        )
    diagram_box(ax, (0.015, 0.155), 0.30, 0.15, "Active view", "Original retained", GREEN, 8.6)
    diagram_box(ax, (0.35, 0.155), 0.30, 0.15, "Active view", "Shorter or unchanged", BLUE, 8.6)
    diagram_box(ax, (0.685, 0.155), 0.30, 0.15, "Archive only", "Not model-visible", "#944335", 8.6)
    for x in (0.165, 0.50, 0.835):
        ax.annotate(
            "",
            xy=(x, 0.313),
            xytext=(x, 0.395),
            arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 0.8},
        )
    ax.text(
        0.5,
        0.045,
        "Operation results and provenance remain inspectable.",
        ha="center",
        va="center",
        fontsize=8.8,
    )
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    savefig(fig, "p4")

    fig, ax = plt.subplots(figsize=(6.1, 2.75))
    labels = ["Full history", "Cache-reward PPO", "Token-reward PPO"]
    bars = ax.bar(labels, [100 * 11 / 15] * 3, color=[BLUE, GREEN, GOLD], width=0.53)
    ax.set(ylim=(0, 100), ylabel="Task success (%)")
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 2,
            "73.3%\n11 / 15 tasks",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    savefig(fig, "success")

    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    x = np.array([r["turns"] for r in unique])
    y = np.array([r["prompt_tokens_total"] / 1000 for r in unique])
    ax.scatter(x, y, s=34, color=GREEN, edgecolors="white", linewidth=0.6, zorder=3)
    xx = np.linspace(min(x), max(x), 100)
    ax.plot(xx, np.polyval(fit, xx) / 1000, color=BLUE, lw=1.4, label="Descriptive linear fit")
    ax.set(xlabel="Episode turns", ylabel="Cumulative prompt tokens (thousands)")
    ax.grid(alpha=0.15)
    ax.text(
        0.04,
        0.96,
        "15 distinct tasks\nR² = 0.9704",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
    )
    fig.tight_layout()
    savefig(fig, "tokens")

    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    vals = [
        aggregate["cost_components"][k]
        for k in ("cache_read_cost", "cache_write_cost", "output_cost")
    ]
    colors = [GREEN, BLUE, GOLD]
    b = ax.barh(["Cache read", "Cache write", "Output"], vals, color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set(xlabel="Normalized simulated cost units", xlim=(0, 0.0055))
    for rect, v in zip(b, vals, strict=False):
        ax.text(
            v + 0.00008,
            rect.get_y() + rect.get_height() / 2,
            f"{v:.6f}",
            ha="left",
            va="center",
            fontsize=9.5,
        )
    ax.ticklabel_format(axis="x", style="plain")
    ax.grid(axis="x", alpha=0.13)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "costs")


def font_run(run, size=None, bold=None):
    run.font.name = FONT
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    return run


def base_doc(paper=False):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5 if paper else 8.2677)
    sec.page_height = Inches(11 if paper else 11.6929)
    sec.top_margin = Inches(0.75 if paper else 0.80)
    sec.bottom_margin = Inches(0.75 if paper else 0.75)
    sec.left_margin = Inches(0.65 if paper else 1.0)
    sec.right_margin = Inches(0.65 if paper else 0.85)
    sec.header_distance = Inches(0.25)
    sec.footer_distance = Inches(0.32)
    for name in (
        "Normal",
        "Body Text",
        "Caption",
        "Title",
        "Subtitle",
        "Heading 1",
        "Heading 2",
        "Heading 3",
    ):
        s = doc.styles[name]
        s.font.name = FONT
        s.font.color.rgb = RGBColor(0, 0, 0)
        s.font.size = Pt(10 if paper else 12)
    s = doc.styles["Normal"]
    s.paragraph_format.line_spacing = 1.06
    s.paragraph_format.space_after = Pt(4 if paper else 5)
    s.paragraph_format.widow_control = True
    for name, size in (("Heading 1", 10 if paper else 16), ("Heading 2", 10 if paper else 13)):
        s = doc.styles[name]
        s.font.size = Pt(size)
        s.font.bold = True
        s.paragraph_format.space_before = Pt(9 if paper else 4)
        s.paragraph_format.space_after = Pt(5 if paper else 9)
        s.paragraph_format.keep_with_next = True
    doc.styles["Caption"].font.size = Pt(8 if paper else 10)
    doc.styles["Caption"].paragraph_format.space_after = Pt(6 if paper else 8)
    doc.styles["Caption"].paragraph_format.line_spacing = 1.0
    doc.core_properties.title = TITLE
    doc.core_properties.author = "; ".join(a for a, _ in AUTHORS)
    doc.core_properties.subject = "Artificial Intelligence and Machine Learning (AI253IA)"
    doc.core_properties.keywords = "Noesis; ALFWorld; PPO; cache-aware memory management"
    return doc


def text(doc, body, style=None, align=None, size=None, bold=None):
    p = doc.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if align is None else align
    font_run(p.add_run(body), size, bold)
    return p


def field(p, instr, default="1"):
    r = OxmlElement("w:r")
    f = OxmlElement("w:fldChar")
    f.set(qn("w:fldCharType"), "begin")
    r.append(f)
    p._p.append(r)
    r = OxmlElement("w:r")
    i = OxmlElement("w:instrText")
    i.text = instr
    r.append(i)
    p._p.append(r)
    r = OxmlElement("w:r")
    f = OxmlElement("w:fldChar")
    f.set(qn("w:fldCharType"), "separate")
    r.append(f)
    p._p.append(r)
    font_run(p.add_run(default), 10)
    r = OxmlElement("w:r")
    f = OxmlElement("w:fldChar")
    f.set(qn("w:fldCharType"), "end")
    r.append(f)
    p._p.append(r)


def page_number(sec, fmt="decimal", start=1):
    sec.footer.is_linked_to_previous = False
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(p, " PAGE ")
    num = sec._sectPr.find(qn("w:pgNumType"))
    if num is None:
        num = OxmlElement("w:pgNumType")
        sec._sectPr.append(num)
    num.set(qn("w:fmt"), fmt)
    num.set(qn("w:start"), str(start))


def table(doc, caption, rows, paper=False):
    text(doc, caption, "Caption", WD_ALIGN_PARAGRAPH.CENTER)
    t = doc.add_table(rows=0, cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    total = 3.45 if paper else 6.4
    n = len(rows[0])
    if n == 2:
        widths = [total * 0.30, total * 0.70]
    elif n == 5:
        widths = [total * 0.25, total * 0.13, total * 0.23, total * 0.23, total * 0.16]
    elif n == 4:
        widths = [total * 0.24, total * 0.22, total * 0.27, total * 0.27]
    else:
        widths = [total / n] * n
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, vals in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(vals):
            cells[j].width = Inches(widths[j])
            cells[j].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cells[j].paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            font_run(p.add_run(v.strip()), 8 if paper else 10, i == 0)
            tcpr = cells[j]._tc.get_or_add_tcPr()
            if i == 0:
                sh = OxmlElement("w:shd")
                sh.set(qn("w:fill"), "E9EEF2")
                tcpr.append(sh)
            margins = OxmlElement("w:tcMar")
            for side in ("top", "left", "bottom", "right"):
                el = OxmlElement(f"w:{side}")
                el.set(qn("w:w"), "65")
                el.set(qn("w:type"), "dxa")
                margins.append(el)
            tcpr.append(margins)
        trpr = t.rows[-1]._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            repeat = OxmlElement("w:tblHeader")
            trpr.append(repeat)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH"):
        b = OxmlElement("w:" + edge)
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), "B8C3CC")
        borders.append(b)
    t._tbl.tblPr.append(borders)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(0)
    font_run(p.add_run(""), 2)


def image(doc, key, caption, paper=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(4)
    if paper:
        width = 3.35
    else:
        width = {"p2": 3.65, "p4": 4.55, "tokens": 5.7, "costs": 5.6, "success": 6.0}[key]
    p.add_run().add_picture(str(OUT / "figures" / f"{key}.png"), width=Inches(width))
    text(doc, caption, "Caption", WD_ALIGN_PARAGRAPH.CENTER)


def prose(doc, source, paper=False):
    lines = source.strip().splitlines()
    i = 0
    new_page = False
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "<!-- PAGE -->":
            new_page = True
            i += 1
            continue
        if line.startswith("# "):
            p = text(
                doc,
                line[2:],
                "Heading 1",
                WD_ALIGN_PARAGRAPH.CENTER if paper else WD_ALIGN_PARAGRAPH.LEFT,
            )
            if new_page:
                p.paragraph_format.page_break_before = True
                new_page = False
            i += 1
            continue
        if line.startswith("## "):
            p = text(doc, line[3:], "Heading 2", WD_ALIGN_PARAGRAPH.LEFT)
            if paper:
                for r in p.runs:
                    r.italic = True
            i += 1
            continue
        if line.startswith("@figure "):
            key = line.split()[1]
            cap = []
            i += 1
            while lines[i].strip() != "@end":
                cap.append(lines[i].strip())
                i += 1
            image(doc, key, " ".join(cap), paper)
            i += 1
            continue
        if line.startswith("@table "):
            caption = line[7:]
            rows = []
            i += 1
            while lines[i].strip() != "@end":
                rows.append(lines[i].split("|"))
                i += 1
            table(doc, caption, rows, paper)
            i += 1
            continue
        if line.startswith("@equation "):
            p = text(doc, line[10:], align=WD_ALIGN_PARAGRAPH.CENTER, size=10 if paper else 12)
            p.paragraph_format.keep_together = True
            i += 1
            continue
        if line == "@references":
            for ref in REFERENCES:
                p = text(doc, ref, size=8.5 if paper else 10.5)
                p.paragraph_format.space_after = Pt(6 if paper else 10)
                p.paragraph_format.line_spacing = 1.0 if paper else 1.1
                p.paragraph_format.keep_together = True
            i += 1
            continue
        parts = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "@", "<!--")):
            parts.append(lines[i].strip())
            i += 1
        p = text(doc, " ".join(parts))
        if paper:
            p.paragraph_format.first_line_indent = Inches(0.12)


def center(doc, body, size=14, bold=False, after=12):
    p = text(doc, body, align=WD_ALIGN_PARAGRAPH.CENTER, size=size, bold=bold)
    p.paragraph_format.space_after = Pt(after)
    return p


def contents_line(doc, label, page, bold=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.0
    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER

    p.paragraph_format.tab_stops.add_tab_stop(
        Inches(6.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
    )
    font_run(p.add_run(label + "\t" + str(page)), 11, bold)
    return p


def report():
    doc = base_doc()
    center(doc, "RV COLLEGE OF ENGINEERING®, BENGALURU – 560059", 16, True, 8)
    center(doc, "(Autonomous Institution Affiliated to VTU, Belagavi)", 12, False, 18)
    center(doc, "DEPARTMENT OF COMPUTER SCIENCE\nAND ENGINEERING", 16, True, 24)
    center(doc, TITLE, 21, True, 20)
    center(doc, "Mini-Project Report", 15, True, 18)
    center(doc, "Submitted by", 12, False, 8)
    t = doc.add_table(rows=0, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for name, usn in AUTHORS:
        c = t.add_row().cells
        for cell, val in zip(c, (name, usn), strict=False):
            p = cell.paragraphs[0]
            font_run(p.add_run(val), 12, True)
            p.paragraph_format.space_after = Pt(9)
    center(doc, "Artificial Intelligence and Machine Learning\nCourse Code: AI253IA", 14, True, 20)
    center(doc, "Under the Guidance of", 12, False, 8)
    center(doc, GUIDE, 15, True, 6)
    center(
        doc,
        "Department of Computer Science and Engineering\nRV College of Engineering, Bengaluru",
        12,
        False,
        10,
    )
    doc.add_page_break()
    center(doc, "RV COLLEGE OF ENGINEERING®, BENGALURU – 560059", 15, True, 8)
    center(doc, "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING", 13, True, 25)
    center(doc, "CERTIFICATE", 17, True, 24)
    text(
        doc,
        f"This report, titled “{TITLE}”, is submitted by Rohith Kumar L "
        "(1RV24CS233), Rohith S Panchamukhi (1RV24CS234) and Ramakrishna V Bhat "
        "(1RV24CS222), Department of Computer Science and Engineering, RV College "
        "of Engineering, Bengaluru, towards the mini-project component of "
        "Artificial Intelligence and Machine Learning (AI253IA).",
    )
    text(
        doc,
        f"The work presented concerns the design, implementation and validation "
        f"of Noesis under the guidance of {GUIDE}. The report documents the "
        "implemented system and the evaluation evidence retained by the project team.",
    )
    text(
        doc,
        "Faculty certification and examination endorsement are to be completed "
        "by the authorized signatories below.",
    )
    for _ in range(2):
        doc.add_paragraph()
    table(
        doc,
        "",
        [
            ["Faculty Guide", "Head of the Department"],
            [GUIDE, "Department of CSE, RVCE"],
            ["Signature: __________________", "Signature: __________________"],
        ],
    )
    center(doc, "External Examination", 13, True, 12)
    text(doc, "1. Examiner: ____________________    Signature / Date: ____________________")
    text(doc, "2. Examiner: ____________________    Signature / Date: ____________________")
    sec = doc.add_section(WD_SECTION_START.NEW_PAGE)
    page_number(sec, "lowerRoman", 1)
    center(doc, "Acknowledgement", 16, True, 20)
    text(
        doc,
        f"We thank {GUIDE}, Department of Computer Science and Engineering, "
        "RV College of Engineering, for guiding this project. Her support helped us "
        "connect reinforcement-learning ideas with the practical demands of a "
        "working language-model agent.",
    )
    text(
        doc,
        "We are grateful to the department and the college for the academic "
        "setting in which this work was undertaken. Building Noesis required us "
        "to move between learning algorithms, software interfaces and careful "
        "experimental interpretation; that combination made the project especially valuable.",
    )
    text(
        doc,
        "We also acknowledge the researchers and maintainers behind ALFWorld, "
        "Qwen, PyTorch, vLLM and the open-source Python ecosystem. Their published "
        "methods, implementations and documentation made the system possible.",
    )
    text(
        doc,
        "Within the team, we benefited from reviewing implementation choices "
        "and checking that the report describes what the system actually executes. "
        "The remaining responsibility for the content and interpretation of this "
        "report rests with us.",
    )
    for name, usn in AUTHORS:
        text(doc, f"{name} ({usn})", align=WD_ALIGN_PARAGRAPH.RIGHT)
    doc.add_page_break()
    center(doc, "Abstract", 16, True, 20)
    text(doc, ABSTRACT)
    text(
        doc,
        "Keywords: reinforcement learning; PPO; language-model agents; memory "
        "management; prompt caching; ALFWorld.",
        size=11,
    )
    doc.add_page_break()
    center(doc, "Table of Contents", 16, True, 18)
    for label, page in [
        ("Acknowledgement", "i"),
        ("Abstract", "ii"),
        ("Table of Contents", "iii"),
        ("List of Figures and Tables", "iv"),
        ("1. Introduction", 1),
        ("2. Background and Related Work", 2),
        ("3. Software Requirement Specification", 4),
        ("4. System Architecture and Data Flow", 5),
        ("5. Controller Design", 7),
        ("6. Implementation", 9),
        ("7. Experimental Methodology", 11),
        ("8. Results and Analysis", 12),
        ("    8.1 Task completion", 12),
        ("    8.2–8.3 Context growth", 13),
        ("    8.4–8.6 Cache-adjusted cost", 14),
        ("    8.7–8.9 Interpretation and evidence boundaries", 15),
        ("9. Deployment, Verification and Reproducibility", 16),
        ("10. Conclusion and Future Work", 17),
        ("11. References", 18),
        ("Appendix A. Artefact and Metric Guide", 19),
    ]:
        contents_line(doc, label, page)
    doc.add_page_break()
    center(doc, "List of Figures and Tables", 16, True, 18)
    text(doc, "List of Figures", "Heading 2", WD_ALIGN_PARAGRAPH.LEFT)
    for label, page in [
        ("Figure 4.1: Turn-level pipeline (Clearly P2 adaptation)", 5),
        ("Figure 4.2: Memory lifecycle (Clearly P4 adaptation)", 6),
        ("Figure 8.1: Measured validation success", 12),
        ("Figure 8.2: Cumulative prompt tokens and episode turns", 13),
        ("Figure 8.3: Mean simulated cost composition", 14),
    ]:
        contents_line(doc, label, page)
    text(doc, "List of Tables", "Heading 2", WD_ALIGN_PARAGRAPH.LEFT)
    for label, page in [
        ("Table 2.1: Context-management strategies", 3),
        ("Table 3.1: Implemented system components", 4),
        ("Table 5.1: Item-level controller features", 7),
        ("Table 7.1: Measured evaluation protocol", 11),
        ("Table 8.1: Three-arm comparison", 12),
        ("Table 9.1: Verification contracts", 16),
        ("Table A.1: Measurement and diagram sources", 19),
    ]:
        contents_line(doc, label, page)
    sec = doc.add_section(WD_SECTION_START.NEW_PAGE)
    page_number(sec, "decimal", 1)
    sec.header.is_linked_to_previous = False
    p = sec.header.paragraphs[0]
    font_run(p.add_run("Noesis — Cache-Aware Memory Management"), 9)
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    prose(doc, (SOURCE / "report.md").read_text())
    doc.save(OUT / "Noesis_Project_Report.docx")


def paper():
    doc = base_doc(True)
    center(doc, TITLE, 23, False, 11)
    t = doc.add_table(rows=1, cols=4)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, (name, usn) in enumerate(AUTHORS + [(GUIDE, "Faculty Guide")]):
        cell = t.rows[0].cells[i]
        cell.width = Inches(1.8)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(0)
        for j, line in enumerate(
            [
                name,
                usn,
                "Dept. of Computer Science",
                "and Engineering",
                COLLEGE,
                "Bengaluru, India",
            ]
        ):
            if j:
                p.add_run().add_break()
            font_run(p.add_run(line), 9, j == 0)
    sec = doc.add_section(WD_SECTION_START.CONTINUOUS)
    cols = sec._sectPr.find(qn("w:cols"))
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "360")
    p = text(doc, "Abstract—" + ABSTRACT, size=9, bold=True)
    p.paragraph_format.line_spacing = 1.0
    text(
        doc,
        "Index Terms—reinforcement learning, PPO, language-model agents, "
        "memory management, prefix caching, ALFWorld.",
        size=9,
        bold=True,
    )
    prose(doc, (SOURCE / "paper.md").read_text(), True)
    # A continuous one-column closing section balances the final two-column page.
    ending = doc.add_section(WD_SECTION_START.CONTINUOUS)
    ending._sectPr.find(qn("w:cols")).set(qn("w:num"), "1")
    ending._sectPr.find(qn("w:cols")).set(qn("w:space"), "0")
    doc.save(OUT / "Noesis_Research_Paper.docx")


def main():
    OUT.mkdir(exist_ok=True)
    for name in ("figures", "statistics", "diagrams"):
        (OUT / name).mkdir(exist_ok=True)
    groups, unique, fit, aggregate = records()
    figures(unique, fit, aggregate)
    for src in Path("/tmp/opencode/noesis-document-diagrams").glob("*"):
        shutil.copy2(src, OUT / "diagrams" / src.name)
    report()
    paper()
    summary = {
        "distinct_tasks": 15,
        "episodes": 135,
        "success_per_method": 33,
        "episodes_per_method": 45,
        "effective_task_sample": 15,
        "mean_prompt_tokens": aggregate["token_components"]["prompt_tokens_total"],
        "aggregate_cached_token_ratio": sum(
            r["cached_tokens_total"] for r in groups["full_history"]
        )
        / sum(r["prompt_tokens_total"] for r in groups["full_history"]),
        "cost_components": aggregate["cost_components"],
        "regression": aggregate["regression"],
        "source_record_commit": "a32f6d1",
        "diagram_source": {
            "composition": "931ca81c-428b-42de-a1e5-7edbbbcc3e02",
            "panels": ["P2 · Turn pipeline", "P4 · Memory item lifecycle"],
            "treatment": "Print adaptations; original exported panels retained in diagrams/",
        },
    }
    (OUT / "statistics" / "document_measurements.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    manifest = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(OUT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Built", OUT / "Noesis_Project_Report.docx")
    print("Built", OUT / "Noesis_Research_Paper.docx")
    print("Report body pages:", (SOURCE / "report.md").read_text().count("<!-- PAGE -->") + 1)
    print("Paper source words:", len((SOURCE / "paper.md").read_text().split()))


if __name__ == "__main__":
    main()
