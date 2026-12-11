#!/usr/bin/env python3
"""Verify the delivered DOCX/PDF pairs and write a machine-readable QA receipt."""

from __future__ import annotations

import hashlib
import json
from zipfile import ZipFile

import pymupdf
from build_documents import AUTHORS, OUT, TITLE, records
from docx import Document
from docx.oxml.ns import qn


def verify_pdf(path, expected_pages):
    doc = pymupdf.open(path)
    assert len(doc) == expected_pages, (path.name, len(doc), expected_pages)
    full_text = "\n".join(page.get_text() for page in doc)
    assert "DephGraph" not in full_text
    assert "\ufffd" not in full_text
    assert all(name in full_text for name, _ in AUTHORS)
    assert "Prof. Savitri Kulkarni" in full_text
    assert all(len(p.get_text().split()) > 40 for p in doc), "Empty/near-empty page"
    issues = []
    overlaps = []
    for number, page in enumerate(doc, 1):
        spans = []
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    if not span["text"].strip():
                        continue
                    rect = pymupdf.Rect(span["bbox"])
                    if (
                        rect.x0 < -0.5
                        or rect.y0 < -0.5
                        or rect.x1 > page.rect.width + 0.5
                        or rect.y1 > page.rect.height + 0.5
                    ):
                        issues.append((number, span["text"], list(rect)))
                    spans.append((rect, span["text"]))
        # Text touching its inline image would indicate wrapping/placement damage.
        image_rects = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
        for rect, text in spans:
            for image in image_rects:
                hit = rect & image
                if not hit.is_empty and hit.width > 1 and hit.height > 1:
                    overlaps.append((number, "text/image", text))
        for i, (rect, text) in enumerate(spans):
            for other, other_text in spans[i + 1 :]:
                hit = rect & other
                if not hit.is_empty and hit.width > 2 and hit.height > 2:
                    # Small accents/superscripts can share typography bounds.
                    fraction = hit.get_area() / min(rect.get_area(), other.get_area())
                    if fraction > 0.20:
                        overlaps.append((number, "text/text", text, other_text))
    assert not issues, issues
    assert not overlaps, overlaps[:20]
    return doc, full_text


def verify_docx(path, figures):
    doc = Document(path)
    assert doc.core_properties.title == TITLE
    assert len(doc.inline_shapes) == figures
    with ZipFile(path) as z:
        xml = z.read("word/document.xml").decode()
        assert "<wp:anchor" not in xml, "Unexpected floating content"
        assert "DephGraph" not in xml
        assert "TO DO" not in xml and "TODO" not in xml
    assert all(
        p.style.font.name == "Liberation Serif"
        for p in doc.paragraphs
        if p.style.name in {"Normal", "Heading 1", "Heading 2"}
    )
    for table in doc.tables[1:]:
        for row in table.rows:
            # Author blocks do not require row-level page-split constraints.
            if len(table.rows) > 1:
                assert row._tr.get_or_add_trPr().find(qn("w:cantSplit")) is not None
    return {
        "inline_figures": len(doc.inline_shapes),
        "floating_figures": 0,
        "tables_including_author_or_certificate_blocks": len(doc.tables),
    }


def main():
    records()  # Fresh checks of the underlying measurements and task pairing.
    report, report_text = verify_pdf(OUT / "Noesis_Project_Report.pdf", 25)
    paper, paper_text = verify_pdf(OUT / "Noesis_Research_Paper.pdf", 6)
    # Every report page reference is checked against the PDF's physical page.
    expected = {
        7: "1. Introduction",
        8: "2. Background and Related Work",
        10: "3. Software Requirement Specification",
        11: "Figure 4.1:",
        12: "Figure 4.2:",
        13: "5. Controller Design",
        15: "6. Implementation",
        17: "7. Experimental Methodology",
        18: "Figure 8.1:",
        19: "Figure 8.2:",
        20: "Figure 8.3:",
        22: "9. Deployment, Verification and Reproducibility",
        23: "10. Conclusion and Future Work",
        24: "11. References",
        25: "Appendix A.",
    }
    for physical_page, label in expected.items():
        assert label in report[physical_page - 1].get_text(), (physical_page, label)
    report_tables = {
        9: "Table 2.1:",
        10: "Table 3.1:",
        13: "Table 5.1:",
        17: "Table 7.1:",
        18: "Table 8.1:",
        22: "Table 9.1:",
        25: "Table A.1:",
    }
    for page, label in report_tables.items():
        assert label in report[page - 1].get_text(), (page, label)
    # Footer numbering restarts at body page 1, with preliminary pages i–iv.
    for physical in range(7, 26):
        page = report[physical - 1]
        footer = page.get_text(
            clip=pymupdf.Rect(0, page.rect.height - 40, page.rect.width, page.rect.height)
        ).strip()
        assert footer == str(physical - 6), (physical, footer)
    for physical, roman in zip(range(3, 7), ("i", "ii", "iii", "iv"), strict=True):
        page = report[physical - 1]
        footer = page.get_text(
            clip=pymupdf.Rect(0, page.rect.height - 40, page.rect.width, page.rect.height)
        ).strip()
        assert footer == roman, (physical, footer)
    for n in range(1, 5):
        assert f"Fig. {n}." in paper_text
    for text in (report_text, paper_text):
        assert "73.3%" in text
        assert "91.1%" in text
        assert "a32f6d1" in text
        assert "47,772.3" in text
        assert "normalized" in text
    assert "AI253IA" in report_text
    for _, usn in AUTHORS:
        assert usn in report_text and usn in paper_text
    receipt = {
        "report": {
            "pages": 25,
            "contents_and_lists": "verified",
            **verify_docx(OUT / "Noesis_Project_Report.docx", 5),
        },
        "paper": {
            "pages": 6,
            "numbered_figures": 4,
            **verify_docx(OUT / "Noesis_Research_Paper.docx", 4),
        },
        "out_of_page_text": 0,
        "detected_text_image_or_text_text_collisions": 0,
        "source_measurements": "verified from 135 local JSONL records",
        "visual_review": "Contact sheets of all pages and full-size figure/author/result pages",
        "renderer": "LibreOffice 25.8.7.3",
        "diagram_sources": ["Clearly P2", "Clearly P4"],
    }
    (OUT / "qa" / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    manifest = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest[str(p.relative_to(OUT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
