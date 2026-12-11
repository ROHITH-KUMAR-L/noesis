# Noesis submission documents

The editable prose and document generator are kept here. Generated submissions
are in `publication_artifacts/` at the repository root:

- `Noesis_Project_Report.docx` and its PDF proof: **25 pages inclusive**.
- `Noesis_Research_Paper.docx` and its PDF proof: **6 pages**.

The references are formatting examples only. The report uses A4, 12 pt
Liberation Serif, chapter headings, Roman-numbered preliminary pages, a contents
page, and lists of figures and tables. The paper uses US Letter, 10 pt
Liberation Serif, a full-width author block and two body columns.

Only Clearly P2 and P4 are architecture sources. The `figures/` outputs contain
print-readable adaptations and measured charts. Original Clearly exports are
retained in `diagrams/`; numeric summaries are in `statistics/`. No illustrative
performance graph is included.

## Build

Use the existing `myenv` interpreter, with these document-only dependencies:
`python-docx`, `matplotlib`, `numpy`, `Pillow`, and `PyMuPDF` for verification.
They are not dependencies of the Noesis application.

```bash
~/.venvs/myenv/bin/python docs/publication/build_documents.py
soffice --headless --convert-to pdf --outdir publication_artifacts \
  publication_artifacts/Noesis_Project_Report.docx \
  publication_artifacts/Noesis_Research_Paper.docx
~/.venvs/myenv/bin/python docs/publication/verify_documents.py
```

The build requires the existing three `results_from_vm/preliminary_*_valid15`
record collections and `comparison_artifacts/detailed15/detailed_stats.json`.
It does **not** run inference, retrain, download benchmark assets, or run the
final test split.

A document renderer was run from a temporary, extracted official LibreOffice
25.8.7 distribution; no administrator installation or system configuration was
required. Page counts refer to its PDF proofs. A different Word renderer may
reflow text: after substantive edits, regenerate PDFs and recheck the report's
static contents and figure/table page references.

The certificate leaves actual signatures and endorsement to the authorized
signatories. Academic year and semester are omitted because they were not
confirmed for this submission. The source reference's unrelated DBMS course,
authors and results are not copied.

## Evidence

The article is a preliminary validation/system study. It reports 73.3% completion
for all three arms, equal token/cost totals and zero executed edits. It does not
claim a measured efficiency improvement. There are 15 distinct tasks, not 45
independent tasks or three independent training seeds. Cost is simulated in
normalized units under an illustrative profile, not USD.

The ratio of aggregate cached to prompt tokens is 91.1%. It is deliberately
distinguished from an average of per-call or per-episode cache fractions.

Bibliographic titles, authors and venues were checked against the linked arXiv
records and official Qwen model card. The scripts check main measurements
against the retained local aggregate.
