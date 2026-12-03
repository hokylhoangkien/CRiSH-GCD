# Paper sources

`report.tex` is the main document. It uses the unmodified official Springer
LNCS class. `figures/pipeline.tex` is the editable vector diagram. Six tables and the
separate diagnostic curves are generated from the records in `evidence/`;
the diagnostic curves are not included in the report PDF.
`figures/selex_overview.png` is reproduced unchanged from the official SelEx
repository, with caption attribution, provenance in `evidence/` and its MIT
notice in `figures/SelEx-MIT.txt`.

From the repository root:

```sh
python3 -m venv .venv-report
.venv-report/bin/pip install -r btl-dl/report/requirements.txt
.venv-report/bin/python btl-dl/report/prepare_supplement.py --from-evidence
.venv-report/bin/python btl-dl/report/prepare_paper_tables.py
.venv-report/bin/python btl-dl/report/build_report.py --compiler /path/to/tectonic
.venv-report/bin/python btl-dl/report/package_report.py
```

The last command creates `report-source.zip` for Overleaf. Select `report.tex`
and pdfLaTeX. The [GitHub release](https://github.com/hokylhoangkien/CRiSH-GCD/releases/latest)
also provides the PDF and Overleaf bundle. Each compiler invocation has a
240-second limit. No training is run when rebuilding the report.

The included small records suffice to regenerate the supplemental tables and
curves. To recheck the original archives, place the original three in `btl-dl/`
and run `prepare_evidence.py`; use `prepare_supplement.py --archive-dir PATH`
for the four additional archives. Large input archives are not tracked.

Comparison rows distinguish source-reported baselines from observed runs.
The main summaries and training-completion check are retained separately;
exact run identities and reporting rules are in the evidence files and paper.
