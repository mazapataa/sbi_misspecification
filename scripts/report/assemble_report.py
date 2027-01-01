"""Assemble report/M8_report.md from report/sections/*.md, report/references.bib and report/claims_table.md (M8 P7).

Order: 01 summary, 02 objectives, 03 theory, 04 methods, 05 notebooks, 06 results, 07 limitations, 08 viability,
09 open questions, references, appendix A (claims table), appendix B (reproducibility), appendix C (symbol table).

Transformations (the section files are not changed):
- figure paths `../figures/` -> `figures/` (the report lives in report/);
- the "## Symbol table" block of 03_theory.md moves to appendix C (a pointer stays in section 3);
- citation keys written as `key` (backticks) that exist in references.bib become pandoc citations [@key];
- headings of the claims table are demoted under appendix A.

Optionally renders HTML and PDF with pandoc (--citeproc, --mathjax for HTML; a LaTeX engine for PDF) if pandoc is on PATH.
"""
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "report"
SEC = REP / "sections"
ORDER = ["01_summary", "02_objectives", "03_theory", "04_methods", "05_notebooks", "06_results", "07_limitations",
         "08_viability", "09_open_questions"]
KEY_RE = re.compile(r"`([a-z]+[0-9]{4}[a-z]*)`")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def bib_entries():
    txt = (REP / "references.bib").read_text()
    out = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", txt, re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        f = {k.lower(): v.strip() for k, v in re.findall(r"(\w+)\s*=\s*\{(.*)\},?\s*$", body, re.M)}
        out.append((key, kind, f))
    return out


def clean(s):
    return s.replace("{", "").replace("}", "").replace("\\&", "&")


def references_md(entries):
    lines = ["# References", "",
             "Generated from `report/references.bib`, which holds only the rows of `report/references_verified.csv` with status "
             "*verified*. The read status of each reference is in that CSV. Pandoc renders use `--citeproc` with the .bib.", ""]
    for key, kind, f in sorted(entries, key=lambda e: e[0]):
        au = clean(f.get("author", "")).replace(" and ", "; ")
        venue = clean(f.get("journal", f.get("booktitle", f.get("publisher", f.get("eprinttype", "")))))
        ident = f"doi:{f['doi']}" if "doi" in f else (f"arXiv:{f['eprint']}" if "eprint" in f else "")
        url = f.get("url", "")
        parts = [f"**{key}**.", f"{au} ({f.get('year', '')}).", f"*{clean(f.get('title', ''))}*."]
        if venue:
            parts.append(venue + ".")
        if ident:
            parts.append(ident + ".")
        if url:
            parts.append(f"<{url}>")
        lines.append("- " + " ".join(parts))
    return "\n".join(lines) + "\n"


def appendix_b():
    tags = git("tag", "-l", "-n1")
    head = git("rev-parse", "--short", "HEAD")
    return f"""# Appendix B. Reproducibility

**Repository state.** Branch `m8`, assembled at HEAD `{head}` on {date.today().isoformat()}. `src/`, `configs/` and `tests/` are identical to `main` (`2b81d86`).

**Tags** (`git tag -l -n1`; the branch `m7b` and the tag `m7b` share a name, so write `refs/tags/m7b`, section 7.2, I-9):

```
{tags}
```

**Environment** (CLAUDE.md §7).
- Conda env `msbi` (`~/miniforge3/envs/msbi`, Python 3.14.11), with the 138 pins of `requirements-lock-macos-arm64.txt` and `pip install -e .`. To recreate it: `conda env create -f environment.yml`, then `pip install -r requirements-lock-macos-arm64.txt` and `pip install -e .`.
- The project `.venv` (Python 3.14.6, the same lock) also works.
- The Jupyter kernel `msbi` runs the conda env.
- Machine: Apple M5, 10 cores, 16 GB. CNN stage on MPS (section 4.7).

**Tests.** `pytest -q`, 390 passed (section 4.7).

**Report figures F1–F8** (`report/figures/`; numbers in the captions are read from the CSVs):

```
# F4 data from the NPE run directories (needs results/wp2npe2, not committed):
python scripts/report/export_f4_data.py          # writes report/data/F4_coverage_curves.csv (sha256 of each source in its header)
# all eight figures and their caption files, from committed CSVs and report/data only:
python scripts/report/make_figures.py
```

**Notebooks** (load-only or light; each under about 2 minutes, section 5):

```
jupyter nbconvert --execute --to notebook --ExecutePreprocessor.kernel_name=msbi \\
    --output /tmp/<name>.ipynb notebooks/<name>.ipynb
```

**Report tables and checks.**

```
python scripts/report/make_p0_tables.py          # claims table, inventory tables (P0)
python scripts/report/verify_refs.py             # references_verified.csv and references.bib (Crossref / arXiv)
python scripts/report/assemble_report.py         # this file (and pandoc renders if pandoc is installed)
python scripts/report/check_report.py            # numbers vs CSVs, citations, links, figures, EXPLORATORY labels, priority words
```

**Confirmatory records** (not re-run for the report): M7 Part B verdicts by `scripts/m7_partB_verdicts.py` (`results/summary/m7_partB_verdicts_dev_heldout.csv`); M7b by `scripts/run_m7b_heldout.py` phases 1 and 2 (`results/summary/m7b_heldout_phase1.csv`, `results/summary/m7b_heldout_phase2_claims.csv`). Their inputs need the `results/` run directories, which are not committed.
"""


def main():
    entries = bib_entries()
    keys = {k for k, _, _ in entries}
    parts, symbol = [], ""
    for name in ORDER:
        t = (SEC / f"{name}.md").read_text()
        if name == "03_theory":
            i = t.index("## Symbol table")
            symbol = t[i:].replace("## Symbol table", "# Appendix C. Symbol table", 1)
            t = t[:i] + "## Symbol table\n\nMoved to Appendix C.\n"
        t = t.replace("](../figures/", "](figures/")
        t = KEY_RE.sub(lambda m: f"[@{m.group(1)}]" if m.group(1) in keys else m.group(0), t)
        parts.append(t.strip() + "\n")
    claims = (REP / "claims_table.md").read_text()
    claims = re.sub(r"^# .*$", "# Appendix A. Claims table", claims, count=1, flags=re.M)
    head = git("rev-parse", "--short", "HEAD")
    front = f"""---
title: "Detectable and absorbed misspecification in amortized SBI: toy-model phase (M8 report)"
date: "{date.today().isoformat()}"
bibliography: references.bib
link-citations: true
---

*Assembled by `scripts/report/assemble_report.py` from `report/sections/` at branch `m8`, HEAD `{head}`. Labels: SOURCED / INFERRED / SPECULATIVE (CLAUDE.md §5); held-out verdicts are final; post hoc results are EXPLORATORY.*
"""
    md = "\n\n".join([front] + parts + [references_md(entries), claims.strip() + "\n", appendix_b(), symbol.strip() + "\n"])
    out = REP / "M8_report.md"
    out.write_text(md)
    print(f"wrote {out.relative_to(ROOT)} ({len(md.splitlines())} lines)")
    if shutil.which("pandoc") is None:
        print("pandoc not installed: HTML and PDF renders skipped")
        return
    subprocess.run(["pandoc", "M8_report.md", "-s", "--citeproc", "--mathjax", "-o", "M8_report.html"], cwd=REP, check=True)
    eng = next((e for e in ("xelatex", "lualatex", "pdflatex") if shutil.which(e)), None)
    if eng:
        subprocess.run(["pandoc", "M8_report.md", "-s", "--citeproc", f"--pdf-engine={eng}", "-o", "M8_report.pdf"], cwd=REP, check=True)
    else:
        print("no LaTeX engine: PDF skipped")


if __name__ == "__main__":
    main()
