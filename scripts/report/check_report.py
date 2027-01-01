"""Checks on the assembled report (M8 P7). Reads report/M8_report.md; writes report/check_report_output.txt.

1. NUMBERS: every decimal number on a line that cites a CSV (`results/summary/*.csv`, `report/data/*.csv`,
   `report/*.csv`) must match a value of one of the cited CSVs to the digits shown (|v - x| <= half a unit in the
   last digit shown; the sign may differ, since tables report signed and absolute values). "same file" / "same
   source" / "same verdict file" on a line without a path re-uses the last path cited. Values are taken from
   numeric cells and from numbers written inside text cells (the verdict tables store values as text).
   A number followed by "%" is compared as a fraction. A number not found in the cited CSVs passes only if
   (a) the line also cites CLAUDE.md and the number appears there verbatim (record-sourced; counted), or
   (b) it equals a DERIVED value recomputed here from the cited CSV (means over seeds or replicates; see DERIVED).
   Scope, stated so it can be judged: decimals only (integers on these lines are counts, N, K, seeds or section
   numbers); section references (section 6.8, §3k, T29, 3.A.5) and numbers of the registered constants listed
   in REGISTERED are not data values. Lines without a CSV path are not checked (they cite CLAUDE.md or configs).
2. CITATIONS: every citation key ([@key] or `key` of the form name+year) exists in references.bib, and every
   .bib entry has status "verified" in report/references_verified.csv.
3. LINKS: every http(s) link gets one HEAD request (no retry, no loop). Status < 400 passes; 401/403/405/429
   are recorded as REFUSED (the server exists and refuses automated HEAD requests); anything else FAILS.
   Relative markdown links must exist on disk.
4. FIGURES: every embedded image exists.
5. EXPLORATORY: a sentence that states a verdict (PASS, FAIL, MET, STANDS, FALSIFIED, HOLDS, UNDEFINED,
   verdict) and carries a number that matches only an EXPLORATORY CSV (a `label` column containing
   "EXPLORATORY") must have the label in the sentence, its line, a parent bullet or its blockquote.
6. PRIORITY WORDS: sentences containing "novel", "new method" or "first" (excluding "first-order",
   "first version", "first author", "first launch/run/two", "first few/1-3 corrections" and similar
   non-priority uses listed in FIRST_OK) are listed for manual review. This check lists; it does not fail.
"""
import csv
import re
import sys
import time
import urllib.request
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "report"
MD = REP / "M8_report.md"

# Registered constants and design values (CLAUDE.md §3, configs/thresholds.yaml): not data values.
CLAUDE = (ROOT / "CLAUDE.md").read_text().replace("−", "-")


def _derived_m4c(path):
    import pandas as pd
    d = pd.read_csv(path)
    g = d.groupby(["variable", "rung", "profile"]).err_vs_exact_derivative.mean()
    return list(g.values) + list(g.groupby(["variable", "rung"]).agg(["min", "max"]).values.ravel())


def _derived_f5(path):
    import pandas as pd
    return list(pd.read_csv(path).groupby(["N", "variable"]).map_rel_diff.mean().values)


def _derived_cnn_cov(path):
    import pandas as pd
    d = pd.read_csv(path)
    s = d[d.posterior.str.startswith("mps_seed")]
    return [s.hpd68.mean() - 0.68, s.hpd95.mean() - 0.95]


def _derived_s5(path):
    import pandas as pd
    return list(pd.read_csv(path).groupby(["N", "n_forward"]).rel_err_vs_per_mode.mean().values)


# Derived values recomputed from the CSV itself (not typed in): seed means / replicate means used in the text.
DERIVED = {"m4c_ladder.csv": _derived_m4c, "m5fix_f5_raw_variable.csv": _derived_f5, "m5_norm_cnn_coverage_mps.csv": _derived_cnn_cov,
           "m4b_exact_control_S5.csv": _derived_s5}

REGISTERED = {"0.3", "0.25", "0.5", "0.05", "0.1", "0.03", "0.02", "0.01", "0.8", "0.4", "0.6", "0.9", "0.95", "0.68",
              "2.24", "0.798", "0.80", "0.4", "1.0", "2.0", "1.5", "0.0", "0.160", "0.210"}
PATH_RE = re.compile(r"(?:results/summary|report/data|report)/[A-Za-z0-9_\-\*\{\},\.]+?\.csv")
NUM_RE = re.compile(r"(?<![\w.§/\-])[−\-+]?\d+\.\d+(?![\w.]*\d\.\d)(?![\w])")
SECREF_RE = re.compile(r"(?:sections?|Section|Appendix|§|T|stage|Stage)\s*$")
VERDICT_RE = re.compile(r"\b(PASS(?:ES)?|FAIL(?:S)?|NOT MET|MET|STANDS|FALSIFIED|HOLDS|UNDEFINED|verdicts?)\b")
FIRST_OK = re.compile(r"first[- ](order|version|author|launch|run|two|three|10|phase|corrections?|few|step|publish|time|commit|"
                      r"check|full|iteration|1|stage|seal|opening|line|of)|first \d|(?:the|its|a) first (?:paper|correction|row|column)",
                      re.I)


def expand(p):
    if "{" in p:
        m = re.match(r"(.*)\{(.*)\}(.*)", p)
        return [x for alt in m.group(2).split(",") for x in expand(m.group(1) + alt + m.group(3))]
    return sorted(glob(str(ROOT / p))) if "*" in p else [str(ROOT / p)]


_cache = {}


def csv_values(path):
    if path in _cache:
        return _cache[path]
    vals, expl = [], False
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0] if rows else []
    li = header.index("label") if "label" in header else None
    for r in rows[1:]:
        if li is not None and li < len(r) and "EXPLORATORY" in r[li]:
            expl = True
        for c in r:
            c2 = c.replace("−", "-")
            try:
                vals.append(float(c2))
                continue
            except ValueError:
                pass
            for n in re.findall(r"[-+]?\d*\.\d+(?:e[-+]?\d+)?|[-+]?\d+(?:e[-+]?\d+)?", c2):
                try:
                    vals.append(float(n))
                except ValueError:
                    pass
    if "_diag_" in path or "m7b_s4_0_collapsed" in path:
        expl = True
    _cache[path] = (vals, expl)
    return _cache[path]


def matches(x_str, vals):
    x = float(x_str.replace("−", "-"))
    d = len(x_str.split(".")[1])
    tol = 0.5 * 10 ** (-d) + 1e-12
    return any(abs(abs(v) - abs(x)) <= tol for v in vals)


def sentences(line):
    return [s for s in re.split(r"(?<=[.;:])\s+(?=[A-Z(*\[])", line) if s.strip()]


def main():
    text = MD.read_text()
    lines = text.splitlines()
    out, fails = [], {}

    def log(s=""):
        out.append(s)

    # ---- 1. numbers ----
    n_checked, n_lines, bad, n_record = 0, 0, [], 0
    last_paths, in_code = [], False
    for i, ln in enumerate(lines, 1):
        if ln.startswith("```"):
            in_code = not in_code
        if in_code or ln.startswith("$$") or "\\tag{" in ln:
            continue
        paths = PATH_RE.findall(ln)
        if re.search(r"same (file|files|source|sources|verdict file)", ln):
            paths = paths + [p for p in last_paths if p not in paths]
        if not paths:
            continue
        files = [f for p in paths for f in expand(p) if Path(f).exists()]
        missing = [p for p in paths if not any(Path(f).exists() for f in expand(p))]
        for p in missing:
            bad.append((i, p, "cited CSV does not exist"))
        if not files:
            continue
        last_paths = paths
        vals = [v for f in files for v in csv_values(f)[0]]
        for f in files:
            if Path(f).name in DERIVED:
                vals = vals + DERIVED[Path(f).name](f)
        n_lines += 1
        clean = re.sub(r"`[^`]*`", " ", ln)
        for m in NUM_RE.finditer(clean):
            s = m.group(0).lstrip("+")
            pre = clean[max(0, m.start() - 12):m.start()]
            if SECREF_RE.search(pre) or s.lstrip("−-") in REGISTERED:
                continue
            n_checked += 1
            pct = clean[m.end():m.end() + 1] == "%" or bool(re.match(r"\s*[–\-]\s*\d+(?:\.\d+)?\s*%", clean[m.end():m.end() + 12]))
            ok = matches(s, vals) or (pct and matches(f"{float(s.replace('−', '-')) / 100:.{len(s.split('.')[1]) + 2}f}", vals))
            if not ok and "CLAUDE.md" in ln and re.search(r"(?<![\d.])" + re.escape(s.replace("−", "-").lstrip("-")) + r"(?![\d])", CLAUDE):
                n_record += 1
                continue
            if not ok:
                bad.append((i, s, ", ".join(Path(f).name for f in files)))
    fails["numbers"] = bad
    log(f"[1] NUMBERS: {n_checked} decimal numbers checked on {n_lines} lines that cite a CSV; {n_record} of them not in the "
        f"CSV but found verbatim in CLAUDE.md on a line that cites it (record-sourced); {len(bad)} mismatches")
    for i, s, f in bad:
        log(f"    line {i}: {s}  (cited: {f})")

    # ---- 2. citations ----
    bibkeys = set(re.findall(r"@\w+\{([^,]+),", (REP / "references.bib").read_text()))
    status = {r["key"]: r["status"] for r in csv.DictReader(open(REP / "references_verified.csv"))}
    cited = set(re.findall(r"\[@([a-z]+[0-9]{4}[a-z]*)\]", text)) | set(re.findall(r"`([a-z]+[0-9]{4}[a-z]*)`", text))
    c_bad = [f"cited key not in references.bib: {k}" for k in sorted(cited - bibkeys)]
    c_bad += [f".bib entry not verified: {k} ({status.get(k, 'no row')})" for k in sorted(bibkeys) if status.get(k) != "verified"]
    fails["citations"] = c_bad
    log(f"[2] CITATIONS: {len(cited)} distinct keys cited; {len(bibkeys)} .bib entries; {len(c_bad)} problems")
    for s in c_bad:
        log("    " + s)

    # ---- 3. links ----
    urls = sorted(set(u.rstrip(").,>") for u in re.findall(r"https?://[^\s)>\]`\"]+", text)))
    if "--no-links" in sys.argv:  # development only; the recorded output is from a full run
        urls = []
    l_fail, l_ref = [], []
    for u in urls:
        try:
            req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "report-linkcheck/1.0"})
            code = urllib.request.urlopen(req, timeout=10).status
        except urllib.error.HTTPError as e:
            code = e.code
        except Exception as e:  # DNS, timeout, TLS
            code = f"error: {type(e).__name__}"
        if isinstance(code, int) and code < 400:
            pass
        elif code in (401, 403, 405, 429):
            l_ref.append((u, code))
        else:
            l_fail.append((u, code))
        time.sleep(0.4)
    rel_bad = []
    for m in re.finditer(r"(?<!!)\[[^\]]*\]\((?!https?://|#)([^)\s]+)\)", text):
        if not (REP / m.group(1)).exists():
            rel_bad.append(m.group(1))
    fails["links"] = l_fail + [(p, "relative link missing") for p in rel_bad]
    log(f"[3] LINKS: {len(urls)} URLs, one HEAD each; {len(urls) - len(l_fail) - len(l_ref)} OK, {len(l_ref)} REFUSED "
        f"(recorded), {len(l_fail)} FAILED; relative links missing: {len(rel_bad)}")
    for u, c in l_ref:
        log(f"    REFUSED {c}: {u}")
    for u, c in l_fail:
        log(f"    FAILED {c}: {u}")
    for p in rel_bad:
        log(f"    MISSING relative link: {p}")

    # ---- 4. figures ----
    figs = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text)
    f_bad = [f for f in figs if not (REP / f).exists()]
    fails["figures"] = f_bad
    log(f"[4] FIGURES: {len(figs)} embedded; {len(f_bad)} missing")
    for f in f_bad:
        log("    missing: " + f)

    # ---- 5. EXPLORATORY numbers in verdict sentences ----
    e_bad, in_code, quote_lab, parents = [], False, False, []
    for i, ln in enumerate(lines, 1):
        if ln.startswith("```"):
            in_code = not in_code
        if in_code:
            continue
        if ln.startswith(">"):
            quote_lab = quote_lab or ("EXPLORATORY" in ln)
        else:
            quote_lab = False
        body = ln.lstrip("> ")
        ind = len(body) - len(body.lstrip())
        if body.strip().startswith(("- ", "* ")) or re.match(r"\s*\d+\.\s", body):
            parents = [(d, t) for d, t in parents if d < ind] + [(ind, body)]
        elif not body.strip():
            parents = []
        if ln.startswith("#"):
            parents = []
        ctx_lab = quote_lab or any("EXPLORATORY" in t for _, t in parents) or "EXPLORATORY" in ln
        paths = PATH_RE.findall(ln)
        if not paths:
            continue
        files = [f for p in paths for f in expand(p) if Path(f).exists()]
        ex = [f for f in files if csv_values(f)[1]]
        if not ex:
            continue
        conf_vals = [v for f in files if f not in ex for v in csv_values(f)[0]]
        ex_vals = [v for f in ex for v in csv_values(f)[0]]
        for s in sentences(re.sub(r"`[^`]*`", " ", body)):
            if not VERDICT_RE.search(s) or ctx_lab or "EXPLORATORY" in s:
                continue
            nums = [m.group(0) for m in NUM_RE.finditer(s) if m.group(0).lstrip("−-") not in REGISTERED]
            only_ex = [n for n in nums if matches(n, ex_vals) and not matches(n, conf_vals)]
            if only_ex:
                e_bad.append((i, s.strip()[:160], only_ex))
    fails["exploratory"] = e_bad
    log(f"[5] EXPLORATORY: {len(e_bad)} verdict sentences carry an EXPLORATORY-only number without the label")
    for i, s, n in e_bad:
        log(f"    line {i}: {n}: {s}")

    # ---- 6. priority words (manual review, not a failure) ----
    flags, in_code = [], False
    for i, ln in enumerate(lines, 1):
        if ln.startswith("```"):
            in_code = not in_code
        if in_code:
            continue
        for s in sentences(ln):
            if re.search(r"\bnovel", s, re.I) or re.search(r"\bnew method", s, re.I):
                flags.append((i, s.strip()))
            elif re.search(r"\bfirst\b", s, re.I):
                rest = FIRST_OK.sub("", s)
                if re.search(r"\bfirst\b", rest, re.I):
                    flags.append((i, s.strip()))
    log(f"[6] PRIORITY WORDS (manual review; not a failure): {len(flags)} sentences")
    for i, s in flags:
        log(f"    line {i}: {s[:220]}")

    ok = not any(fails[k] for k in ("numbers", "citations", "links", "figures", "exploratory"))
    log("")
    log("RESULT: " + ("ALL CHECKS PASS" if ok else "FAIL in: " + ", ".join(k for k in fails if fails[k])))
    res = "\n".join(out) + "\n"
    (REP / "check_report_output.txt").write_text(res)
    print(res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
