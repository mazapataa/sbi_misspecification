"""Convert the Markdown report sections (report/sections/*.md, the content source) to LaTeX files in report/latex/sections/
(M8 P7-LaTeX; pandoc is not installed on this machine, so the conversion is done by this script).

Rules (the brief's conversion rules):
- headings -> \\section* / \\subsection* / \\subsubsection* keeping the report's own numbers, with \\label{sec:<number>}
  and table-of-contents entries; "section 6.8"-style mentions become \\hyperref links when the label exists;
- citation keys written as `key` (the 49 verified .bib entries) -> \\textcite{key} outside parentheses,
  \\cite{key} (author-year without brackets) inside parentheses, so no nested brackets appear;
- [UNVERIFIED: ...] -> \\unverified{...}; the words SOURCED / INFERRED / SPECULATIVE / EXPLORATORY -> label macros;
- inline math $...$ is kept; $$...$$ -> equation (numbered by its own \\tag{Tn}, with \\label{eq:Tn}) or equation*;
  long equations whose parts are separated by \\qquad are set as gathered rows;
- other inline code -> \\pathx{...} (typewriter, breakable, underscores escaped);
- images -> figure environments (first occurrence; caption from report/figures/<name>.txt, first sentence as the short
  caption, \\label{fig:<Fn>}); later occurrences of the same figure -> a \\cref pointer;
- pipe tables -> longtable with booktabs rules; block quotes -> the expbox environment; code fences -> Verbatim.
The Markdown files are not changed.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "report"
SEC = REP / "sections"
OUT = REP / "latex" / "sections"
ORDER = ["01_summary", "02_objectives", "03_theory", "04_methods", "05_notebooks", "06_results", "07_limitations",
         "08_viability", "09_open_questions"]
BIBKEYS = set(re.findall(r"@\w+\{([^,]+),", (REP / "references.bib").read_text()))
LABELS = {"SOURCED": "sourced", "INFERRED": "inferred", "SPECULATIVE": "speculative", "EXPLORATORY": "exploratory"}
SEEN_FIGS = set()
STORE = []
SEC_LABELS = set()
EQ_LABELS = set()
CURRENT = {"name": ""}


# ---------------------------------------------------------------- inline
def esc(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def pathx(s):
    e = esc(s).replace("/", "/\\allowbreak{}").replace(r"\_", r"\_\allowbreak{}").replace(",", ",\\allowbreak{}")
    e = re.sub(r"\.(?=[A-Za-z])", lambda m: ".\\allowbreak{}", e)                      # module.function
    e = re.sub(r"[0-9a-f]{16,}", lambda m: "\\allowbreak{}".join(m.group(0)[i:i + 8] for i in range(0, len(m.group(0)), 8)), e)  # hashes
    return r"\pathx{" + e + "}"


def paren_depth(s, pos):
    d = 0
    for c in s[:pos]:
        if c == "(":
            d += 1
        elif c == ")":
            d = max(0, d - 1)
    return d


def inline(s):
    """Convert one Markdown inline string to LaTeX (placeholders share one store across recursive calls)."""
    store = STORE

    def keep(x):
        store.append(x)
        return f"\x00{len(store) - 1}\x00"

    # literal escaped characters
    s = s.replace(r"\*", keep("*")).replace(r"\|", keep("|")).replace(r"\_", keep(r"\_"))
    # inline math
    s = re.sub(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$", lambda m: keep("$" + m.group(1) + "$"), s)
    # inline code: citation keys, paths, other code
    def code(m):
        c = m.group(1)
        if c in BIBKEYS:
            return keep((r"\cite{" if paren_depth(s, m.start()) > 0 else r"\textcite{") + c + "}")
        return keep(pathx(c))
    s = re.sub(r"`([^`]+)`", code, s)
    # links
    s = re.sub(r"<(https?://[^>\s]+)>", lambda m: keep(r"\url{" + m.group(1) + "}"), s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", lambda m: keep(r"\href{" + m.group(2) + "}{" + inline(m.group(1)) + "}"), s)
    s = re.sub(r"(?<![<(\w])(https?://[^\s)>\]]+)", lambda m: keep(r"\url{" + m.group(1) + "}"), s)
    # section cross-references (only where the label exists and the reference is not to CLAUDE.md/PLAN/proposal)
    def secref(m):
        num = m.group(2).rstrip(".")
        before = s[max(0, m.start() - 24):m.start()]
        if f"sec:{num}" in SEC_LABELS and not re.search(r"\.md|PLAN|proposal|CLAUDE", before):
            return m.group(1) + keep(r"\hyperref[sec:" + num + "]{" + num + "}") + m.group(2)[len(num):]
        return m.group(0)
    s = re.sub(r"((?:[Ss]ections?|Appendix|§)\s?)(\d+(?:\.(?:\d+|[A-Z]))+\.?)", secref, s)
    s = re.sub(r"((?:[Ss]ections?)\s)(\d+)(?=[\s,;).])", secref, s)
    # equation references: "(T12", "T12)" in theory, or "section 3.7, T29" elsewhere
    def eqref(m):
        tag = next(g for g in m.groups() if g)
        lab = "eq:" + tag
        return keep(r"\hyperref[" + lab + "]{" + tag + "}") if lab in EQ_LABELS else m.group(0)
    if CURRENT["name"] == "03_theory":
        s = re.sub(r"(?<=\()(T\d{1,2})\b|\b(T\d{1,2})(?=\))", eqref, s)
    else:
        s = re.sub(r"(?<=\d, )(T\d{1,2})\b(?=\))", eqref, s)
    # UNVERIFIED marks (content converted recursively)
    s = re.sub(r"\[UNVERIFIED(?::\s*([^\]]*))?\]", lambda m: keep(r"\unverified{" + inline(m.group(1) or "") + "}"), s)
    # escape the rest, then emphasis
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?:(?<=^)|(?<=[\s(\[/]))\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\\emph{\1}", s)
    # label words
    s = re.sub(r"\b(SOURCED|INFERRED|SPECULATIVE|EXPLORATORY)\b", lambda m: "\\" + LABELS[m.group(1)] + "{}", s)
    # restore stored pieces (nested stores resolve recursively)
    while "\x00" in s:
        s = re.sub(r"\x00(\d+)\x00", lambda m: store[int(m.group(1))], s)
    return s


# ---------------------------------------------------------------- blocks
def figure_block(fig, path):
    name = Path(path).stem
    if fig in SEEN_FIGS:
        return rf"\noindent(Figure: see \cref{{fig:{fig}}}.)" + "\n"
    SEEN_FIGS.add(fig)
    txt = (REP / "figures" / f"{name}.txt").read_text().strip()
    body = " ".join(txt.split())
    first = re.split(r"(?<=[.])\s", body, maxsplit=1)[0]
    return ("\\begin{figure}[htbp]\n\\centering\n"
            f"\\includegraphics[width=\\linewidth,height=0.42\\textheight,keepaspectratio]{{../figures/{name}.png}}\n"
            f"\\caption[{inline(first)}]{{{inline(body)}}}\n\\label{{fig:{fig}}}\n\\end{{figure}}\n")


def equation_block(content):
    content = content.strip()
    m = re.search(r"\\tag\{([^}]*)\}", content)
    tag = m.group(1) if m else None
    if m:
        content = (content[:m.start()] + content[m.end():]).strip()
    parts = re.split(r",?\s*\\qquad\s*", content) if len(content) > 95 else [content]
    if len(parts) > 1:
        body = "\\begin{gathered}\n" + " \\\\\n".join(p.strip().rstrip(",") + ("," if i < len(parts) - 1 else "")
                                                     for i, p in enumerate(parts)) + "\n\\end{gathered}"
    else:
        body = content
    if tag:
        lab = "eq:" + tag
        return f"\\begin{{equation}}\n{body}\n\\tag{{{tag}}}\\label{{{lab}}}\n\\end{{equation}}\n"
    return f"\\begin{{equation*}}\n{body}\n\\end{{equation*}}\n"


def split_row(line):
    line = line.strip().strip("|")
    cells, cur, i = [], "", 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += "\\|"
            i += 2
            continue
        if line[i] == "|":
            cells.append(cur.strip())
            cur = ""
        else:
            cur += line[i]
        i += 1
    cells.append(cur.strip())
    return cells


def table_block(rows):
    header = split_row(rows[0])
    body = [split_row(r) for r in rows[2:]]
    n = len(header)
    lens = [max([len(header[j])] + [len(r[j]) if j < len(r) else 0 for r in body]) for j in range(n)]
    w = [max(min(L, 90), 6) ** 0.6 for L in lens]
    tot = sum(w)
    avail = 1.0 - 0.02 * n
    spec = "".join(rf">{{\raggedright\arraybackslash}}p{{{avail * x / tot:.3f}\linewidth}}" for x in w)
    size = "\\footnotesize" if n >= 5 else "\\small"
    out = [f"{{{size}\\setlength{{\\tabcolsep}}{{3pt}}", f"\\begin{{longtable}}{{{spec}}}", "\\toprule",
           " & ".join(r"\textbf{" + inline(h) + "}" for h in header) + r" \\", "\\midrule", "\\endhead"]
    for r in body:
        r = (r + [""] * n)[:n]
        out.append(" & ".join(inline(c) for c in r) + r" \\")
    out += ["\\bottomrule", "\\end{longtable}}", ""]
    return "\n".join(out)


LIST_RE = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def list_block(lines):
    """Nested itemize/enumerate from list lines (with continuation lines)."""
    out, stack = [], []  # stack of (indent, env)
    items = []  # (indent, marker, text)
    for ln in lines:
        m = LIST_RE.match(ln)
        if m:
            items.append([len(m.group(1)), m.group(2), [m.group(3)]])
        elif items:
            items[-1][2].append(ln.strip())
    for ind, mk, txt in items:
        env = "enumerate" if mk[0].isdigit() else "itemize"
        while stack and stack[-1][0] > ind:
            out.append(f"\\end{{{stack.pop()[1]}}}")
        if not stack or stack[-1][0] < ind:
            out.append(f"\\begin{{{env}}}")
            stack.append((ind, env))
        out.append("\\item " + render_item(txt))
    while stack:
        out.append(f"\\end{{{stack.pop()[1]}}}")
    return "\n".join(out) + "\n"


def render_item(parts):
    """An item's text; a continuation line holding an image becomes a figure after the text."""
    text, extra = [], []
    for p in parts:
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)$", p)
        if m:
            extra.append(figure_block(m.group(1), m.group(2)))
        elif p:
            text.append(p)
    return inline(" ".join(text)) + ("\n" + "".join(extra) if extra else "")


def heading(level, title):
    m = re.match(r"(?:Appendix\s+)?(\d+(?:\.(?:\d+|[A-Z]))*)\.?\s", title + " ")
    num = m.group(1) if m else None
    cmd = {1: "section", 2: "subsection", 3: "subsubsection"}.get(level, "paragraph")
    t = inline(title)
    s = f"\\{cmd}*{{{t}}}"
    if level <= 2:
        s += f"\\addcontentsline{{toc}}{{{cmd}}}{{{t}}}"
    if num and f"sec:{num}" not in SEC_LABELS_EMITTED:
        SEC_LABELS_EMITTED.add(f"sec:{num}")
        s += f"\\label{{sec:{num}}}"
    return s + "\n"


SEC_LABELS_EMITTED = set()


def convert(md, drop_h1=False):
    lines = md.splitlines()
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        if not st:
            i += 1
            continue
        if st.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out.append("\\begin{Verbatim}[fontsize=\\footnotesize,breaklines=true,breakanywhere=true]\n"
                       + "\n".join(lines[i + 1:j]) + "\n\\end{Verbatim}\n")
            i = j + 1
            continue
        if st.startswith("$$"):
            if st.endswith("$$") and len(st) > 4:
                out.append(equation_block(st[2:-2]))
                i += 1
                continue
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("$$"):
                j += 1
            out.append(equation_block("\n".join(lines[i + 1:j])))
            i = j + 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            if not (drop_h1 and len(m.group(1)) == 1):
                out.append(heading(len(m.group(1)), m.group(2)))
            i += 1
            continue
        if st == "---":
            out.append("\\medskip\\noindent\\rule{\\linewidth}{0.3pt}\\medskip\n")
            i += 1
            continue
        if st.startswith(">"):
            j = i
            block = []
            while j < len(lines) and lines[j].strip().startswith(">"):
                block.append(re.sub(r"^\s*>\s?", "", lines[j]))
                j += 1
            out.append("\\begin{expbox}\n" + convert("\n".join(block)) + "\\end{expbox}\n")
            i = j
            continue
        if st.startswith("|"):
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            out.append(table_block([l.strip() for l in lines[i:j]]))
            i = j
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", st)
        if m:
            out.append(figure_block(m.group(1), m.group(2)))
            i += 1
            continue
        if LIST_RE.match(ln):
            j = i
            block = []
            while j < len(lines):
                l = lines[j]
                if LIST_RE.match(l) or (l.startswith(" ") and l.strip()):
                    block.append(l)
                    j += 1
                elif not l.strip() and j + 1 < len(lines) and (LIST_RE.match(lines[j + 1]) or lines[j + 1].startswith("  ")):
                    j += 1
                else:
                    break
            out.append(list_block(block))
            i = j
            continue
        j = i
        para = []
        while j < len(lines) and lines[j].strip() and not re.match(r"^(#{1,4}\s|\||>|```|\$\$|!\[)", lines[j].strip()) \
                and not LIST_RE.match(lines[j]):
            para.append(lines[j].strip())
            j += 1
        out.append(inline(" ".join(para)) + "\n")
        i = j
    return "\n".join(out)


def collect_labels(texts):
    for t in texts:
        for m in re.finditer(r"^#{1,4}\s+(?:Appendix\s+)?(\d+(?:\.(?:\d+|[A-Z]))*)\.?\s", t, re.M):
            SEC_LABELS.add("sec:" + m.group(1))
        for m in re.finditer(r"\\tag\{([^}]*)\}", t):
            EQ_LABELS.add("eq:" + m.group(1))


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from assemble_report import appendix_b
    OUT.mkdir(parents=True, exist_ok=True)
    texts = {n: (SEC / f"{n}.md").read_text() for n in ORDER}
    i = texts["03_theory"].index("## Symbol table")
    symbol = texts["03_theory"][i:]
    texts["03_theory"] = texts["03_theory"][:i] + "## Symbol table\n\nMoved to Appendix C.\n"
    collect_labels(texts.values())
    hdr = "% Generated by scripts/report/md_to_latex.py from report/sections/{}.md; edit the Markdown, then regenerate.\n"
    for n in ORDER:
        CURRENT["name"] = n
        tex = convert(texts[n], drop_h1=(n == "01_summary"))
        (OUT / f"{n}.tex").write_text(hdr.format(n) + tex)
        print("wrote", (OUT / f"{n}.tex").relative_to(ROOT))
    CURRENT["name"] = "appB"
    b = appendix_b().replace("# Appendix B. Reproducibility", "# Appendix B. Reproducibility", 1)
    (OUT / "appB_reproducibility.tex").write_text("% Generated by scripts/report/md_to_latex.py (assemble_report.appendix_b).\n" + convert(b))
    CURRENT["name"] = "appC"
    c = symbol.replace("## Symbol table", "# Appendix C. Symbol table", 1)
    (OUT / "appC_symbols.tex").write_text("% Generated by scripts/report/md_to_latex.py (symbol table of 03_theory.md).\n" + convert(c))
    print("wrote appendices B and C")


if __name__ == "__main__":
    main()
