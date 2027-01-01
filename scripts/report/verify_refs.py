"""M8 P1: verify reference candidates against Crossref (DOIs) and the arXiv API (arXiv IDs).

One request per identifier, at least one second apart; only api.crossref.org and export.arxiv.org are contacted; no PDFs.
Raw responses are cached (--cache, default in the system temp dir) so a rerun does not repeat requests.
Writes report/references_verified.csv and report/references.bib (verified rows only).

Usage: python scripts/report/verify_refs.py [--cache DIR] [--timeout 20]
"""
import argparse
import csv
import json
import re
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "report"
UA = "refcheck/0.1 (generic research client)"

# key, id type, identifier, claimed first-author surname, claimed year, claimed title (or ""), source, read status, report section
C = [
    # reference/proposal.md reference list (and READING_LIST.md where present)
    ("akhmetzhanova2025", "doi", "10.1088/2632-2153/ae107d", "Akhmetzhanova", 2025, "", "proposal; READING_LIST", "read in full", "Related work (detection)"),
    ("amara2008", "doi", "10.1111/j.1365-2966.2008.13880.x", "Amara", 2008, "Systematic bias in cosmic shear: extending the Fisher matrix", "proposal; READING_LIST", "abstract only", "WP2 note (Fisher bias baseline)"),
    ("anaumontel2024", "arxiv", "2412.15100", "Anau Montel", 2024, "", "proposal", "", "Related work (detection)"),
    ("bayer2025", "doi", "10.3847/1538-4357/adef4e", "Bayer", 2025, "", "proposal; READING_LIST", "read in full", "Introduction (cosmology motivation)"),
    ("bissiri2016", "doi", "10.1111/rssb.12158", "Bissiri", 2016, "", "proposal", "", "Related work (robust methods)"),
    ("coles1991", "doi", "10.1093/mnras/248.1.1", "Coles", 1991, "", "proposal; READING_LIST", "abstract only", "Methods (lognormal testbed)"),
    ("cranmer2020", "doi", "10.1073/pnas.1912789117", "Cranmer", 2020, "The frontier of simulation-based inference", "proposal; READING_LIST", "abstract only", "Introduction"),
    ("diao2025", "doi", "10.1088/1475-7516/2025/08/004", "Diao", 2025, "", "proposal", "", "Related work (detection)"),
    ("doux2021", "doi", "10.1093/mnras/stab526", "Doux", 2021, "", "proposal", "", "WP3 note (predictive checks)"),
    ("elsemuller2025", "arxiv", "2502.04949", "Elsemüller", 2025, "", "proposal; READING_LIST", "read in full", "Related work (domain adaptation)"),
    ("evans2006", "doi", "10.1214/06-BA129", "Evans", 2006, "Checking for prior-data conflict", "proposal; READING_LIST", "abstract only", "WP3 note (prior-data conflict)"),
    ("fang2022", "arxiv", "2210.14707", "Fang", 2022, "", "proposal", "", "Related work (OOD detection limits)"),
    ("frazier2020", "doi", "10.1111/rssb.12356", "Frazier", 2020, "Model misspecification in approximate Bayesian computation: consequences and diagnostics", "proposal; READING_LIST", "abstract only", "Methods (pseudo-true value)"),
    ("huang2023", "arxiv", "2305.15871", "Huang", 2023, "Learning robust statistics for simulation-based inference under model misspecification", "proposal; task list", "", "Related work (robust summaries)"),
    ("jo2025", "doi", "10.3847/1538-4357/adec78", "Jo", 2025, "", "proposal", "", "Introduction (cosmology motivation)"),
    ("kelly2025", "arxiv", "2503.12315", "Kelly", 2025, "Simulation-based Bayesian inference under model misspecification", "proposal; READING_LIST", "read §2.3", "Introduction; related work"),
    ("kelly2026", "arxiv", "2602.18004", "Kelly", 2026, "", "proposal", "", "Related work (robust NPE)"),
    ("lemos2023", "arxiv", "2302.03026", "Lemos", 2023, "", "proposal; READING_LIST; notebook 04", "abstract only", "Methods (TARP coverage)"),
    ("lemos2024", "arxiv", "2402.04355", "Lemos", 2024, "", "proposal", "", "Related work (PQMass)"),
    ("ocallaghan2025", "arxiv", "2509.05724", "O'Callaghan", 2025, "", "proposal", "", "Related work (learned error models)"),
    ("pierre2026", "doi", "10.1103/gypc-sqnx", "Pierre", 2026, "", "proposal", "", "Introduction (analysis choices)"),
    ("ruhlmann2025", "arxiv", "2509.23385", "Ruhlmann", 2025, "", "proposal", "", "Related work (calibration)"),
    ("schmitt2024", "arxiv", "2406.03154", "Schmitt", 2024, "Detecting model misspecification in amortized Bayesian inference with neural networks: an extended investigation", "proposal; READING_LIST", "read in full", "Related work (detection); WP1/WP3"),
    ("sersante2026", "arxiv", "2604.15797", "Sersante", 2026, "", "proposal", "", "WP2 note (bias propagation)"),
    ("talts2018", "arxiv", "1804.06788", "Talts", 2018, "Validating Bayesian inference algorithms with simulation-based calibration", "proposal; READING_LIST", "abstract only", "Methods (SBC)"),
    ("tersenov2026", "arxiv", "2609.09131", "Tersenov", 2026, "Mitigating baryonic effects in weak lensing with higher-order statistics", "proposal; READING_LIST; PLAN", "read in full", "Introduction; WP1 note"),
    ("thomsen2025", "arxiv", "2511.04681", "Thomsen", 2025, "", "proposal", "", "WP2 note (0.3σ tolerance)"),
    ("wang2025", "arxiv", "2504.09475", "Wang", 2025, "", "proposal; READING_LIST", "abstract only", "WP3 note (robust priors)"),
    ("ward2022", "arxiv", "2210.06564", "Ward", 2022, "Robust neural posterior estimation and statistical model criticism", "proposal; READING_LIST", "read in full", "Related work; WP3/remedies"),
    ("wu2024", "arxiv", "2412.20586", "Wu", 2024, "", "proposal", "", "WP2 note (influence functions)"),
    ("yantovskibarth2026", "arxiv", "2611.33282", "Yantovski-Barth", 2026, "When precision exceeds fidelity: systematic error quantification for inference with misspecified simulators", "proposal; READING_LIST; CLAUDE.md", "read in full", "WP2 note (influence map; closest prior work)"),
    ("gretton2012", "none", "", "Gretton", 2012, "", "READING_LIST (unverified)", "", "-"),
    ("gelman1996", "none", "", "Gelman", 1996, "", "READING_LIST (unverified)", "", "-"),
    # task candidate list
    ("kennedy2001", "doi", "10.1111/1467-9868.00294", "Kennedy", 2001, "Bayesian calibration of computer models", "task list", "", "Introduction (model discrepancy)"),
    ("brynjarsdottir2014", "doi", "10.1088/0266-5611/30/11/114007", "Brynjarsdóttir", 2014, "Learning about physical parameters: the importance of model discrepancy", "task list", "read in full (user's PDF, author manuscript of 9 June 2014)", "Introduction; WP1 note (absorbed discrepancy)"),
    ("eifler2015", "doi", "10.1093/mnras/stv2000", "Eifler", 2015, "", "task list", "read §2.2", "Remedies (baryonic templates)"),
    ("villaescusanavarro2021", "doi", "10.3847/1538-4357/abf7ba", "Villaescusa-Navarro", 2021, "", "task list", "abstract (Crossref, M8 P6)", "Introduction; outlook (CAMELS)"),
    ("villaescusanavarro2022", "doi", "10.3847/1538-4365/ac5ab0", "Villaescusa-Navarro", 2022, "The CAMELS Multifield Data Set", "task list; published DOI found in M8 P6b", "abstract (arXiv page, M8 P6)", "Outlook (transfer to simulations)"),
    ("villaescusanavarro2021robust", "arxiv", "2109.10360", "Villaescusa-Navarro", None, "", "task list", "read (cross-suite results)", "Introduction (cross-suite robustness)"),
    ("schneider2015", "arxiv", "1510.06034", "Schneider", 2015, "", "task list", "abstract (arXiv page, M8 P6)", "Remedies (baryonification)"),
    ("tejerocantero2020", "doi", "10.21105/joss.02505", "Tejero-Cantero", 2020, "", "task list", "", "Methods (software)"),
    ("papamakarios2016", "arxiv", "1605.06376", "Papamakarios", 2016, "", "task list", "", "Methods (NPE)"),
    ("greenberg2019", "arxiv", "1905.07488", "Greenberg", 2019, "", "task list", "", "Methods (NPE)"),
    ("hermans2022", "arxiv", "2110.06581", "Hermans", 2022, "", "task list", "read §3.4", "Methods (calibration; conservativeness)"),
    ("cannon2022", "arxiv", "2209.01845", "Cannon", 2022, "", "task list", "", "Related work (misspecified NPE)"),
    ("wehenkel2024", "arxiv", "2405.08719", "Wehenkel", 2024, "", "task list", "read §2", "Related work (robust NPE with calibration set)"),
    ("yao2018", "doi", "10.1214/17-BA1091", "Yao", 2018, "", "task list", "read §1.1", "Remedies (mixture of posteriors)"),
    # added in M8 P3b (technical lead): no claimed author; checked on Crossref by title and year
    ("pranjal2025", "doi", "10.1088/1475-7516/2025/03/041", "", 2025, "Impact of cosmology dependence of baryonic feedback in weak lensing", "technical lead (M8 P3b)", "abstract (Crossref, M8 P6); full text not read",
     "08 (must be read before any novelty statement)"),
    # added in M8 P6b (technical lead): iterated / simulation-based bias correction, for 08 "Relation to iterated bias correction"
    ("kuk1995", "doi", "10.1111/j.2517-6161.1995.tb02035.x", "Kuk", 1995,
     "Asymptotically unbiased estimation in generalized linear models with random effects", "technical lead (M8 P6b)",
     "abstract (Crossref, M8 P6b)", "08 (relation to iterated bias correction)"),
    ("guerrier2019", "doi", "10.1080/01621459.2017.1380031", "Guerrier", 2019, "Simulation-based bias correction methods for complex models",
     "technical lead (M8 P6b)", "not read: no abstract on Crossref; publisher page refused the request (HTTP 403); no arXiv version found by title",
     "08 (relation to iterated bias correction)"),
    ("gourieroux2000", "doi", "10.1017/cbo9780511751981.018", "Gourieroux", 2000, "Calibration by simulation for small sample bias correction",
     "novelty_search.csv (query 9, rank 5); technical lead (M8 P6b)",
     "not read: no abstract on Crossref; Cambridge Core: 'A summary is not available for this content'",
     "08 (relation to iterated bias correction)"),
]

# arXiv records verified by the technical lead via the arXiv API on 1 Jan 2027 (export.arxiv.org is unreachable from this
# machine): identifier -> (first author, year, title or title prefix), as supplied in the M8 P3b task. Used only when the API
# call from here fails; the claimed author/year of C are compared with these by the same rule as for a live arXiv record.
TL_NOTE = "verified by technical lead via arXiv API, 1 Jan 2027 (export.arxiv.org unreachable from this machine)"
TL = {
    "2412.15100": ("Anau Montel", 2024, "Tests for model misspecification in simulation-based inference"),
    "2502.04949": ("Elsemüller", 2025, "Does Unsupervised Domain Adaptation Improve the Robustness of Amortized Bayesian"),
    "2210.14707": ("Fang", 2022, "Is Out-of-Distribution Detection Learnable?"),
    "2305.15871": ("Huang", 2023, "Learning Robust Statistics for Simulation-based Inference under Model Misspecification"),
    "2503.12315": ("Kelly", 2025, "Simulation-based Bayesian inference under model misspecification"),
    "2602.18004": ("Kelly", 2026, "Preconditioned Robust Neural Posterior Estimation for Misspecified Simulators"),
    "2302.03026": ("Lemos", 2023, "Sampling-Based Accuracy Testing of Posterior Estimators"),
    "2402.04355": ("Lemos", 2024, "PQMass"),
    "2509.05724": ("O'Callaghan", 2025, "Robust Amortized Simulation-Based Inference via Learned Error Models"),
    "2509.23385": ("Ruhlmann", 2025, "Flow Matching Calibration for Simulation-Based Inference under Model Misspecification"),
    "2406.03154": ("Schmitt", 2024, "Detecting Model Misspecification in Amortized Bayesian Inference with Neural Networks"),
    "2604.15797": ("Sersante", 2026, "Inverting Fisher biases for fast systematics exploration"),
    "1804.06788": ("Talts", 2018, "Validating Bayesian Inference Algorithms with Simulation-Based Calibration"),
    "2609.09131": ("Tersenov", 2026, "Mitigating baryonic effects in weak lensing with higher-order statistics"),
    "2511.04681": ("Thomsen", 2025, "Dark Energy Survey Year 3 results: Simulation-based wCDM inference"),
    "2504.09475": ("Wang", 2025, "Robust Bayesian methods using amortized simulation-based inference"),
    "2210.06564": ("Ward", 2022, "Robust Neural Posterior Estimation and Statistical Model Criticism"),
    "2412.20586": ("Wu", 2024, "Testing and Improving the Robustness of Amortized Bayesian Inference for Cognitive"),
    "2611.33282": ("Yantovski-Barth", 2026, "When precision exceeds fidelity"),
    "2109.10915": ("Villaescusa-Navarro", 2021, "The CAMELS Multifield Dataset"),
    "2109.10360": ("Villaescusa-Navarro", 2021, "Robust marginalization of baryonic effects for cosmological inference at the field level"),
    "1510.06034": ("Schneider", 2015, "A new method to quantify the effects of baryons on the matter power spectrum"),
    "1605.06376": ("Papamakarios", 2016, "Fast epsilon-free Inference of Simulation Models with Bayesian Conditional Density Estimation"),
    "1905.07488": ("Greenberg", 2019, "Automatic Posterior Transformation for Likelihood-Free Inference"),
    "2110.06581": ("Hermans", 2021, "A Trust Crisis In Simulation-Based Inference?"),
    "2209.01845": ("Cannon", 2022, "Investigating the Impact of Model Misspecification in Neural Simulation-based Inference"),
    "2405.08719": ("Wehenkel", 2024, "Addressing Misspecification in Simulation-based Inference through Data-driven Calibration"),
}


def tl_meta(aid):
    a, y, t = TL[aid]
    return dict(authors=[(a, "")], years={y}, year=y, title=t, venue="arXiv", volume="", pages="", type="preprint",
                notice="n/a (arXiv record; no Crossref check)", doi="", tl=True)


COLS = ["key", "authors", "year", "title", "venue", "identifier", "url", "status", "notice", "read_status", "report_section",
        "claimed_first_author", "claimed_year", "claimed_title", "check_note", "source"]


def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def fetch(url, cache, timeout):
    f = cache / (re.sub(r"[^A-Za-z0-9]+", "_", url)[-150:] + ".txt")
    ff = f.with_suffix(".fail")
    if f.exists():
        return f.read_text(), "cached"
    if ff.exists():  # a recorded failure: do not send a second request for the same identifier
        return None, ff.read_text()
    time.sleep(1.1)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8")
        f.write_text(txt)
        return txt, "ok"
    except urllib.error.HTTPError as e:
        st = f"HTTP {e.code}"
    except Exception as e:  # timeouts, TLS
        st = f"unreachable ({type(e).__name__}; timeout {timeout:g} s)"
    ff.write_text(st)
    return None, st


def clean(s):
    return " ".join(re.sub(r"<[^>]+>", "", s or "").split())


def crossref(doi, cache, timeout):
    txt, st = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi), cache, timeout)
    if txt is None:
        return None, st
    m = json.loads(txt)["message"]
    auth = [(a.get("family") or a.get("name") or "", a.get("given", "")) for a in m.get("author", [])]
    years = set()
    for k in ("issued", "published-print", "published-online", "published"):
        dp = m.get(k, {}).get("date-parts", [[None]])
        if dp and dp[0] and dp[0][0]:
            years.add(int(dp[0][0]))
    y = m.get("issued", {}).get("date-parts", [[None]])[0][0]
    notice = "; ".join(f"{u.get('type')} {u.get('DOI')}" for u in m.get("updated-by", [])) or "none (Crossref record has no updated-by)"
    if m.get("type") == "retraction" or "retract" in " ".join(m.get("title", [""])).lower():
        notice = (notice + "; " if notice else "") + "record looks like a retraction notice"
    return dict(authors=auth, years=years, year=y, title=clean((m.get("title") or [""])[0]), venue=clean((m.get("container-title") or [""])[0]),
                volume=m.get("volume", ""), pages=m.get("page", "") or m.get("article-number", ""), type=m.get("type"), notice=notice), st


def arxiv(aid, cache, timeout):
    txt, st = fetch("https://export.arxiv.org/api/query?id_list=" + aid, cache, timeout)
    if txt is None:
        return None, st
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    e = ET.fromstring(txt).find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None, "not found"
    title = " ".join(e.find("a:title", ns).text.split())
    if title.lower() == "error":
        return None, "not found"
    auth = []
    for a in e.findall("a:author", ns):
        parts = a.find("a:name", ns).text.strip().split()
        auth.append((parts[-1], " ".join(parts[:-1])))
    y = int(e.find("a:published", ns).text[:4])
    doi = e.find("arxiv:doi", ns)
    jr = e.find("arxiv:journal_ref", ns)
    return dict(authors=auth, years={y}, year=y, title=title, venue="arXiv" + (f" (published: {jr.text.strip()})" if jr is not None else ""),
                volume="", pages="", type="preprint", notice="n/a (arXiv record; no Crossref check)", doi=doi.text.strip() if doi is not None else ""), st


def surname_match(claimed, auth):
    if not auth:
        return False
    fam = norm(auth[0][0])
    full = norm(auth[0][1] + " " + auth[0][0])
    c = norm(claimed)
    return c == fam or fam.endswith(c) or c in full or fam in c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "m8_refcheck_cache"))
    ap.add_argument("--timeout", type=float, default=20)
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows, bib = [], []
    for key, kind, ident, cauth, cyear, ctitle, src, read, sec in C:
        r = dict(key=key, identifier=(("doi:" if kind == "doi" else "arXiv:") + ident) if ident else "", claimed_first_author=cauth,
                 claimed_year=cyear if cyear else "", claimed_title=ctitle, read_status=read or "not in READING_LIST", report_section=sec, source=src,
                 authors="", year="", title="", venue="", url="", notice="not checked (identifier not resolved)", check_note="")
        if kind == "none":
            r.update(status="not found", check_note="no identifier supplied (READING_LIST lists it as unverified); not searched")
            rows.append(r)
            print(key, r["status"])
            continue
        meta, st = (crossref if kind == "doi" else arxiv)(ident, cache, a.timeout)
        if meta is None and kind == "arxiv" and ident in TL:
            meta = tl_meta(ident)
        if meta is None:
            r.update(status="not found" if st in ("HTTP 404", "not found") else "unreachable", check_note=st)
            rows.append(r)
            print(key, r["status"], st)
            continue
        notes = []
        ok_a = surname_match(cauth, meta["authors"]) if cauth else True
        if not cauth:
            notes.append("no claimed first author; checked by title and year")
        ok_y = (cyear is None) or (cyear in meta["years"]) or (kind == "arxiv" and abs(cyear - meta["year"]) <= 1)
        if kind == "arxiv" and cyear and cyear != meta["year"] and ok_y:
            notes.append(f"arXiv first version {meta['year']}, claimed {cyear} (publication year; accepted within 1 yr)")
        ok_t = True
        if ctitle:
            nt, nc = norm(meta["title"]), norm(ctitle)
            ok_t = nt == nc or nc in nt or nt in nc
            if not ok_t:
                wt, wc = set(nt.split()), set(nc.split())
                ok_t = len(wt & wc) / max(len(wc), 1) >= 0.8
                notes.append(f"title word overlap {len(wt & wc)}/{len(wc)}")
        if not ok_a:
            notes.append(f"first author '{meta['authors'][0][0] if meta['authors'] else '?'}' ≠ claimed '{cauth}'")
        if not ok_y:
            notes.append(f"year {sorted(meta['years'])} ≠ claimed {cyear}")
        if not ok_t:
            notes.append("title differs from claimed")
        status = "verified" if (ok_a and ok_y and ok_t) else "mismatch"
        au = meta["authors"]
        astr = "; ".join(f"{f}, {g}".strip(", ") for f, g in au[:6]) + ("; et al." if len(au) > 6 else "")
        url = ("https://doi.org/" + ident) if kind == "doi" else ("https://arxiv.org/abs/" + ident)
        if meta.get("tl"):
            astr = meta["authors"][0][0] + "; et al. (first author only; title as supplied, possibly a prefix)"
            notes.insert(0, TL_NOTE)
        if key == "villaescusanavarro2022":
            notes.append("arXiv:2109.10915 (first version 2021)")
        if key == "pranjal2025":
            notes.append("Crossref splits the first author as family 'R.S.', given 'Pranjal' (i.e. Pranjal R.S.)")
        r.update(status=status, authors=astr, year=meta["year"], title=meta["title"], venue=meta["venue"], url=url, notice=meta["notice"],
                 check_note="; ".join(notes) + (f"; published DOI {meta['doi']}" if meta.get("doi") else ""))
        rows.append(r)
        print(key, status, "|", meta["title"][:70], "|", r["check_note"])
        if status == "verified":
            bib.append(bibentry(key, kind, ident, meta))
    REP.mkdir(exist_ok=True)
    with open(REP / "references_verified.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (REP / "references.bib").write_text(
        "% Generated by scripts/report/verify_refs.py: verified rows of report/references_verified.csv only.\n\n" + "\n\n".join(bib) + "\n")
    print(f"{len(rows)} rows; {len(bib)} verified")


def tex(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def bibentry(key, kind, ident, m):
    au = " and ".join(f"{f}, {g}".strip(", ") for f, g in m["authors"]) or "{Anonymous}"
    if m.get("tl"):
        au = "{" + m["authors"][0][0] + "} and others"
    if key == "pranjal2025":
        au = "{R.S.}, Pranjal and " + " and ".join(f"{f}, {g}" for f, g in m["authors"][1:])
    f = [f"  author = {{{tex(au)}}}", f"  title = {{{{{tex(m['title'])}}}}}", f"  year = {{{m['year']}}}"]
    if kind == "doi":
        typ = "article" if m["type"] == "journal-article" else "misc"
        if m["venue"]:
            f.append(f"  journal = {{{tex(m['venue'])}}}")
        if m["volume"]:
            f.append(f"  volume = {{{m['volume']}}}")
        if m["pages"]:
            f.append(f"  pages = {{{m['pages']}}}")
        f.append(f"  doi = {{{ident}}}")
    else:
        typ = "misc"
        f += [f"  eprint = {{{ident}}}", "  archivePrefix = {arXiv}"]
        if m.get("doi"):
            f.append(f"  doi = {{{m['doi']}}}")
    f.append(f"  url = {{{'https://doi.org/' + ident if kind == 'doi' else 'https://arxiv.org/abs/' + ident}}}")
    return f"@{typ}{{{key},\n" + ",\n".join(f) + "\n}"


if __name__ == "__main__":
    main()
