"""M8 P1: novelty search (recorded, not concluded). Ten queries in total: nine to Crossref (query.bibliographic, rows=5) and one to the
arXiv API. Each query is one request, at least one second apart. Raw responses are cached. Hits returned by Crossref carry their
Crossref DOI record, so their identifiers are verified by the same response. The relevance mark is added by hand in
MARKS (INFERRED from title, and from the abstract where Crossref has one), and the script writes report/novelty_search.csv.

Usage: python scripts/report/novelty_search.py [--cache DIR]   (first run: fetch and print; MARKS filled afterwards)
"""
import argparse
import csv
import json
import re
import sys
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_refs import fetch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

QUERIES = [
    ("a", "crossref", "cosmology dependent baryonic feedback template weak lensing power spectrum"),
    ("a", "crossref", "baryonic correction model dependence on cosmological parameters emulator"),
    ("a", "crossref", "parameter dependent systematics template bias mitigation cosmic shear"),
    ("b", "crossref", "iterative bias correction updating the reference parameter"),
    ("b", "crossref", "iterated bootstrap bias correction of parameter estimates"),
    ("b", "crossref", "fixed point iteration model discrepancy correction parameter estimation"),
    ("c", "crossref", "sensitivity of bias correction to fiducial cosmology"),
    ("c", "crossref", "dependence of systematic correction on assumed fiducial parameters"),
    ("c", "crossref", "misspecification bias correction simulation-based inference evaluated at estimated parameters"),
    ("a", "arxiv", "all:baryonic AND all:template AND all:cosmology AND all:dependence"),
]

MARKS = {(1, 1): ('possibly overlapping', 'Title: baryonic effects on weak-lensing statistics and the resulting parameter bias; same setting as topic (a), cosmology dependence of the template not stated in the title.'),
    (1, 2): ('possibly overlapping', 'Title and abstract: cosmology dependence of baryonic feedback in weak lensing, i.e. topic (a) directly.'),
    (1, 3): ('possibly overlapping', 'Title: a baryonic-effects (baryonification-type) model for the WL power spectrum; a parametrised baryonic template, topic (a).'),
    (1, 4): ('possibly overlapping', 'Title/abstract: calibrating baryonic feedback with external data; related to template calibration (a), not to θ-dependence as such.'),
    (1, 5): ('not related', 'Primordial power spectrum reconstruction; no template or bias correction.'),
    (2, 1): ('not related', 'Algebraic relations between cosmological parameters; unrelated.'),
    (2, 2): ('not related', 'Thesis on baryonic physics in galaxy clusters; no correction template or parameter dependence of a correction.'),
    (2, 3): ('not related', 'Particle-physics parameters and the cosmological constant; unrelated.'),
    (2, 4): ('not related', 'Dark matter review; unrelated.'),
    (2, 5): ('not related', 'Cosmological model parameters (curvature, Λ); unrelated.'),
    (3, 1): ('not related', 'Systematics requirement budgets for cosmic shear; not a parameter-dependent template.'),
    (3, 2): ('not related', 'Calibrating shear multiplicative bias with CMB lensing; not about the reference point of a correction.'),
    (3, 3): ('possibly overlapping', 'Title: parameter bias from a systematics power spectrum in tomography; first-order bias propagation close to the Fisher baseline (a/c).'),
    (3, 4): ('not related', 'Estimator design insensitive to multiplicative lensing bias; not template correction.'),
    (3, 5): ('not related', "A 'risk of bias' assessment template (medical reviews); unrelated."),
    (4, 1): ('possibly overlapping', 'Title: sequential calibration with parameter updating and bias correction; an iterated parameter/correction scheme, topic (b), engineering M&S.'),
    (4, 2): ('possibly overlapping', 'Iterative bootstrap bias correction (R package): the bias is re-evaluated at the current estimate and iterated, the same structure as an iterated template reference, topic (b).'),
    (4, 3): ('possibly overlapping', 'Same framework as (4,1), conference version; topic (b).'),
    (4, 4): ('possibly overlapping', 'Title: bias correction in parameter estimation with model updating; possibly iterated, topic (b); title only.'),
    (4, 5): ('not related', 'A table record on climatic bias correction; unrelated.'),
    (5, 1): ('possibly overlapping', 'Iterated bootstrap bias correction (econometrics); topic (b) structure, different application.'),
    (5, 2): ('not related', 'Combining estimates by parametric bootstrap; no bias-correction reference point.'),
    (5, 3): ('possibly overlapping', 'Duplicate of (4,2): iterative bootstrap bias correction; topic (b).'),
    (5, 4): ('not related', 'Bootstrap correction of predictive-performance estimates; not a parameter-dependent correction.'),
    (5, 5): ('not related', 'Satellite precipitation bias correction; unrelated.'),
    (6, 1): ('not related', 'Fixed-point theory (error propagation in Picard iteration); generic mathematics, no correction of a model discrepancy.'),
    (6, 2): ('not related', 'Convergence radius of Picard iteration; generic mathematics.'),
    (6, 3): ('not related', 'Stability of iteration procedures in metric spaces; generic mathematics.'),
    (6, 4): ('not related', 'Picard vs Mann iteration rates; generic mathematics.'),
    (6, 5): ('not related', 'Fixed-point iteration process in Banach spaces; generic mathematics.'),
    (7, 1): ('not related', 'Selection-bias sensitivity in epidemiology; unrelated.'),
    (7, 2): ('not related', "Generic 'Bias Correction' record; no content to assess."),
    (7, 3): ('not related', 'Meteorological interpolation for bias correction; unrelated.'),
    (7, 4): ('not related', 'Demographic correction of cognitive scores; unrelated.'),
    (7, 5): ('not related', 'Selection bias in species sensitivity distributions; unrelated.'),
    (8, 1): ('not related', 'Figure/table record (parameter table); unrelated.'),
    (8, 2): ('not related', 'Table record (biological parameters); unrelated.'),
    (8, 3): ('not related', 'Table record (material parameters); unrelated.'),
    (8, 4): ('not related', 'Table record (river simulation parameters); unrelated.'),
    (8, 5): ('not related', 'Figure record (growth-control parameters); unrelated.'),
    (9, 1): ('possibly overlapping', 'Thesis on robust SBI under model misspecification; general overlap with the remedies, not specifically θ-dependence of a template.'),
    (9, 2): ('possibly overlapping', 'Title: bias correction of estimators when the correction uses estimated parameters; topic (c).'),
    (9, 3): ('not related', 'Adaptive inference for interval-identified parameters; not a correction evaluated at estimated parameters.'),
    (9, 4): ('not related', 'Bias correction in dynamic panels under lag misspecification; different problem.'),
    (9, 5): ('possibly overlapping', 'Simulation-based small-sample bias correction (indirect-inference style), where the correction is evaluated at the estimate; topics (b)/(c).')}  # INFERRED from title (and abstract where present); (query, rank) -> (mark, reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "m8_refcheck_cache"))
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for qi, (topic, src, q) in enumerate(QUERIES, 1):
        if src == "crossref":
            url = "https://api.crossref.org/works?rows=5&select=DOI,title,author,issued,container-title,abstract&query.bibliographic=" + urllib.parse.quote(q)
            txt, st = fetch(url, cache, 30)
            if txt is None:
                rows.append(dict(query_id=qi, topic=topic, source=src, query=q, rank="", status=st))
                continue
            for k, it in enumerate(json.loads(txt)["message"]["items"], 1):
                au = it.get("author", [])
                first = (au[0].get("family") or au[0].get("name", "")) if au else ""
                y = it.get("issued", {}).get("date-parts", [[None]])[0][0]
                ab = re.sub(r"<[^>]+>", " ", it.get("abstract", "") or "")
                m = MARKS.get((qi, k), ("", ""))
                rows.append(dict(query_id=qi, topic=topic, source=src, query=q, rank=k, status="ok", first_author=first, year=y,
                                 title=(it.get("title") or [""])[0], venue=(it.get("container-title") or [""])[0], identifier="doi:" + it["DOI"],
                                 url="https://doi.org/" + it["DOI"], mark=m[0], reason=m[1], abstract_snippet=" ".join(ab.split())[:300]))
        else:
            url = "https://export.arxiv.org/api/query?max_results=5&search_query=" + urllib.parse.quote(q)
            txt, st = fetch(url, cache, 30)
            if txt is None:
                rows.append(dict(query_id=qi, topic=topic, source=src, query=q, rank="", status=st, mark="", reason="no hits recorded: API unreachable"))
                continue
            ns = {"a": "http://www.w3.org/2005/Atom"}
            for k, e in enumerate(ET.fromstring(txt).findall("a:entry", ns), 1):
                aid = e.find("a:id", ns).text.rsplit("/abs/", 1)[-1]
                m = MARKS.get((qi, k), ("", ""))
                rows.append(dict(query_id=qi, topic=topic, source=src, query=q, rank=k, status="ok",
                                 first_author=e.find("a:author/a:name", ns).text.split()[-1], year=e.find("a:published", ns).text[:4],
                                 title=" ".join(e.find("a:title", ns).text.split()), venue="arXiv", identifier="arXiv:" + aid,
                                 url="https://arxiv.org/abs/" + aid, mark=m[0], reason=m[1],
                                 abstract_snippet=" ".join(e.find("a:summary", ns).text.split())[:300]))
    cols = ["query_id", "topic", "source", "query", "rank", "status", "first_author", "year", "title", "venue", "identifier", "url", "mark", "reason", "abstract_snippet"]
    with open(ROOT / "report" / "novelty_search.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["query_id"], r.get("rank"), r["status"], "|", r.get("first_author", ""), r.get("year", ""), "|", r.get("title", "")[:110], "|", r.get("abstract_snippet", "")[:160])


if __name__ == "__main__":
    main()
