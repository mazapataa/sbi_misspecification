"""Record of the confirmatory M7 Part B run in results/summary/m7_partB_*.csv (reads saved outputs only; nothing is recomputed except
the non-finite counts of the verdict tables, which m7_partB_verdicts.py derives from the same saved outputs).

    python scripts/make_m7_partB_summary.py

Writes: m7_partB_verdicts_dev_heldout.csv and m7_partB_secondary_failed_cases.csv (copies of the verdict script's outputs),
m7_partB_meta_run.csv (commit, seal, wall times), m7_partB_meta_sentinel.csv, m7_partB_meta_failures.csv (per field x N x summary x
profile, with acceptance), m7_partB_meta_failure_calls.csv (every failed call with its rule and measured acceptance; cache hits
marked), m7_partB_meta_warnings.csv (grouped by category, message and location, with counts), m7_partB_meta_nonfinite.csv (held-out and
dev verdict tables; raw inputs)."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_partB_verdicts as V  # noqa: E402

OUT = ROOT / "results" / "summary"
RUN = ROOT / "results" / "m7partB"


def main():
    meta = V.heldout_meta()
    for src, dst in (("verdicts_dev_heldout.csv", "m7_partB_verdicts_dev_heldout.csv"), ("secondary_failed_cases.csv", "m7_partB_secondary_failed_cases.csv")):
        shutil.copyfile(RUN / src, OUT / dst)
    run = dict(commit=meta["commit"], m7_dev_commit=meta["m7_dev_commit"], families=meta["families"], profiles=" ".join(meta["profiles"]),
               scale=meta["scale"], wall_s=meta["wall_s"], **{f"wall_s_{k}": v["wall_s"] for k, v in meta["steps"].items()},
               **{f"seal_{k}": v for k, v in meta["seal"].items()}, diff_vs_m7_dev_src=meta["diff_vs_m7_dev"].count("src/"),
               acceptance_rule=f"< {meta['acceptance']['rule']['min_acceptance']} accepted in the first {meta['acceptance']['rule']['draws']} proposals",
               posterior_calls_logged=meta["acceptance"]["n_calls"], failure_cache_hits=meta["failure_cache_hits"]["n"])
    pd.DataFrame([run]).to_csv(OUT / "m7_partB_meta_run.csv", index=False)
    pd.DataFrame([dict(step=k, **{kk: (" ".join(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}) for k, v in meta["sentinel"].items()]
                 ).to_csv(OUT / "m7_partB_meta_sentinel.csv", index=False)
    sf = meta["sampling_failures"]
    pd.DataFrame([dict(g, rules=json.dumps(g.get("rules", {}))) for g in sf["by_cell_profile"]]).to_csv(OUT / "m7_partB_meta_failures.csv", index=False)
    calls = pd.DataFrame(sf["records"])
    calls["cache_hit"] = calls.get("cache_hit").notna() if "cache_hit" in calls else False
    calls.drop(columns=["message"]).to_csv(OUT / "m7_partB_meta_failure_calls.csv", index=False)
    pd.DataFrame(meta["warnings"]).to_csv(OUT / "m7_partB_meta_warnings.csv", index=False)
    held, _ = V.heldout_tables("")
    dev = V.dev_tables()
    nf_h, nf_d = V.nonfinite_report(held), V.nonfinite_report(dev)
    rows = [dict(table=k, heldout=nf_h.get(k), dev=nf_d.get(k)) for k in dict.fromkeys(list(nf_h) + list(nf_d))]
    rows += [dict(table=k, heldout=held.get(k), dev=dev.get(k)) for k in held if k.startswith("raw_nf")]
    pd.DataFrame(rows).to_csv(OUT / "m7_partB_meta_nonfinite.csv", index=False)
    for p in sorted(OUT.glob("m7_partB_*.csv")):
        print(p.relative_to(ROOT), len(pd.read_csv(p)), "rows")


if __name__ == "__main__":
    main()
