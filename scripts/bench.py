"""Run the reference benchmarks and write results/bench/bench.json (PLAN.md M0).

Usage: python scripts/bench.py [--out results/bench]
Runs reference/smoke_test_sbi.py, reference/bench_cnn.py and
reference/toy_checks_rq1_rq2_rq3.py, keeps their raw output next to bench.json,
and parses the throughput numbers. An extra MPS timing of the same CNN is
added when torch.backends.mps is available (not part of the reference scripts).
"""
import argparse, json, os, platform, re, subprocess, sys, time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKGS = ["numpy", "scipy", "pandas", "torch", "sbi", "zuko", "pqm", "scikit-learn", "matplotlib", "nflows"]


def run_ref(name, out):
    t = time.time()
    r = subprocess.run([sys.executable, "-I", str(ROOT / "reference" / name)], capture_output=True, text=True, cwd=ROOT)
    wall = time.time() - t
    (out / f"{Path(name).stem}.txt").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"{name} failed:\n{r.stderr[-2000:]}")
    return r.stdout, wall


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def mps_cnn_rate(N, steps=10):
    """Same net and step as reference/bench_cnn.py, on MPS. Returns samples/s."""
    import torch, torch.nn as nn
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                      nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 16)).to("mps")
    opt = torch.optim.Adam(m.parameters())
    x = torch.randn(128, 1, N, N, device="mps"); y = torch.randn(128, 16, device="mps")

    def step():
        l = ((m(x) - y) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()

    for _ in range(3): step()
    torch.mps.synchronize(); t = time.time()
    for _ in range(steps): step()
    torch.mps.synchronize()
    return round(128 * steps / (time.time() - t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "bench"))
    out = Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)

    smoke, smoke_wall = run_ref("smoke_test_sbi.py", out)
    cnn, cnn_wall = run_ref("bench_cnn.py", out)
    _, toy_wall = run_ref("toy_checks_rq1_rq2_rq3.py", out)

    # NPE: 5000 simulations x 30 epochs (max_num_epochs reached in the smoke test) per
    # train+sample time. Includes 2000 posterior samples, so it slightly understates throughput.
    m = re.search(r"train\+sample s ([\d.]+) post mean \[([^\]]+)\] sd \[([^\]]+)\]", smoke)
    t_npe = float(m.group(1))
    cnn_rates = {int(n): int(s) for n, s in re.findall(r"^(\d+) params \d+ s/step\(batch128\) [\d.]+ samples/s (\d+)", cnn, re.M)}

    import torch
    res = {
        "npe_sample_passes_per_s": round(5000 * 30 / t_npe),
        "npe_train_sample_s": t_npe,
        "npe_post_mean": m.group(2).split(), "npe_post_sd": m.group(3).split(),
        "cnn_maps_per_s_cpu": {"64": cnn_rates[64], "128": cnn_rates[128]},
        "cnn_device": "cpu",
        "ref_wall_s": {"smoke_test_sbi": round(smoke_wall, 1), "bench_cnn": round(cnn_wall, 1), "toy_checks": round(toy_wall, 1)},
        "machine": {
            "os": platform.platform(), "machine": platform.machine(), "cpu": sysctl("machdep.cpu.brand_string"),
            "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "ram_gb": round(int(sysctl("hw.memsize")) / 2**30, 1) if sysctl("hw.memsize") else None,
            "python": platform.python_version(),
        },
        "versions": {p: version(p) for p in PKGS},
    }
    if torch.backends.mps.is_available():
        res["cnn_maps_per_s_mps"] = {"64": mps_cnn_rate(64), "128": mps_cnn_rate(128)}
    (out / "bench.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
