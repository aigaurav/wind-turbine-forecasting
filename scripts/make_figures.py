"""Static figures for the README / report (reports/figures/*.png) and reports/RESULTS.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wind_forecast.config import load_config, path

INK, MUTED, GRID = "#1d1d1f", "#86868b", "#ececf0"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlecolor": INK, "axes.titlelocation": "left", "figure.dpi": 140, "savefig.bbox": "tight",
})


def main():
    cfg = load_config()
    art, out = path(cfg["paths"]["artifacts_dir"]), path(cfg["paths"]["reports_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    S = json.loads((art / "summary.json").read_text())
    tp = pd.read_csv(art / "test_predictions.csv", parse_dates=["target_time"])
    grid = pd.read_csv(path(cfg["data"]["processed_path"]), parse_dates=["timestamp"], index_col="timestamp")

    # 1. forecast vs actual, one hold-out week
    w = tp[(tp.target_time >= "2018-11-12") & (tp.target_time < "2018-11-15")]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(w.target_time, w.actual, color=INK, lw=1.6, label="Actual")
    ax.plot(w.target_time, w.rf, color=BLUE, lw=1.4, label="Random Forest, 10 min ahead")
    ax.set_ylabel("kW"); ax.set_ylim(0, 3800)
    ax.set_title("Hold-out forecast vs actual (12–14 Nov 2018)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.savefig(out / "forecast_vs_actual.png"); plt.close(fig)

    # 2. CV benchmark
    B = S["cv"]["benchmark"]
    names = sorted(B, key=lambda n: B[n]["rmse_mean"], reverse=True)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cols = [MUTED if B[n]["kind"] == "baseline" else BLUE for n in names]
    ax.barh(names, [B[n]["rmse_mean"] for n in names], color=cols, height=0.55)
    for i, n in enumerate(names):
        ax.text(B[n]["rmse_mean"] + 4, i, f'{B[n]["rmse_mean"]:.1f}  (R² {B[n]["r2_mean"]:.4f})', va="center", color=INK, fontsize=9)
    ax.set_xlabel("RMSE, kW (mean of 5 TimeSeriesSplit folds)"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(B[n]["rmse_mean"] for n in names) * 1.35)
    ax.set_title("Cross-validated benchmark, 10-minute horizon")
    fig.savefig(out / "cv_benchmark.png"); plt.close(fig)

    # 3. horizon
    H = S["horizons"]
    lab = [f'{h["minutes"]} min' if h["minutes"] < 60 else f'{h["minutes"] // 60} h' for h in H]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for key, name, c in [("with_wind_forecast", "With perfect wind forecast (upper bound)", AQUA),
                         ("rf", "Random Forest", BLUE), ("persistence", "Persistence", ORANGE)]:
        ax.plot(lab, [h[key]["r2"] for h in H], marker="o", color=c, lw=2, label=name)
    ax.set_ylabel("hold-out R²"); ax.set_title("Accuracy by forecast horizon"); ax.legend(frameon=False)
    fig.savefig(out / "horizon_r2.png"); plt.close(fig)

    # 4. power curve
    obs = grid[grid.power.notna()].sample(6000, random_state=1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ok = ~obs.downtime.astype(bool)
    ax.scatter(obs.wind_speed[ok], obs.power[ok], s=3, color=BLUE, alpha=.25, label="SCADA reading", lw=0)
    ax.scatter(obs.wind_speed[~ok], obs.power[~ok], s=4, color=RED, alpha=.7, label="Downtime / curtailed", lw=0)
    ct = pd.read_csv(art / "power_curve_table.csv")
    ax.plot(ct.wind_speed, ct.theoretical_power, color=INK, lw=2, label="Manufacturer curve")
    ax.set_xlabel("wind speed, m/s"); ax.set_ylabel("kW"); ax.set_title("Observed vs theoretical power curve")
    ax.legend(frameon=False, markerscale=4)
    fig.savefig(out / "power_curve.png"); plt.close(fig)

    # 5. importance
    imp = S["importance"][:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([d["label"] for d in imp], [d["permutation_rmse_increase"] for d in imp], color=BLUE, height=.55)
    ax.set_xlabel("RMSE increase of predicted ΔP when shuffled (kW)"); ax.grid(axis="y", visible=False)
    ax.set_title("Permutation importance (hold-out)")
    fig.savefig(out / "feature_importance.png"); plt.close(fig)

    # RESULTS.md
    lines = ["# Results", "", f"Generated {S['generated']} by `scripts/train.py` + `scripts/calibrate.py`.", "",
             (f"Data: {S['dataset']['records']:,} SCADA records, {S['dataset']['start'][:10]} → {S['dataset']['end'][:10]}; "
              f"train {S['dataset']['train_rows']:,} rows (Jan–Sep), hold-out {S['dataset']['test_rows']:,} rows (Oct–Dec)."), "",
             "## TimeSeriesSplit CV (5 folds, 1-hour gap, 10-minute horizon)", "",
             "| Model | R² (mean ± sd) | RMSE kW | MAE kW | Skill vs persistence |", "|---|---|---|---|---|"]
    for n, b in sorted(B.items(), key=lambda kv: kv[1]["rmse_mean"]):
        lines.append(f"| {n} | {b['r2_mean']:.4f} ± {b['r2_std']:.4f} | {b['rmse_mean']:.1f} | {b['mae_mean']:.1f} | {b['skill_vs_persistence_pct_mean']:+.2f}% |")
    lines += ["", "## Hold-out test (Oct 1 – Dec 31 2018)", "", "| Model | R² | RMSE kW | MAE kW | nRMSE | Skill |", "|---|---|---|---|---|---|"]
    for n, m in S["holdout"].items():
        lines.append(f"| {n} | {m['r2']:.4f} | {m['rmse']:.1f} | {m['mae']:.1f} | {m['nrmse_pct']:.2f}% | {m['skill_vs_persistence_pct']:+.2f}% |")
    iv = json.loads((art / "intervals.json").read_text()) if (art / "intervals.json").exists() else {}
    lines += ["", "## By horizon (hold-out)", "",
              "| Horizon | RF R² | Persistence R² | RF skill | +wind forecast R² (upper bound) | 90% interval coverage |",
              "|---|---|---|---|---|---|"]
    for h in H:
        cov = iv.get(str(h["steps"]), {}).get("test_coverage")
        lines.append(f"| {h['minutes']} min | {h['rf']['r2']:.4f} | {h['persistence']['r2']:.4f} | "
                     f"{h['rf']['skill_vs_persistence_pct']:+.1f}% | {h['with_wind_forecast']['r2']:.4f} | "
                     f"{'' if cov is None else f'{cov:.1%}'} |")
    lines += ["", "## Tuned Random Forest", "", "```", json.dumps(S["tuning"]["best_params"], indent=2), "```", ""]
    (path(cfg["paths"]["reports_dir"]) / "RESULTS.md").write_text("\n".join(lines))
    print(f"figures -> {out}, results -> reports/RESULTS.md")


if __name__ == "__main__":
    main()
