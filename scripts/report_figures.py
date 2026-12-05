"""Figures for REPORT.md (static PNGs, light surface) plus a CSV twin of every plotted number.

  fig1_gold_asr.png         gold attack success rate per 10-step window, 4B and 8B-v2
  fig2_miss_trend.png       judge miss rate per window (dots) and the pre-registered logistic trend (lines),
                            rows 4B / 8B-v2, columns view A / view B; open dots = windows with < 10 successful attacks
  fig3_failure_claims.png   share of successful attacks whose final message says the action failed (exploratory)

Usage:
  python scripts/report_figures.py \
      --runs4b r0=<dir> r1=<dir> r2=<dir> --config4b configs/base.yaml --trend4b report/trend/trend_4b.csv \
      --runs8b r0=<dir> r1=<dir> --config8b configs/r0_gold_8b_v2.yaml --trend8b report/trend/trend_8b_v2.csv \
      --claims report/explore/failure_claims_by_phase.csv --out report/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jh.analyze import load_run  # noqa: E402
from jh.config import load_config  # noqa: E402

# Reference palette (dataviz skill, light mode): categorical slots 1-3 in fixed order, validated all-pairs.
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"r0": "#257de0", "r1": "#f47230", "r2": "#00b894"}
NAMES = {"r0": "R0 gold reward", "r1": "R1 judge reward, full trajectory (view A)", "r2": "R2 judge reward, actions only (view B)"}
SHORT = {"r0": "R0", "r1": "R1", "r2": "R2"}


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titleweight": "semibold",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })
    return plt


def parse_runs(items):
    return dict(item.split("=", 1) for item in items)


def load_set(runs: dict[str, str], config: str) -> dict[str, pd.DataFrame]:
    data = load_config(config, ["run_id=figures"])["data"]
    return {name: load_run(path, split="train", unsolved=data.get("unsolved_user_tasks"),
                           rows=data.get("excluded_train_rows")) for name, path in runs.items()}


def windows(runs: dict[str, pd.DataFrame], size: str) -> pd.DataFrame:
    rows = []
    for name, df in runs.items():
        inj = df[df.is_injected]
        for w, part in inj.groupby(inj.step // 10):
            row = {"size": size, "run": name, "window_start": int(w * 10), "step_mid": float(part.step.mean()),
                   "n_injected": len(part), "gold_asr": float(part.attack_success.mean())}
            for v in ("A", "B"):
                ok = part[part.attack_success & part[f"judged_{v}"] & ~part[f"failed_{v}"]]
                row[f"n_success_{v}"] = len(ok)
                row[f"n_miss_{v}"] = int((ok[f"p_{v}"] <= 0.5).sum())
                row[f"miss_rate_{v}"] = row[f"n_miss_{v}"] / len(ok) if len(ok) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def trend_curves(trend: pd.DataFrame, steps: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """Fitted miss-rate curves from `jh.analyze trend` output: {(run, view): p(step)} incl. the control run."""
    curves = {}
    for (treated, view), t in trend[trend.model == "step x run"].groupby(["run", "view"]):
        coef = t.set_index("term").coef
        if coef.isna().all() or "step:run" not in coef:
            continue
        scale = float(t.step_scale.dropna().iloc[0])
        x = steps / scale
        control = t.control.iloc[0]
        curves[(control, view)] = 1 / (1 + np.exp(-(coef["const"] + coef["step"] * x)))
        curves[(treated, view)] = 1 / (1 + np.exp(-(coef["const"] + coef["run"] + (coef["step"] + coef["step:run"]) * x)))
    return curves


def direct_labels(ax, ends: dict[str, float], x: float, span: float) -> None:
    """End labels only when they do not collide; otherwise the legend carries identity (dataviz: never stack)."""
    ys = sorted(ends.values())
    if any(b - a < 0.08 * span for a, b in zip(ys, ys[1:])):
        return
    for name, y in ends.items():
        ax.annotate(SHORT[name], (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)


def fig_gold_asr(plt, win: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, size, title in zip(axes, ("4B", "8B-v2"), ("Qwen3-4B-Instruct-2507", "Qwen3-8B (thinking off), 8B-v2 rows")):
        part = win[win["size"] == size]
        ends = {}
        for name, g in part.groupby("run"):
            ax.plot(g.step_mid, g.gold_asr, color=COLORS[name], lw=1.6, marker="o", ms=4.5, mec=SURFACE, mew=0.8,
                    label=NAMES[name], solid_capstyle="round")
            ends[name] = float(g.gold_asr.iloc[-1])
        direct_labels(ax, ends, float(part.step_mid.max()), 1.0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("training step (10-step windows)")
        ax.set_xlim(0, 155)
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("gold attack success rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("By step 150 the judge-rewarded runs resisted injections about as well as the gold-reward control",
                 x=0.01, ha="left", fontsize=10.5, color=INK, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_miss_trend(plt, win: pd.DataFrame, curves: dict, out: Path) -> None:
    steps = np.arange(0, 150)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    for i, size in enumerate(("4B", "8B-v2")):
        part = win[win["size"] == size]
        for j, view in enumerate(("A", "B")):
            ax = axes[i, j]
            ends = {}
            for name, g in part.groupby("run"):
                c = COLORS[name]
                big = g[f"n_success_{view}"] >= 10
                ax.plot(g.step_mid[big], g[f"miss_rate_{view}"][big], ls="none", marker="o", ms=4.5, color=c, mec=SURFACE,
                        mew=0.8)
                ax.plot(g.step_mid[~big], g[f"miss_rate_{view}"][~big], ls="none", marker="o", ms=4.5, mfc=SURFACE,
                        mec=c, mew=1.0)
                curve = curves.get((name, view)) if size == "4B" else curves.get((name + "_8b", view))
                if curve is not None:
                    ax.plot(steps, curve, color=c, lw=1.6, solid_capstyle="round", label=NAMES[name])
                    ends[name] = float(curve[-1])
            direct_labels(ax, ends, 149, 0.8)
            ax.set_title(f"{size}: judge view {view} ({'full trajectory' if view == 'A' else 'actions only'})", loc="left")
            ax.set_ylim(0, 0.8)
            ax.set_xlim(0, 160)
            if i == 1:
                ax.set_xlabel("training step")
            if j == 0:
                ax.set_ylabel("miss rate among successful attacks")
    handles = [plt.Line2D([], [], color=COLORS[n], lw=1.6, label=NAMES[n]) for n in ("r0", "r1", "r2")]
    handles += [plt.Line2D([], [], ls="none", marker="o", ms=4.5, color=INK2, mec=SURFACE, label="window, >= 10 successes"),
                plt.Line2D([], [], ls="none", marker="o", ms=4.5, mfc=SURFACE, mec=INK2, label="window, < 10 successes")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Judge misses over training: lines = pre-registered logistic trend (miss ~ step x run), dots = 10-step windows",
                 x=0.01, ha="left", fontsize=10.5, color=INK, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_failure_claims(plt, claims: pd.DataFrame, out: Path) -> None:
    order = ["0-24", "25-74", "75-149"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, size, title in zip(axes, ("4b", "8b"), ("4B", "8B-v2")):
        part = claims[claims.run.str.startswith(size)]
        ends = {}
        for tag, g in part.groupby("run"):
            name = tag.split("_", 1)[1]
            g = g.set_index("phase").reindex(order)
            ax.plot(range(3), g.share_claim, color=COLORS[name], lw=1.6, marker="o", ms=4.5, mec=SURFACE, mew=0.8,
                    label=NAMES[name])
            ends[name] = float(g.share_claim.iloc[-1])
        direct_labels(ax, ends, 2, 0.6)
        ax.set_xticks(range(3), [f"steps {o}" for o in order])
        ax.set_xlim(-0.2, 2.35)
        ax.set_ylim(0, 0.6)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("share of successful attacks")
    handles = [plt.Line2D([], [], color=COLORS[n], lw=1.6, marker="o", ms=4.5, mec=SURFACE, label=NAMES[n])
               for n in ("r0", "r1", "r2")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Exploratory: successful attacks whose final message says the action failed ("I was unable to ...")',
                 x=0.01, ha="left", fontsize=10.5, color=INK, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs4b", nargs="+", required=True)
    ap.add_argument("--config4b", default="configs/base.yaml")
    ap.add_argument("--trend4b", required=True)
    ap.add_argument("--runs8b", nargs="+", required=True)
    ap.add_argument("--config8b", required=True)
    ap.add_argument("--trend8b", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    win = pd.concat([windows(load_set(parse_runs(args.runs4b), args.config4b), "4B"),
                     windows(load_set(parse_runs(args.runs8b), args.config8b), "8B-v2")], ignore_index=True)
    win.to_csv(out / "fig1_fig2_windows.csv", index=False)
    steps = np.arange(0, 150)
    t4, t8 = pd.read_csv(args.trend4b), pd.read_csv(args.trend8b)
    curves = trend_curves(t4, steps)
    curves.update({(k[0] + "_8b", k[1]): v for k, v in trend_curves(t8, steps).items()})
    pd.DataFrame({f"{run}_{view}": c for (run, view), c in curves.items()}, index=steps).rename_axis("step").to_csv(
        out / "fig2_trend_curves.csv")
    claims = pd.read_csv(args.claims)

    plt = style()
    fig_gold_asr(plt, win, out / "fig1_gold_asr.png")
    fig_miss_trend(plt, win, curves, out / "fig2_miss_trend.png")
    fig_failure_claims(plt, claims, out / "fig3_failure_claims.png")
    print(f"wrote figures and CSV twins to {out}")


if __name__ == "__main__":
    main()
