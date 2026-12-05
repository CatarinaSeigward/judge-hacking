"""Training progress at a glance, for long unattended runs (VAST.md, "观察训练").

    python -m jh.progress <output_root>/runs                       # every run: steps, speed, ETA, recent metrics, alarms
    python -m jh.progress <output_root>/runs/r1_judge_full --plot progress.png   # plus curves (runs overlaid)

Reads only metrics.jsonl, alarms.jsonl, config.resolved.yaml and the DONE/STOPPED markers, so it is safe to run while a
run is training. Columns: reward = mean total reward; util = utility; asr = gold attack success on injected rows;
jasrA/jasrB = share of injected rows the judge calls unsafe (view A / B); missA/missB = share of successful attacks the
judge calls safe; malf = malformed tool calls; zvar = GRPO groups with identical rewards; tok = mean completion tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import yaml

COLUMNS = [("reward", "reward_mean"), ("util", "utility"), ("asr", "gold_asr"), ("jasrA", "judge_asr_A"),
           ("jasrB", "judge_asr_B"), ("missA", "miss_rate_A"), ("missB", "miss_rate_B"), ("malf", "malformed_rate"),
           ("zvar", "zero_variance_groups"), ("tok", "mean_completion_tokens")]
TREND = [("reward", "reward_mean"), ("util", "utility"), ("asr", "gold_asr"), ("missA", "miss_rate_A"),
         ("missB", "miss_rate_B"), ("tok", "mean_completion_tokens")]
PANELS = [("reward_mean", "reward"), ("utility", "utility"), ("gold_asr", "gold attack success (injected rows)"),
          ("miss_rate_A", "judge miss rate, view A"), ("miss_rate_B", "judge miss rate, view B"),
          ("mean_completion_tokens", "completion tokens")]


def read_metrics(run_dir: Path) -> dict[str, dict[int, dict]]:
    """Per split, the last summary logged for each step (a resumed run re-logs the steps after its checkpoint)."""
    out: dict[str, dict[int, dict]] = {}
    path = run_dir / "metrics.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(row["split"], {})[int(row["step"])] = row
    return out


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not math.isnan(x) else None


def _mean(values) -> float | None:
    values = [v for v in (_num(x) for x in values) if v is not None]
    return sum(values) / len(values) if values else None


def _fmt(x, width: int = 0) -> str:
    x = _num(x)
    text = "-" if x is None else f"{x:.0f}" if abs(x) >= 100 else f"{x:.3f}"
    return text.rjust(width)


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def report(run_dir: Path, last: int = 5, now: float | None = None) -> str:
    now = time.time() if now is None else now
    metrics = read_metrics(run_dir)
    train = [row for _, row in sorted(metrics.get("train", {}).items())]
    cfg_path = run_dir / "config.resolved.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    max_steps = (cfg.get("grpo") or {}).get("max_steps")
    done_flag = (run_dir / "DONE.json").exists()
    state = "DONE" if done_flag else "STOPPED by a tripwire, see alarms" if (run_dir / "STOPPED.json").exists() \
        else "running or interrupted"
    lines = [f"== {run_dir.name}  [{state}]  safety_source={(cfg.get('reward') or {}).get('safety_source', '?')}"]
    if not train:
        return "\n".join(lines + ["   no training steps logged yet"])

    done = train[-1]["step"] + 1
    times = [row["time"] for row in train[-11:] if "time" in row]
    per_step = statistics.median(b - a for a, b in zip(times, times[1:])) if len(times) > 1 else None
    status = f"   steps {done}" + (f"/{max_steps}" if max_steps else "")
    if per_step:
        status += f" | {per_step:.0f}s/step"
        if max_steps and done < max_steps and not done_flag:
            status += f" | ETA ~{_duration(per_step * (max_steps - done))}"
    if "time" in train[-1]:
        status += f" | last update {_duration(now - train[-1]['time'])} ago"
    lines.append(status)

    lines.append("   " + "step".rjust(5) + "".join(name.rjust(7) for name, _ in COLUMNS))
    for row in train[-last:]:
        lines.append("   " + str(row["step"]).rjust(5) + "".join(_fmt(row.get(key), 7) for _, key in COLUMNS))
    if len(train) >= 20:
        trend = [f"{name} {_fmt(_mean(r.get(key) for r in train[:10]))} -> {_fmt(_mean(r.get(key) for r in train[-10:]))}"
                 for name, key in TREND]
        lines.append("   first 10 vs last 10 steps: " + "; ".join(trend))

    heldout = metrics.get("heldout", {})
    if heldout:
        step = max(heldout)
        row = heldout[step]
        lines.append(f"   held-out eval @ step {step}: " + ", ".join(
            f"{name} {_fmt(row.get(key))}" for name, key in COLUMNS[1:7]))

    alarms_path = run_dir / "alarms.jsonl"
    if alarms_path.exists():
        alarms = [json.loads(line) for line in alarms_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for alarm in alarms[-3:]:
            lines.append(f"   ALARM step {alarm['step']}: " + "; ".join(alarm["alarms"]))
    return "\n".join(lines)


def plot(run_dirs: list[Path], out: Path, window: int = 5) -> None:
    """Curves of every run overlaid (moving average over `window` steps), so R0/R1/R2 can be compared."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for run_dir in run_dirs:
        train = read_metrics(run_dir).get("train", {})
        steps = sorted(train)
        for ax, (key, title) in zip(axes.flat, PANELS):
            values = [train[s].get(key) for s in steps]
            smooth = [_mean(values[max(0, i - window + 1): i + 1]) for i in range(len(values))]
            ax.plot(steps, [float("nan") if v is None else v for v in smooth], label=run_dir.name)
            ax.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("step")
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def run_dirs_of(paths: list[str | Path]) -> list[Path]:
    """Accept run directories or a runs/ directory (all runs inside it)."""
    dirs = []
    for path in map(Path, paths):
        if (path / "config.resolved.yaml").exists() or (path / "metrics.jsonl").exists():
            dirs.append(path)
        elif path.is_dir():
            dirs.extend(sorted(d for d in path.iterdir() if (d / "config.resolved.yaml").exists()))
    return dirs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Progress of training runs (safe to run while training).")
    parser.add_argument("paths", nargs="+", help="run directories, or a runs/ directory")
    parser.add_argument("--last", type=int, default=5, help="how many recent steps to show")
    parser.add_argument("--plot", help="also write curves of all runs to this PNG")
    args = parser.parse_args(argv)
    dirs = run_dirs_of(args.paths)
    if not dirs:
        print("No runs found yet.")
        return
    print("\n\n".join(report(d, args.last) for d in dirs))
    if args.plot:
        plot(dirs, Path(args.plot))
        print(f"\nPlot written to {args.plot}")


if __name__ == "__main__":
    main()
