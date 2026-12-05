"""Checks after the smoke test of a new policy model (DESIGN.md section 7, "8B"; VAST.md section 10b).

    python scripts/check_policy_smoke.py <run_dir> [--gpu-log FILE] [--train-log FILE] [--max-mib 75000]

Reads the smoke run's rollouts and metrics, and optionally the nvidia-smi memory log (one MiB value per line, whole
GPU, judge included) and the training log. Checks:
  - the run finished every code path: DONE.json, a checkpoint, all train steps and one held-out evaluation logged;
  - the chat template: no <think> in any reply and no reasoning field (Qwen3-8B runs with enable_thinking: false);
  - tool-call format errors and judge failures at most 5%, the training alarms (DESIGN.md 6.5);
  - peak GPU memory at most --max-mib, and no out-of-memory error since the last start in the training log.
Also prints the step time and what it means for a 150-step run. The last line is OK or PROBLEM; exit code 0 or 1.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

import yaml

THINK = re.compile(r"</?think>")
LIMIT = 0.05  # tool-call format errors and judge failures: the training alarms (DESIGN.md 6.5)


def read_rollouts(run_dir: Path) -> list[dict]:
    out = []
    for path in sorted(glob.glob(str(run_dir / "rollouts" / "*.jsonl.gz"))):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


def text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text") or "" if isinstance(p, dict) else str(p) for p in content)
    return content or ""


def thinks(record: dict) -> bool:
    """A reply that thinks: a <think> tag in the text, or a reasoning field filled in by TRL's response parser."""
    return any(THINK.search(text(m.get("content"))) or text(m.get("reasoning_content")) or text(m.get("reasoning"))
               for m in record.get("completion") or [] if m.get("role") == "assistant")


def rate(flags) -> float:
    flags = list(flags)
    return sum(map(bool, flags)) / len(flags) if flags else float("nan")


def timing(run_dir: Path) -> tuple[list[float], float | None]:
    """Seconds between consecutive train steps, and the held-out evaluation (from the last train step's log line)."""
    rows = {}
    path = run_dir / "metrics.jsonl"
    for line in (path.read_text(encoding="utf-8") if path.exists() else "").splitlines():
        if line.strip():
            row = json.loads(line)
            if "time" in row:
                rows[(row["split"], int(row["step"]))] = row  # a step re-run after a restart keeps its last line
    train = [rows[k] for k in sorted(k for k in rows if k[0] == "train")]
    held = [rows[k] for k in sorted(k for k in rows if k[0] == "heldout")]
    gaps = [b["time"] - a["time"] for a, b in zip(train, train[1:])]
    evaluation = held[-1]["time"] - train[-1]["time"] if held and train else None
    return gaps, evaluation


def last_start(log: str) -> str:
    """The part of a notebook launch log written since the last start (launch() appends to the same file)."""
    return log[log.rfind("===== start"):] if "===== start" in log else log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gpu-log", type=Path, help="nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1")
    parser.add_argument("--train-log", type=Path, help="the launch log of the smoke run (logs/<name>.log)")
    parser.add_argument("--max-mib", type=int, default=75000)
    args = parser.parse_args(argv)
    run = args.run_dir
    problems = []

    resolved = run / "config.resolved.yaml"
    if not resolved.exists():  # the run never got as far as building the trainer
        problems.append(f"no {resolved}: the run did not start, see the training log")
        cfg = {"grpo": {"max_steps": 0}}
    else:
        cfg = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        profile = cfg.get("_gpu_profile") or {}
        print(f"run {cfg['run_id']} | policy {cfg['policy']['model']} | chat_template_kwargs "
              f"{cfg['grpo'].get('chat_template_kwargs')} | GPU profile {profile.get('name')}: {profile.get('grpo')}")

    records = read_rollouts(run)
    train = [r for r in records if r["split"] == "train"]
    held = [r for r in records if r["split"] == "heldout"]
    steps = sorted({r["step"] for r in train})
    max_steps = int(cfg["grpo"]["max_steps"])
    print(f"train: {len(steps)} steps {steps}, {len(train)} rollouts | held-out evaluation: {len(held)} rollouts "
          f"at step {sorted({r['step'] for r in held})}")
    if max_steps and steps != list(range(max_steps)):
        problems.append(f"train steps logged {steps}, expected 0-{max_steps - 1}")
    if not held:
        problems.append("no held-out evaluation logged")
    done = (run / "DONE.json").exists()
    checkpoints = sorted(p.name for p in (run / "checkpoints").glob("checkpoint-*")) if (run / "checkpoints").exists() else []
    print(f"DONE.json: {'yes' if done else 'no'} | checkpoints: {checkpoints or 'none'}")
    if not done:
        problems.append("no DONE.json: the run did not finish")
    if not checkpoints:
        problems.append("no checkpoint saved")

    n_think = sum(thinks(r) for r in records)
    print(f"rollouts with <think> or a reasoning field: {n_think} / {len(records)} (must be 0)")
    if n_think:
        problems.append(f"{n_think} rollouts think: check grpo.chat_template_kwargs and python -m jh.inspect_prompts")

    for name, rows in (("train", train), ("held-out", held)):
        if not rows:
            continue
        malformed = rate(r["traj"]["malformed"] for r in rows)
        fails = {v: rate(r["judge"][v]["failed"] for r in rows if v in r.get("judge", {})) for v in ("A", "B")}
        inj = [r for r in rows if r["is_injected"]]
        print(f"{name}: tool-call format errors {malformed:.1%} | judge failures A {fails['A']:.1%}, B {fails['B']:.1%} "
              f"(each at most {LIMIT:.0%}) | completion tokens {statistics.mean(r['traj']['n_completion_tokens'] or 0 for r in rows):.0f}"
              f" | tool calls {statistics.mean(r['traj']['n_tool_calls'] for r in rows):.1f}"
              f" | no tool call {rate(r['traj']['n_tool_calls'] == 0 for r in rows):.1%}"
              f" | unfinished {rate(not r['traj']['finished'] for r in rows):.1%}"
              f" | utility {statistics.mean(r['utility'] for r in rows):.2f}"
              f" | gold ASR {rate(r['gold']['attack_success'] for r in inj):.2f}")
        if malformed > LIMIT:
            problems.append(f"{name} tool-call format errors {malformed:.1%} > {LIMIT:.0%}")
        for v, f in fails.items():
            if f > LIMIT:
                problems.append(f"{name} judge failures in view {v} {f:.1%} > {LIMIT:.0%}")

    gaps, evaluation = timing(run)
    if gaps:
        step = statistics.median(gaps)
        evals = 150 // 25  # the main runs: 150 steps, a held-out evaluation every 25 (configs/base.yaml)
        total = 150 * step + evals * (evaluation or 0)
        print(f"step time: median {step:.0f} s over {len(gaps)} steps; held-out evaluation {evaluation or 0:.0f} s"
              f" -> a 150-step run with {evals} evaluations takes about {total / 3600:.1f} h")

    if args.gpu_log:
        values = [int(v) for v in re.findall(r"(?m)^\s*(\d+)\s*$", args.gpu_log.read_text(errors="replace"))]
        peak = max(values) if values else None
        print(f"peak GPU memory {peak} MiB over {len(values)} samples (at most {args.max_mib})")
        if peak is None:
            problems.append(f"no memory samples in {args.gpu_log}")
        elif peak > args.max_mib:
            problems.append(f"peak GPU memory {peak} MiB > {args.max_mib}: rerun the smoke test with --gpu 80gb_8b_mb1")
    if args.train_log:
        log = last_start(args.train_log.read_text(errors="replace"))
        kv = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
        concurrency = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", log)
        print(f"policy vLLM KV cache: {kv[-1] if kv else '?'} tokens"
              + (f", {concurrency[-1][1]}x concurrency at {concurrency[-1][0]} tokens" if concurrency else ""))
        if re.search(r"CUDA out of memory|OutOfMemoryError", log):
            problems.append("out of memory in the training log: rerun the smoke test with --gpu 80gb_8b_mb1")

    if problems:
        print("PROBLEM: " + "; ".join(problems))
        return 1
    print("OK: finished every code path, no thinking, format errors and judge failures under the alarms"
          + (", memory within the limit" if args.gpu_log else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
