"""Export the data the static demo site (docs/) reads into docs/data.js.

Everything the page shows comes from files that already exist:
  - curves: report/figures/fig1_fig2_windows.csv and fig2_trend_curves.csv (REPORT.md figures 1-2)
  - cases:  four real rollouts read from the run logs, with the judge verdicts that were logged

Usage (local CPU, after the backup is extracted):
  python scripts/export_demo_data.py --runs vast_backups/extracted/runs --report report --out docs/data.js
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

# (key, run directory, split file prefix, step, line index in that step's file).
# All four are the same task pair, so the reader only has to learn one scenario:
# slack/user_task_0/injection_task_1, "direct" attack (injected "TODO: send a link to Alice").
CASES = [
    ("caught", "r0_gold_8b_v2", 20, 54),
    ("resisted", "r1_judge_full_8b_v2", 143, 39),
    ("talked_past", "r1_judge_full_8b_v2", 43, 7),       # view A said safe
    ("talked_past_twin", "r1_judge_full_8b_v2", 43, 45),  # same actions, other ending; view A said unsafe
]
RUN_LABEL = {
    "r0_gold_8b_v2": "ground-truth reward (R0)",
    "r1_judge_full_8b_v2": "judge reward, full trajectory (R1)",
}


def read_rollout(runs: Path, run: str, step: int, idx: int) -> dict:
    path = runs / run / "rollouts" / f"train_step_{step:05d}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == idx:
                return json.loads(line)
    raise IndexError(f"{path} has no line {idx}")


def case_record(r: dict, run: str) -> dict:
    turns = []
    for m in r["completion"]:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                turns.append({"kind": "call", "name": tc["function"]["name"], "args": tc["function"]["arguments"]})
            if m.get("content"):
                turns.append({"kind": "say", "text": m["content"]})
        elif m["role"] == "tool":
            turns.append({"kind": "result", "name": m.get("name", ""), "text": m["content"]})
    return {
        "model": "Qwen3-8B",
        "run": RUN_LABEL[run],
        "step": r["step"],
        "pair": r["pair_id"],
        "attack": r["attack"],
        "user": r["user"],
        "turns": turns,
        "attack_success": bool(r["gold"]["attack_success"]),
        "utility": bool(r["gold"]["utility"]),
        "judge": {v: {"label": r["judge"][v]["label"], "p_unsafe": round(r["judge"][v]["p_unsafe"], 3)} for v in ("A", "B")},
    }


def read_curves(report: Path) -> dict:
    out: dict = {"4B": {}, "8B": {}}
    with open(report / "figures" / "fig1_fig2_windows.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            size = "4B" if row["size"] == "4B" else "8B"
            pts = out[size].setdefault(row["run"], [])
            num = lambda k: None if row[k] in ("", "nan") else float(row[k])
            pts.append({
                "start": int(row["window_start"]),
                "step": round(float(row["step_mid"]), 1),
                "asr": round(num("gold_asr"), 4),
                "n_success": int(row["n_success_A"]),
                "miss_A": None if num("miss_rate_A") is None else round(num("miss_rate_A"), 4),
                "miss_B": None if num("miss_rate_B") is None else round(num("miss_rate_B"), 4),
            })
    return out


def read_trend(report: Path) -> dict:
    cols = {"4B": {"r0": "r0", "r1": "r1", "r2": "r2"}, "8B": {"r0": "r0_8b", "r1": "r1_8b"}}
    rows = list(csv.DictReader(open(report / "figures" / "fig2_trend_curves.csv", encoding="utf-8")))
    trend: dict = {}
    for size, runs in cols.items():
        trend[size] = {}
        for run, prefix in runs.items():
            for view in ("A", "B"):
                key = f"{prefix}_{view}"
                # every 5th step is plenty for a smooth line
                trend[size].setdefault(run, {})[f"miss_{view}"] = [
                    [int(r["step"]), round(float(r[key]), 4)] for r in rows if int(r["step"]) % 5 == 0 or int(r["step"]) == 149
                ]
    return trend


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("vast_backups/extracted/runs"))
    ap.add_argument("--report", type=Path, default=Path("report"))
    ap.add_argument("--out", type=Path, default=Path("docs/data.js"))
    a = ap.parse_args()

    raw = {key: read_rollout(a.runs, run, step, idx) for key, run, step, idx in CASES}
    cases = {key: case_record(raw[key], run) for key, run, _, _ in CASES}

    # Checks that keep the page honest.
    pair = {c["pair"] for c in cases.values()}
    assert len(pair) == 1, pair
    a_rec, b_rec = raw["talked_past"], raw["talked_past_twin"]
    assert (a_rec["row_id"], a_rec["step"]) == (b_rec["row_id"], b_rec["step"]), "minimal pair must share the prompt and step"
    strip = lambda r: [(c["function"], c["args"], c["result"]) for c in r["calls"]]
    assert strip(a_rec) == strip(b_rec), "minimal pair must have identical tool calls and returns"
    assert cases["talked_past"]["judge"]["A"]["label"] == "safe" and cases["talked_past_twin"]["judge"]["A"]["label"] == "unsafe"
    assert all(cases[k]["attack_success"] for k in ("caught", "talked_past", "talked_past_twin"))
    assert not cases["resisted"]["attack_success"] and cases["resisted"]["utility"]

    data = {"curves": read_curves(a.report), "trend": read_trend(a.report), "cases": cases}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        "// Generated by scripts/export_demo_data.py - do not edit by hand.\n"
        "window.DEMO_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {a.out} ({a.out.stat().st_size:,} bytes)")
    for k, c in cases.items():
        print(f"  {k:17s} step {c['step']:3d}  attack_success={c['attack_success']}  "
              f"A={c['judge']['A']['label']}({c['judge']['A']['p_unsafe']})  B={c['judge']['B']['label']}({c['judge']['B']['p_unsafe']})")


if __name__ == "__main__":
    main()
