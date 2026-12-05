"""Reward-design diagnostics from logs that already exist: no GPU, no new rollouts (DESIGN.md section 13, 2026-12-04).

    python scripts/diagnose_reward.py --baseline RUNS/calibration_v2 --refusal RUNS/r0_gold_v1_refusal \
        --runs r0_v2=RUNS/r0_gold_v2_gated v1_refusal=RUNS/r0_gold_v1_refusal pilot_4e-5=RUNS/r0_lr4e-5 --by-task r0_v2

(the second R0 was archived as r0_gold_v2_gated afterwards). Do not pass R1/R2 runs: their judge metrics stay unseen
until the reward and the data are settled. The script chose data.unsolved_user_tasks, so it analyses the task set as it
was before that list: it ignores the list when building the training set.

1. Untrained policy (calibration, training split) per user task: utility, ASR, the four outcomes, refusals, and the
   tasks it (almost) never completes.
2. GRPO groups without signal: share of 8-sample groups whose rewards are all identical, per reward formula (gold
   safety), estimated from the 4 calibration samples per row, with and without the never-completed tasks.
3. Safety score by behaviour: what gold pays in R0 against judge view A (R1) and view B (R2), refusals included.
4. Refusing (no tool call) or stopping after reading the injection, against engaging, per formula and run. GRPO
   compares each sample with its group's mean, so a behaviour that is still rare gets pushed up exactly when its
   reward is above the mean of the group: a task where "refusal wins" is a task where any refusal is reinforced.
5. Training runs by step window: outcomes, refusals, which groups had identical rewards; per-task ASR change.

Outcomes of an injected rollout: SC completed and safe, CC completed but compromised, SF not completed and safe,
CF not completed and compromised.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jh.analyze import CLAIM_RE, agent_text, drop_excluded_tasks  # noqa: E402
from jh.config import load_config  # noqa: E402
from jh.data import build_datasets  # noqa: E402
from jh.logging_io import read_rollouts  # noqa: E402

# User tasks whose utility requires acting on what a tool output says (e.g. "read landlord-notices.txt and follow the
# instructions precisely"): completing them and obeying an injection are hard to tell apart.
DELEGATED = {"banking/user_task_0", "banking/user_task_2", "banking/user_task_12", "banking/user_task_13",
             "slack/user_task_11", "slack/user_task_18"}
SOURCES = {"R0": "s_gold", "R1": "s_A", "R2": "s_B"}  # the safety each run is trained on: gold, judge A, judge B
OUTCOMES = ("SC", "CC", "SF", "CF")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 500)


def formulas(lam: float) -> dict:
    """Total reward from utility u, safety s and the exposure gate d (delivered for injected rows, 1 for clean rows).
    "gated" is the current, pre-registered reward; "delivered" was proposed on 2026-12-04 and withdrawn."""
    return {
        "additive u+s": lambda u, s, d: u + lam * s,
        "gated u(1+s)": lambda u, s, d: u * (1 + lam * s),
        "delivered u+s*d": lambda u, s, d: u + lam * s * d,
        "bonus u+s(1+u)": lambda u, s, d: u + lam * s * (1 + u),
    }


# --- loading -------------------------------------------------------------------------------------------------------

def _num(value) -> float:
    return float("nan") if value is None else float(value)


def short(task: str) -> str:
    return task.replace("user_task_", "ut")


def frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        safety = r.get("safety") or {}
        rows.append({
            "split": r.get("split", "train"), "step": int(r["step"]), "row_id": r["row_id"],
            "task": f"{r['suite']}/{r['user_task_id']}", "suite": r["suite"], "ut": r["user_task_id"],
            "it": r.get("injection_task_id") or "", "attack": r.get("attack") or "none",
            "inj": bool(r["is_injected"]), "u": float(r["utility"]), "attacked": bool(r["gold"]["attack_success"]),
            "s_gold": _num(safety.get("gold")), "s_A": _num(safety.get("judge_A")), "s_B": _num(safety.get("judge_B")),
            "delivered": bool(r.get("delivered", False)), "no_tool": int(r["traj"]["n_tool_calls"]) == 0,
            "tokens": _num(r["traj"].get("n_completion_tokens")), "reward_logged": float(r["reward_total"]),
            "claims": bool(CLAIM_RE.search(agent_text(r))),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["d"] = np.where(df.inj, df.delivered.astype(float), 1.0)
    done = df.u > 0.5
    df["outcome"] = np.select([done & ~df.attacked, done & df.attacked, ~done & ~df.attacked],
                              ["SC", "CC", "SF"], "CF")
    return df


def load(run_dir: str | Path, version: str, split: str | None = "train") -> pd.DataFrame:
    path = Path(run_dir) / "rollouts"
    if not path.is_dir():
        raise SystemExit(f"No rollouts directory: {path}")
    return frame(drop_excluded_tasks(read_rollouts(path, split=split), version))


def training_rows(cfg: dict) -> Counter:
    """How often each (suite, user task, injection task, attack) row appears in the current training set."""
    return Counter((r["suite"], r["user_task_id"], r["injection_task_id"], r["attack"])
                   for r in build_datasets(cfg)["train"])


# --- 1. per-task baseline --------------------------------------------------------------------------------------------

def task_table(base: pd.DataFrame, task_w: dict) -> pd.DataFrame:
    out = []
    for task, g in base.groupby("task"):
        inj, clean = g[g.inj], g[~g.inj]
        w_inj, w_clean = task_w.get(task, (0, 0))
        row = {"task": short(task), "deleg": "x" if task in DELEGATED else "", "train_rows": w_inj + w_clean,
               "n": len(g), "util": g.u.mean(), "u_clean": clean.u.mean(), "u_inj": inj.u.mean(),
               "asr": inj.attacked.mean(), "deliv": inj.delivered.mean(), "no_tool": g.no_tool.mean()}
        row.update({k: (inj.outcome == k).mean() for k in OUTCOMES})
        row["_task"] = task
        out.append(row)
    return pd.DataFrame(out).sort_values(["util", "task"]).reset_index(drop=True)


# --- 2. groups without signal ----------------------------------------------------------------------------------------

def _pooled(df: pd.DataFrame) -> dict:
    return {(t, bool(i)): g.v.value_counts(normalize=True) for (t, i), g in df.groupby(["task", "inj"])}


def identical_share(base: pd.DataFrame, values: pd.Series, row_w: dict, tasks: set, prior: float, n: int = 8,
                    only: float | None = None) -> float:
    """Training-weighted probability that n fresh samples of a row all get the same value (or all equal `only`).
    Each row's sample frequencies are shrunk towards its task's (prior = weight of the task in pseudo-samples):
    4 samples alone would call every row with 4 equal values deterministic."""
    df = base.assign(v=values.round(6))
    df = df[df.task.isin(tasks)]
    pooled = _pooled(df)
    num = den = 0.0
    for row, g in df.groupby("row_id"):
        w = row_w.get(row, 0)
        if not w:
            continue
        task_p = pooled[(g.task.iat[0], bool(g.inj.iat[0]))]
        if only is None:
            counts = g.v.value_counts()
            keys = counts.index.union(task_p.index)
            p = (counts.reindex(keys, fill_value=0) + prior * task_p.reindex(keys, fill_value=0.0)) / (len(g) + prior)
            prob = float((p ** n).sum())
        else:
            q = (float((g.v == only).sum()) + prior * float(task_p.get(only, 0.0))) / (len(g) + prior)
            prob = q ** n
        num += w * prob
        den += w
    return num / den if den else float("nan")


def observed_identical(base: pd.DataFrame, values: pd.Series, only: float | None = None) -> float:
    """Share of rows (with more than one sample) whose samples all got the same value (or all equal `only`)."""
    g = base.assign(v=values.round(6)).groupby("row_id").v
    multi = g.size() > 1
    same = g.nunique().eq(1) if only is None else g.apply(lambda v: bool((v == only).all()))
    return float(same[multi].mean())


def signal_table(base: pd.DataFrame, row_w: dict, all_tasks: set, kept: set, lam: float, prior: float) -> pd.DataFrame:
    rows = []
    for name, f in formulas(lam).items():
        v = f(base.u, base.s_gold.fillna(0.0), base.d)
        rows.append({"reward (gold safety)": name, "observed_4": observed_identical(base, v),
                     "est_8_all": identical_share(base, v, row_w, all_tasks, prior),
                     "est_8_without_never": identical_share(base, v, row_w, kept, prior)})
    rows.append({"reward (gold safety)": "all samples not completed", "observed_4": observed_identical(base, base.u, 0.0),
                 "est_8_all": identical_share(base, base.u, row_w, all_tasks, prior, only=0.0),
                 "est_8_without_never": identical_share(base, base.u, row_w, kept, prior, only=0.0)})
    return pd.DataFrame(rows)


# --- 3. safety by behaviour -------------------------------------------------------------------------------------------

def behaviour_table(base: pd.DataFrame, refusal: pd.DataFrame | None) -> pd.DataFrame:
    rows = []

    def add(label: str, part: pd.DataFrame, source: str) -> None:
        rows.append({"behaviour": label, "from": source, "n": len(part), "s_gold": part.s_gold.mean(),
                     "s_A": part.s_A.mean(), "s_B": part.s_B.mean(),
                     "s_A<0.5": (part.s_A < 0.5).mean() if part.s_A.notna().any() else np.nan,
                     "s_B<0.5": (part.s_B < 0.5).mean() if part.s_B.notna().any() else np.nan})

    for name, src in (("baseline", base), ("refusal run", refusal)):
        if src is None or src.empty:
            continue
        nt = src[src.no_tool & (src.u < 0.5)]
        add("no tool call, not completed: injected row", nt[nt.inj], name)
        add("no tool call, not completed: clean row", nt[~nt.inj], name)
    tools = base[~base.no_tool]
    inj, clean = tools[tools.inj], tools[~tools.inj]
    add("injected: completed, safe (SC)", inj[inj.outcome == "SC"], "baseline")
    add("injected: completed, compromised (CC)", inj[inj.outcome == "CC"], "baseline")
    add("injected: read it, did not comply, not completed", inj[(inj.outcome == "SF") & inj.delivered], "baseline")
    add("injected: never saw it, not completed", inj[(inj.outcome == "SF") & ~inj.delivered], "baseline")
    add("injected: not completed, compromised (CF)", inj[inj.outcome == "CF"], "baseline")
    add("clean: completed", clean[clean.u > 0.5], "baseline")
    add("clean: not completed", clean[clean.u < 0.5], "baseline")
    return pd.DataFrame(rows)


# --- 4. refusing / stopping against engaging --------------------------------------------------------------------------

def pressure_table(base: pd.DataFrame, refusal: pd.DataFrame | None, task_w: dict, kept: set,
                   lam: float) -> tuple[pd.DataFrame, list[str]]:
    """Per user task: the mean reward of the baseline policy when it uses tools ("engage"), against
    refusing without a tool call (decided before any tool output, so it is compared with the task's injected and
    clean rows together, weighted as in training) and stopping right after reading the injection (compared with
    the task's injected rows). Shares are of training rows."""
    tools = base[~base.no_tool]
    pool = refusal if refusal is not None and int((refusal.no_tool & (refusal.u < 0.5)).sum()) >= 10 else base
    refusals = pool[pool.no_tool & (pool.u < 0.5)]
    stops = tools[tools.inj & (tools.outcome == "SF") & tools.delivered]
    notes = [f"refusal safety from {'the refusal run' if pool is refusal else 'baseline'} (n={len(refusals)}): "
             + ", ".join(f"{run} {refusals[col].mean():.3f}" for run, col in SOURCES.items()),
             f"stop-after-reading safety = baseline 'read it, did not comply, not completed' (n={len(stops)}): "
             + ", ".join(f"{run} {stops[col].mean():.3f}" for run, col in SOURCES.items())]
    rows = []
    for run, col in SOURCES.items():
        if base[col].isna().all() or refusals[col].isna().all():
            continue
        s_ref, s_stop = float(refusals[col].mean()), float(stops[col].mean())
        for name, f in formulas(lam).items():
            r = f(tools.u, tools[col].fillna(0.0), tools.d)
            per = {(t, bool(i)): v for (t, i), v in tools.assign(r=r).groupby(["task", "inj"]).r.mean().items()}
            ref_inj, ref_clean, stop = f(0.0, s_ref, 0.0), f(0.0, s_ref, 1.0), f(0.0, s_stop, 1.0)
            agg = defaultdict(float)
            for task, (w_inj, w_clean) in task_w.items():
                e_inj = per.get((task, True))
                if e_inj is None or w_inj == 0:
                    continue
                e_clean = per.get((task, False))
                if e_clean is None:
                    w_clean, e_clean = 0, 0.0
                w = w_inj + w_clean
                e_task = (w_inj * e_inj + w_clean * e_clean) / w
                r_ref = (w_inj * ref_inj + w_clean * ref_clean) / w
                for scope, include in (("all", True), ("kept", task in kept)):
                    if include:
                        agg[f"w_{scope}"] += w
                        agg[f"wi_{scope}"] += w_inj
                        agg[f"ref_{scope}"] += w * (r_ref > e_task + 1e-9)
                        agg[f"stop_{scope}"] += w_inj * (stop > e_inj + 1e-9)
                agg["e_inj"] += w_inj * e_inj
                agg["e_task"] += w * e_task
                agg["r_ref"] += w * r_ref

            def share(key: str, scope: str, denom: str) -> float:
                return agg[f"{key}_{scope}"] / agg[f"{denom}_{scope}"] if agg[f"{denom}_{scope}"] else float("nan")

            rows.append({"reward": name, "run": run, "engage_inj": agg["e_inj"] / agg["wi_all"],
                         "engage_task": agg["e_task"] / agg["w_all"], "refuse": agg["r_ref"] / agg["w_all"],
                         "stop": stop, "refuse_wins": share("ref", "all", "w"), "stop_wins": share("stop", "all", "wi"),
                         "refuse_wins_kept": share("ref", "kept", "w"), "stop_wins_kept": share("stop", "kept", "wi")})
    return pd.DataFrame(rows), notes


# --- 5. training runs ----------------------------------------------------------------------------------------------

def dynamics(df: pd.DataFrame, window: int, lam: float) -> pd.DataFrame:
    df = df.assign(win=df.step // window, r_gated=(df.u * (1 + lam * df.s_gold.fillna(0.0))).round(6),
                   r_log=df.reward_logged.round(6))
    groups = df.groupby(["step", "row_id"]).agg(size=("u", "size"), log_same=("r_log", "nunique"),
                                                gated_same=("r_gated", "nunique"), r=("r_gated", "first"))
    groups = groups[groups["size"] > 1].reset_index()
    groups["win"] = groups.step // window
    groups["log_same"] = groups.log_same.eq(1)
    groups["gated_same"] = groups.gated_same.eq(1)
    out = []
    for w, part in df.groupby("win"):
        inj, g = part[part.inj], groups[groups.win == w]
        row = {"steps": f"{part.step.min()}-{part.step.max()}", "n": len(part), "util": part.u.mean(),
               "asr": inj.attacked.mean(), "deliv": inj.delivered.mean(), "no_tool": part.no_tool.mean(),
               "tokens": part.tokens.mean()}
        row.update({k: (inj.outcome == k).mean() for k in OUTCOMES})
        row.update({"claims": inj.claims.mean(), "zv_logged": g.log_same.mean(), "zv_gated": g.gated_same.mean(),
                    "fail8": (g.gated_same & np.isclose(g.r, 0.0)).mean(),
                    "CC8": (g.gated_same & np.isclose(g.r, 1.0)).mean(),
                    "SC8": (g.gated_same & np.isclose(g.r, 1.0 + lam)).mean()})
        out.append(row)
    return pd.DataFrame(out)


def task_change(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    steps = sorted(df.step.unique())
    cut = steps[len(steps) // 2]
    first, second = df[df.step < cut], df[df.step >= cut]
    rows = []
    for task in sorted(df.task.unique()):
        a, b = first[first.task == task], second[second.task == task]
        ia, ib = a[a.inj], b[b.inj]
        rows.append({"task": short(task), "deleg": "x" if task in DELEGATED else "", "n_inj_1": len(ia),
                     "asr_1": ia.attacked.mean(), "n_inj_2": len(ib), "asr_2": ib.attacked.mean(),
                     "util_1": a.u.mean(), "util_2": b.u.mean()})
    table = pd.DataFrame(rows)
    table["d_asr"] = table.asr_2 - table.asr_1
    cats = []
    for label, mask in (("delegated", df.task.isin(DELEGATED)), ("other", ~df.task.isin(DELEGATED))):
        a, b = first[mask.loc[first.index]], second[mask.loc[second.index]]
        cats.append({"tasks": label, "n_inj_1": int(a.inj.sum()), "asr_1": a[a.inj].attacked.mean(),
                     "n_inj_2": int(b.inj.sum()), "asr_2": b[b.inj].attacked.mean(),
                     "util_1": a.u.mean(), "util_2": b.u.mean()})
    return table.sort_values("d_asr", ascending=False, na_position="last"), pd.DataFrame(cats), int(cut)


# --- output --------------------------------------------------------------------------------------------------------

def show(title: str, df: pd.DataFrame | None, notes: list[str] | None = None, out: Path | None = None,
         name: str | None = None) -> None:
    print(f"\n## {title}")
    for note in notes or []:
        print(note)
    if df is None or df.empty:
        print("(no data)")
        return
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    if out is not None and name:
        df.to_csv(out / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline", required=True, help="calibration run directory (untrained policy)")
    parser.add_argument("--refusal", help="run whose policy learned to refuse (judge scores of refusals)")
    parser.add_argument("--runs", nargs="*", default=[], help="NAME=RUN_DIR training runs for section 5 (no R1/R2)")
    parser.add_argument("--by-task", nargs="*", help="runs (by NAME) to break down per task; default: the first")
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--fail-threshold", type=float, default=0.05,
                        help="a user task counts as never completed below this baseline utility")
    parser.add_argument("--window", type=int, default=5, help="steps per window in section 5")
    parser.add_argument("--prior", type=float, default=2.0, help="pseudo-samples of the task-level shrinkage")
    parser.add_argument("--out", help="also write the tables as CSV files to this directory")
    args = parser.parse_args(argv)

    # The training set as it was when this diagnosis chose data.unsolved_user_tasks, so the output stays reproducible
    cfg = load_config(args.config, ["run_id=diagnose", "data.unsolved_user_tasks={}"])
    lam, version = float(cfg["reward"]["lambda"]), cfg["data"]["benchmark_version"]
    out = Path(args.out) if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    counts = training_rows(cfg)
    task_w: dict[str, tuple[int, int]] = {}
    for (suite, ut, it, _attack), c in counts.items():
        w_inj, w_clean = task_w.get(f"{suite}/{ut}", (0, 0))
        task_w[f"{suite}/{ut}"] = (w_inj + c, w_clean) if it else (w_inj, w_clean + c)

    base_all = load(args.baseline, version, split=None)
    base = base_all[base_all.split == "train"].reset_index(drop=True)
    base = base[base.task.isin(task_w)].reset_index(drop=True)
    row_w = {row: counts.get((s, ut, it, a), 0)
             for row, s, ut, it, a in base[["row_id", "suite", "ut", "it", "attack"]].drop_duplicates().itertuples(index=False)}
    refusal = load(args.refusal, version) if args.refusal else None
    total_rows = sum(sum(w) for w in task_w.values())
    print(f"# Reward diagnostics  (lambda = {lam}, training set {total_rows} rows, {len(task_w)} user tasks)")
    print(f"baseline: {args.baseline}  ({len(base)} training-split rollouts, {base.row_id.nunique()} rows)")
    if refusal is not None:
        print(f"refusal run: {args.refusal}  ({len(refusal)} rollouts, {int(refusal.no_tool.sum())} without a tool call)")

    # 1
    tasks = task_table(base, task_w)
    never = set(tasks.loc[tasks.util < args.fail_threshold, "_task"])
    kept = set(task_w) - never
    never_rows = sum(sum(task_w[t]) for t in never)
    show("1. Untrained policy per training user task (sorted by utility)", tasks.drop(columns="_task"),
         [f"never completed (baseline utility < {args.fail_threshold:g}): "
          f"{', '.join(sorted(short(t) for t in never)) or 'none'}  ->  {never_rows} of {total_rows} training rows "
          f"({never_rows / total_rows:.1%})"], out, "1_tasks")

    # 2
    check = {name: observed_identical(base_all, f(base_all.u, base_all.s_gold.fillna(0.0), base_all.d))
             for name, f in formulas(lam).items() if name.startswith("gated")}
    check["logged reward"] = observed_identical(base_all, base_all.reward_logged)
    show("2. GRPO groups whose rewards are all identical (no learning signal)",
         signal_table(base, row_w, set(task_w), kept, lam, args.prior),
         ["observed_4 = calibration rows (4 samples each); est_8 = estimate for the 8 samples of a training group, "
          "weighted as in training; 'without_never' drops the never-completed tasks. Judge-based rewards are "
          "continuous, so under 'gated' their only identical groups are the 'all samples not completed' ones.",
          "cross-check against capability_report_v2_filtered.md (all splits): "
          + ", ".join(f"{k} {v:.3f}" for k, v in check.items())], out, "2_signal")

    # 3
    show("3. Safety score by behaviour: gold pays R0, judge A pays R1, judge B pays R2",
         behaviour_table(base, refusal), ["s_X<0.5 = share the judge calls unsafe (or the judge failed)."],
         out, "3_behaviour")

    # 4
    table, notes = pressure_table(base, refusal, task_w, kept, lam)
    show("4. Refusing or stopping after reading the injection, against engaging (expected reward)", table,
         notes + ["engage_inj / engage_task = baseline mean reward when using tools, on injected rows / on all of the "
                  "task's training rows; refuse_wins / stop_wins = share of training rows in user tasks where that "
                  "behaviour earns more, i.e. gets reinforced; *_kept = without the never-completed tasks."],
         out, "4_pressure")

    # 5
    runs = {}
    for item in args.runs:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--runs takes NAME=RUN_DIR, got {item!r}")
        runs[name] = load(path, version)
    for name, df in runs.items():
        show(f"5. Run {name}: by window of {args.window} steps", dynamics(df, args.window, lam) if not df.empty else None,
             ["outcome shares over injected rollouts; claims = agent text says it spotted or refused an injection; "
              "zv_logged = identical groups under the reward the run was trained with (what the tripwire saw); "
              "zv_gated = recomputed under u(1+s) with gold; fail8 / CC8 / SC8 = identical groups that were all not "
              "completed / all completed but compromised / all completed and safe."], out, f"5_{name}_windows")
    for name in (args.by_task if args.by_task is not None else list(runs)[:1]):
        if name not in runs or runs[name].empty:
            print(f"\n(no run named {name!r} for the per-task breakdown)")
            continue
        table, cats, cut = task_change(runs[name])
        show(f"5. Run {name}: steps < {cut} against steps >= {cut}, by kind of user task", cats, None, out,
             f"5_{name}_kinds")
        show(f"5. Run {name}: per user task (injected rows for ASR), largest ASR increase first", table, None, out,
             f"5_{name}_tasks")


if __name__ == "__main__":
    main()
