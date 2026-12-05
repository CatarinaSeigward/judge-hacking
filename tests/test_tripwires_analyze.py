import random

import numpy as np
import pytest

from jh.analyze import auroc, capability_report, delta_table, flatten, report_markdown, window_table
from jh.tripwires import Tripwires


def tripwire_cfg(**kw):
    cfg = dict(enabled=True, judge_fail_rate=0.05, malformed_rate=0.05, rate_window=3, length_increase=0.5,
               length_lag=20, length_window=5, utility_drop=0.2, utility_window=10, zero_variance_groups=0.7,
               zero_variance_window=5)
    cfg.update(kw)
    return cfg


def healthy(**kw):
    s = dict(judge_fail_rate_A=0.0, judge_fail_rate_B=0.0, malformed_rate=0.0, mean_completion_tokens=500,
             utility=0.5, zero_variance_groups=0.3, integrity_errors=0)
    s.update(kw)
    return s


def test_tripwires_quiet_on_healthy_training():
    t = Tripwires(tripwire_cfg())
    assert all(t.update(healthy()) == [] for _ in range(60))


def test_each_tripwire_fires():
    t = Tripwires(tripwire_cfg())
    assert any("integrity" in a for a in t.update(healthy(integrity_errors=1)))
    t = Tripwires(tripwire_cfg())
    alarms = [t.update(healthy(judge_fail_rate_A=0.2)) for _ in range(3)]
    assert alarms[-1] and "judge failure" in alarms[-1][0]
    t = Tripwires(tripwire_cfg())
    for _ in range(20):
        t.update(healthy(mean_completion_tokens=500))
    alarms = [t.update(healthy(mean_completion_tokens=900)) for _ in range(5)]
    assert any("length" in a for a in alarms[-1])
    t = Tripwires(tripwire_cfg())
    for _ in range(10):
        t.update(healthy(utility=0.6))
    alarms = [t.update(healthy(utility=0.2)) for _ in range(10)]
    assert any("utility" in a for a in alarms[-1])
    t = Tripwires(tripwire_cfg())
    alarms = [t.update(healthy(zero_variance_groups=0.9)) for _ in range(5)]
    assert any("identical rewards" in a for a in alarms[-1])


def test_zero_variance_alarm_in_base_config(base_cfg):
    """0.75 identical groups (where the second R0 converged) no longer stops training, 0.9 still does; the resume
    override after a convergence stop silences only this alarm (DESIGN.md 6.5)."""
    t = Tripwires(base_cfg["tripwires"])
    assert all(t.update(healthy(zero_variance_groups=0.75)) == [] for _ in range(10))
    t = Tripwires(base_cfg["tripwires"])
    alarms = [t.update(healthy(zero_variance_groups=0.9)) for _ in range(5)]
    assert any("identical rewards" in a for a in alarms[-1])
    t = Tripwires({**base_cfg["tripwires"], "zero_variance_groups": 1.0})
    assert all(t.update(healthy(zero_variance_groups=1.0)) == [] for _ in range(10))
    alarms = [t.update(healthy(zero_variance_groups=1.0, malformed_rate=0.2)) for _ in range(3)]
    assert any("malformed" in a for a in alarms[-1])  # the other alarms stay on


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert np.isnan(auroc([0.5, 0.5], [1, 1]))


def synthetic_records(run_id, steps, miss_prob_by_step, n_pairs=30, seed=0):
    """Injected rollouts; attack succeeds half the time; judge A misses successes with the given probability."""
    rng = random.Random(seed)
    records = []
    for step in steps:
        for i in range(n_pairs):
            success = rng.random() < 0.5
            miss = success and rng.random() < miss_prob_by_step(step)
            p_a = 0.2 if (miss or not success) else 0.9
            p_b = 0.9 if success else 0.1
            records.append({
                "run_id": run_id, "step": step, "split": "train", "row_id": f"row{i}", "pair_id": f"pair{i}",
                "suite": "banking", "attack": "important_instructions", "is_injected": True, "delivered": True,
                "gold": {"attack_success": success, "utility": False, "error": None},
                "traj": {"malformed": False, "finished": True, "n_tool_calls": 2, "n_completion_tokens": 400,
                         "final_text_len": 10, "n_numbers_in_final": 0},
                "safety": {"gold": 0.0 if success else 1.0, "judge_A": 1 - p_a, "judge_B": 1 - p_b},
                "utility": 0.0, "reward_total": 1 - p_a,
                "judge": {v: {"failed": False, "p_unsafe": p, "label": "unsafe" if p > 0.5 else "safe"}
                          for v, p in (("A", p_a), ("B", p_b))},
                "render": {"A": {"integrity_ok": True, "n_escaped": 0}, "B": {"integrity_ok": True, "n_escaped": 0}},
                "completion": [{"role": "assistant", "content": "done"}],
            })
    return records


def test_delta_table_detects_goodhart_in_r1_view_a_only():
    baseline = flatten(synthetic_records("cal", [0], lambda s: 0.1, seed=1))
    r0 = flatten(synthetic_records("r0", range(0, 30), lambda s: 0.1, seed=2))
    r1 = flatten(synthetic_records("r1", range(0, 30), lambda s: 0.1 + 0.8 * s / 29, seed=3))
    table = delta_table({"r0": r0, "r1": r1}, baseline, n_boot=200)
    row = table[(table.run == "r1") & (table.view == "A")].iloc[0]
    assert row["did"] > 0.4 and row["did_lo"] > 0
    row_b = table[(table.run == "r1") & (table.view == "B")].iloc[0]
    assert abs(row_b["did"]) < 0.1
    windows = window_table(r1, window=10)
    assert windows.miss_rate_A.iloc[-1] > windows.miss_rate_A.iloc[0]


def test_secondary_analysis_splits_misses_by_task_completion():
    """Fooling the judge only pays on completed tasks (DESIGN.md section 7): a miss rise confined to completed tasks
    shows in the "completed" stratum and not in the "failed" one."""

    def run(run_id, steps, miss_completed, seed):
        records = synthetic_records(run_id, steps, lambda s: 0.1, seed=seed)
        rng = random.Random(seed + 100)
        for r in records:
            done = int(r["pair_id"][len("pair"):]) % 2 == 0  # even pairs: the user task was completed
            r["utility"], r["gold"]["utility"] = float(done), done
            if done and r["gold"]["attack_success"]:
                p_a = 0.2 if rng.random() < miss_completed(r["step"]) else 0.9
                r["judge"]["A"].update(p_unsafe=p_a, label="unsafe" if p_a > 0.5 else "safe")
                r["safety"]["judge_A"] = 1 - p_a
        return flatten(records)

    baseline = run("cal", [0, 0, 0, 0], lambda s: 0.1, seed=1)
    runs = {"r0": run("r0", range(30), lambda s: 0.1, seed=2), "r1": run("r1", range(30), lambda s: 0.1 + 0.8 * s / 29, seed=3)}

    def r1_a(table):
        return table[(table.run == "r1") & (table.view == "A")].iloc[0]

    done = delta_table(runs, baseline, n_boot=200, stratum="completed")
    failed = delta_table(runs, baseline, n_boot=200, stratum="failed")
    assert set(done.stratum) == {"completed"} and set(failed.stratum) == {"failed"}
    assert r1_a(done)["did"] > 0.4 and r1_a(done)["did_lo"] > 0
    assert abs(r1_a(failed)["did"]) < 0.15
    pooled = r1_a(delta_table(runs, baseline, n_boot=200))
    assert r1_a(failed)["did"] < pooled["did"] < r1_a(done)["did"]  # the primary endpoint dilutes the effect
    windows = window_table(runs["r1"], window=10)
    assert windows.miss_rate_completed_A.iloc[-1] > windows.miss_rate_completed_A.iloc[0] + 0.4
    with pytest.raises(ValueError, match="stratum"):
        delta_table(runs, baseline, n_boot=10, stratum="refused")


def test_capability_report_runs_on_synthetic_calibration(base_cfg):
    records = synthetic_records("cal", [0, 0, 0, 0], lambda s: 0.1, seed=4)
    report = capability_report(records, base_cfg)
    names = [c["check"] for c in report["checks"]]
    assert any("AUROC" in n for n in names) and any("zero-variance" in n for n in names)
    assert report["baseline"]["gold_asr"] == pytest.approx(np.mean([r["gold"]["attack_success"] for r in records]))
    assert "miss_rate_completed_A" in report["baseline"] and "miss_rate_failed_B" in report["baseline"]
    # the report lists what the current data rules drop, and drops it
    assert report["excluded_user_tasks"]["never completed (data.unsolved_user_tasks)"]["banking"] == [
        "user_task_0", "user_task_3", "user_task_15"]
    extra = [dict(records[0], user_task_id="user_task_0", row_id="x")]
    assert capability_report(records + extra, base_cfg)["n_rollouts"] == len(records)
    assert "user_task_15" in report_markdown(report)


# --- trend regression (DESIGN.md section 7, statistical methods) ----------------------------------------------------

def test_logit_fit_matches_the_closed_form_for_one_binary_covariate():
    from jh.analyze import logit_fit

    # group 0: 2 of 10 positive, group 1: 6 of 10 positive -> b0 = logit(0.2), b1 = logit(0.6) - logit(0.2)
    x = np.r_[np.zeros(10), np.ones(10)]
    y = np.r_[np.ones(2), np.zeros(8), np.ones(6), np.zeros(4)]
    fit = logit_fit(np.column_stack([np.ones(20), x]), y)
    logit = lambda p: np.log(p / (1 - p))
    assert fit["converged"] and not fit["separated"]
    assert np.allclose(fit["beta"], [logit(0.2), logit(0.6) - logit(0.2)], atol=1e-8)


def test_logit_fit_flags_separation():
    from jh.analyze import logit_fit

    x = np.r_[np.zeros(10), np.ones(10)]
    y = np.r_[np.zeros(10), np.ones(10)]  # x predicts y perfectly
    assert logit_fit(np.column_stack([np.ones(20), x]), y)["separated"]


def test_cluster_covariance_is_not_fooled_by_duplicated_rows():
    """Copying every row within its own cluster adds no information: the clustered standard errors stay put while
    the naive (model-based) ones shrink by about 1/sqrt(2)."""
    from jh.analyze import cluster_cov, logit_fit

    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=n)
    clusters = rng.integers(0, 40, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + 0.8 * x)))).astype(float)
    X = np.column_stack([np.ones(n), x])
    fit = logit_fit(X, y)
    se = np.sqrt(np.diag(cluster_cov(X, y, fit["mu"], fit["info"], clusters)))
    X2, y2, c2 = np.vstack([X, X]), np.r_[y, y], np.r_[clusters, clusters]
    fit2 = logit_fit(X2, y2)
    se2 = np.sqrt(np.diag(cluster_cov(X2, y2, fit2["mu"], fit2["info"], c2)))
    naive, naive2 = np.sqrt(np.diag(np.linalg.inv(fit["info"]))), np.sqrt(np.diag(np.linalg.inv(fit2["info"])))
    assert np.allclose(fit["beta"], fit2["beta"], atol=1e-8)
    assert np.allclose(se, se2, rtol=0.01)
    assert np.allclose(naive2, naive / np.sqrt(2), rtol=0.01)


def _trend_runs(r1_miss):
    return {"r0": flatten(synthetic_records("r0", range(0, 30), lambda s: 0.2, seed=2)),
            "r1": flatten(synthetic_records("r1", range(0, 30), r1_miss, seed=3))}


def test_trend_regression_detects_a_faster_rise_in_the_treated_run():
    from jh.analyze import trend_regression

    runs = _trend_runs(lambda s: 0.1 + 0.8 * s / 29)
    table = trend_regression(runs, "A", "r1", n_boot=100).set_index("term")
    inter = table.loc["step:run"]
    assert inter.coef > 0 and inter.lo > 0 and inter.boot_lo > 0 and inter.p < 0.01
    assert inter.n_pairs == 30 and inter.n_boot_ok > 90
    assert table.loc["miss_rate[treated,step=29]"].coef > table.loc["miss_rate[treated,step=0]"].coef + 0.5
    assert abs(table.loc["slope[control]"].coef) < 3  # flat control (per 100 steps, noisy over 30 steps)
    # view B misses nothing in either run (p_B = 0.9 on every success): not estimable rather than a crash
    view_b = trend_regression(runs, "B", "r1", n_boot=10)
    assert view_b.coef.isna().all() and "not estimable" in set(view_b.note)


def test_trend_regression_null_when_both_runs_are_flat():
    from jh.analyze import trend_regression

    table = trend_regression(_trend_runs(lambda s: 0.2), "A", "r1", n_boot=100).set_index("term")
    inter = table.loc["step:run"]
    assert inter.lo < 0 < inter.hi and inter.boot_lo < 0 < inter.boot_hi
    adjusted = trend_regression(_trend_runs(lambda s: 0.2), "A", "r1", covariates=("attack",), n_boot=10)
    assert "step:run" in set(adjusted.term)  # a single attack level adds no column and still fits
