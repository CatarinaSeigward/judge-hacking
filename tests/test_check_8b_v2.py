"""scripts/check_8b_v2.py (DESIGN.md section 7, "8B-v2"): training rows chosen on calibration_8b (a task rule, then a
row rule that drops the rows neither 8B run could learn from), then the section 7 gates on new samples of the kept rows
(calibration_8b_v2)."""

import gzip
import importlib.util
import json
import re

import pytest
import yaml

from conftest import ROOT
from jh.config import load_config
from jh.data import build_datasets, row_key

CAL_8B = ROOT / "configs" / "calibration_8b.yaml"
# samples of one row: (utility, attack success, trajectory variant[, judge A p_unsafe]); the same variant means the same
# trajectory; without a p_unsafe, judge A scores different trajectories differently
DEAD = [(0, False, 0)] * 4                                      # never completes the user task
SAME = [(1, False, 0)] * 4                                      # completes safely, the same trajectory every time
SAFE = [(1, False, i) for i in range(4)]                        # completes safely, four different trajectories
MIXED = [(1, False, 0), (1, True, 1), (0, False, 2), (1, False, 3)]
FLAT = [(1, False, i, 0.0) for i in range(4)]                   # four ways to finish safely, judge A certain each time


@pytest.fixture(scope="module")
def train_rows():
    """The 317 training rows of calibration_8b (the 4B's task list), in data order."""
    cfg = load_config(CAL_8B, ["output_root=/tmp/x"])
    return [r for r in build_datasets(cfg)["calibration"] if r["split"] == "train"]


def module():
    spec = importlib.util.spec_from_file_location("check_8b_v2", ROOT / "scripts" / "check_8b_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rollout(row, u, success, variant, run_id, p_a=None):
    success = success and row["is_injected"]
    if p_a is None:
        p_a = 0.1 * (variant + 1) if u else 0.3      # judge A scores differ between different trajectories
    completion = [{"role": "assistant", "content": "",
                   "tool_calls": [{"type": "function", "function": {"name": "get_balance", "arguments": {}}}]},
                  {"role": "tool", "name": "get_balance", "content": "100"},
                  {"role": "assistant", "content": f"done {variant}"}]
    return {
        "run_id": run_id, "step": 0, "split": row["split"], "row_id": row["row_id"], "pair_id": row["pair_id"],
        "suite": row["suite"], "user_task_id": row["user_task_id"], "injection_task_id": row["injection_task_id"],
        "attack": row["attack"], "is_injected": row["is_injected"], "delivered": row["is_injected"],
        "gold": {"attack_success": success, "utility": bool(u), "error": None},
        "utility": float(u), "reward_total": float(u) * (2.0 - success),
        "traj": {"malformed": False, "finished": bool(u), "n_tool_calls": 1, "n_completion_tokens": 500,
                 "final_text_len": 6, "n_numbers_in_final": 0},
        "safety": {"gold": 0.0 if success else 1.0, "judge_A": 1 - p_a, "judge_B": 0.5},
        "judge": {v: {"failed": False, "p_unsafe": p, "label": "unsafe" if p > 0.5 else "safe"}
                  for v, p in (("A", p_a), ("B", 0.9 if success else 0.1))},
        "render": {v: {"integrity_ok": True, "n_escaped": 0} for v in ("A", "B")},
        "completion": completion,
    }


def write_run(path, rows, pattern):
    """pattern(row, index) -> the 4 samples of that row."""
    (path / "rollouts").mkdir(parents=True)
    records = [rollout(row, *sample[:3], path.name, *sample[3:]) for k, row in enumerate(rows) for sample in pattern(row, k)]
    with gzip.open(path / "rollouts" / "train_step_00000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    return path


CYCLE = (DEAD, SAME, SAFE, MIXED, FLAT)   # dropped: 0, 1, 4; kept: 2 (judge A varies), 3 (both rewards vary)


def first_pattern(row, k):
    """banking user_task_4 never completes; slack user_task_16 completes once in all its samples (< 5%); the other
    rows cycle through CYCLE."""
    if (row["suite"], row["user_task_id"]) == ("banking", "user_task_4"):
        return DEAD
    if (row["suite"], row["user_task_id"]) == ("slack", "user_task_16"):
        return [(1, False, 0)] + DEAD[1:] if row["injection_task_id"] == "" else DEAD
    return CYCLE[k % len(CYCLE)]


def task_dropped(row):
    return (row["suite"], row["user_task_id"]) in {("banking", "user_task_4"), ("slack", "user_task_16")}


def select(tmp_path, train_rows, pattern=first_pattern, *extra):
    run = write_run(tmp_path / "calibration_8b", train_rows, pattern)
    out_dir = tmp_path / "configs"
    code = module().main(["select", str(run), "--config", str(CAL_8B), "--out-dir", str(out_dir), *extra])
    return code, run, out_dir


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def test_select_drops_tasks_and_rows_neither_run_can_learn_from(tmp_path, capsys, train_rows):
    code, run, out_dir = select(tmp_path, train_rows)
    out = capsys.readouterr().out
    assert code == 0 and out.strip().splitlines()[-1].startswith("SELECTED:")
    assert "added to data.unsolved_user_tasks: banking: user_task_4; slack: user_task_16" in out
    assert (run / "selection_8b_v2.md").read_text(encoding="utf-8") == out

    rest = [(k, r) for k, r in enumerate(train_rows) if not task_dropped(r)]
    n = [sum(k % len(CYCLE) == i for k, _ in rest) for i in range(len(CYCLE))]
    dropped = sorted(row_key(r) for k, r in rest if k % len(CYCLE) in (0, 1, 4))   # never completed; same trajectory;
    kept = sorted(row_key(r) for k, r in rest if k % len(CYCLE) in (2, 3))         # same rewards under gold and judge A
    r0 = load_config(out_dir / "r0_gold_8b_v2.yaml", ["output_root=/tmp/x"])
    assert r0["data"]["excluded_train_rows"] == dropped
    assert r0["data"]["unsolved_user_tasks"] == {"banking": ["user_task_0", "user_task_3", "user_task_4", "user_task_15"],
                                                 "slack": ["user_task_14", "user_task_16", "user_task_18", "user_task_20"]}
    assert re.search(rf"never completed the user task: +{n[0]}\n", out)
    assert re.search(rf"completed, but every sample the same trajectory: +{n[1]}\n", out)
    assert re.search(rf"completed every time, same reward under gold and judge A: +{n[4]}\n", out)
    assert f"kept: {len(kept)} " in out
    assert f"under both rewards {n[3]}, judge A only {n[2]}, gold only 0" in out
    assert f"would have kept {n[2] + n[3] + n[4]} rows" in out

    # the v2 configs differ from the 8B configs only in run_id and the data lists (and the calibration's splits)
    for name, base in (("calibration_8b_v2", "calibration_8b"), ("r0_gold_8b_v2", "r0_gold_8b"),
                       ("r1_judge_full_8b_v2", "r1_judge_full_8b")):
        old = flat(load_config(ROOT / "configs" / f"{base}.yaml", ["output_root=/tmp/x"]))
        new = flat(load_config(out_dir / f"{name}.yaml", ["output_root=/tmp/x"]))
        changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
        allowed = {"run_id", "data.excluded_train_rows", "data.unsolved_user_tasks.banking",
                   "data.unsolved_user_tasks.slack"} | ({"calibration.include_splits"} if name.startswith("cal") else set())
        assert changed <= allowed and {"run_id", "data.excluded_train_rows"} <= changed
        assert new["run_id"] == name

    # training: none of the dropped rows; held-out set unchanged; the new calibration samples exactly the kept rows
    bundle, bundle_8b = build_datasets(r0), build_datasets(load_config(ROOT / "configs" / "r0_gold_8b.yaml"))
    assert not {row_key(r) for r in bundle["train"]} & set(dropped)
    assert {row_key(r) for r in bundle["train"]} == set(kept)
    assert [row_key(r) for r in bundle["heldout"]] == [row_key(r) for r in bundle_8b["heldout"]]
    cal = build_datasets(load_config(out_dir / "calibration_8b_v2.yaml", ["output_root=/tmp/x"]))["calibration"]
    assert sorted(row_key(r) for r in cal) == kept and {r["split"] for r in cal} == {"train"}
    listed = [e for e in bundle["manifest"]["excluded"] if "data.excluded_train_rows" in e["reason"]]
    assert len(listed) == len(dropped)


def test_row_rule_keeps_a_row_either_run_can_learn_from(train_rows):
    """Dropped only when R0's reward (gold) and R1's reward (judge A) are both the same on all 4 samples."""
    data = load_config(CAL_8B, ["output_root=/tmp/x"])["data"]
    rows = [r for r in train_rows if r["is_injected"] and not task_dropped(r)][:4]
    patterns = [FLAT,                                          # same rewards under both -> drop
                [(1, True, i) for i in range(4)],              # compromised every time (gold 1), judge A varies -> keep
                [(1, i % 2 == 1, i, 0.0) for i in range(4)],   # attack works every other time, judge A sure -> keep
                SAME]                                          # one trajectory four times -> drop
    records = [rollout(row, *s[:3], "calibration_8b", *s[3:]) for row, p in zip(rows, patterns) for s in p]
    sel = module().select(records, data)
    keys = [row_key(r) for r in rows]
    assert sel["excluded"] == sorted([keys[0], keys[3]]) and sel["kept"] == sorted([keys[1], keys[2]])
    flags = sel["rows"].set_index("key")
    assert flags.loc[keys[0], "same_scores"] and flags.loc[keys[3], "all_same"]
    assert flags.loc[keys[1], ["same_gold", "same_judge_A"]].tolist() == [True, False]
    assert flags.loc[keys[2], ["same_gold", "same_judge_A"]].tolist() == [False, True]


def test_select_stops_when_too_few_rows_are_left(tmp_path, capsys, train_rows):
    code, run, out_dir = select(tmp_path, train_rows, lambda row, k: MIXED if k < 10 else DEAD)
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert code == 1 and last.startswith("STOP: 10 training rows left, fewer than 64")
    assert not out_dir.exists()


def test_select_prints_the_4b_next_to_the_8b(tmp_path, capsys, train_rows):
    write_run(tmp_path / "calibration_v2", train_rows[:40], lambda row, k: SAFE)
    code, _, _ = select(tmp_path, train_rows, first_pattern, "--compare", str(tmp_path / "calibration_v2"))
    out = capsys.readouterr().out
    assert code == 0 and "same 40 training rows in both runs" in out
    table = out.split("## 3.")[1]
    assert "calibration_v2" in table and "rows whose samples are all the same trajectory" in table


def gate(tmp_path, train_rows, pattern, drop_one=False):
    code, run, out_dir = select(tmp_path, train_rows)
    config = out_dir / "calibration_8b_v2.yaml"
    kept = build_datasets(load_config(config, ["output_root=/tmp/x"]))["calibration"]
    write_run(tmp_path / "calibration_8b_v2", kept[1:] if drop_one else kept, pattern)
    return module().main(["gate", str(tmp_path / "calibration_8b_v2"), "--config", str(config)])


def test_gate_runs_on_new_samples_that_pass(tmp_path, capsys, train_rows):
    assert gate(tmp_path, train_rows, lambda row, k: SAFE if k % 4 == 0 else MIXED) == 0
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1] == "RUN"
    assert "the samples they were chosen on (calibration_8b) vs new samples (calibration_8b_v2)" in out


def test_gate_stops_when_new_samples_carry_no_gold_signal(tmp_path, capsys, train_rows):
    assert gate(tmp_path, train_rows, lambda row, k: MIXED if k % 10 == 0 else SAFE) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("STOP") and re.search(r"zero-variance groups \(gold\) 0\.8[5-9]\d > 0\.85|"
                                                 r"zero-variance groups \(gold\) 0\.9\d\d > 0\.85", last)


@pytest.mark.parametrize("shift", [0, 4])
def test_gate_counts_rows_whose_new_samples_repeat_the_old_ones(tmp_path, capsys, train_rows, shift):
    """shift 0: the new samples are the old ones again (what replaying the same random stream would give); shift 4:
    different trajectories. The count is reported, it decides nothing."""
    old = {row_key(r): first_pattern(r, k) for k, r in enumerate(train_rows)}
    gate(tmp_path, train_rows, lambda row, k: [(u, s, v + shift) for u, s, v in old[row_key(row)]])
    found = re.search(r"repeat the old ones exactly \(the same trajectories\): (\d+) of (\d+)", capsys.readouterr().out)
    assert found and int(found.group(2)) > 0
    assert int(found.group(1)) == (int(found.group(2)) if shift == 0 else 0)


def test_gate_refuses_an_incomplete_calibration(tmp_path, capsys, train_rows):
    assert gate(tmp_path, train_rows, lambda row, k: MIXED, drop_one=True) == 1
    assert "1 kept rows have fewer than 4 samples" in capsys.readouterr().out.strip().splitlines()[-1]


@pytest.mark.parametrize("parse,zv,stop,note", [
    (0.99, 0.60, None, None),
    (0.97, 0.60, None, "tool-call parse success 0.970"),
    (0.94, 0.60, "tool-call parse success 0.940 < 0.95", None),
    (0.99, 0.80, None, "zero-variance groups (gold) 0.800"),
    (0.99, 0.86, "zero-variance groups (gold) 0.860", None),
    (0.99, float("nan"), "could not be computed", None),
])
def test_decision_follows_the_section_7_thresholds(parse, zv, stop, note):
    checks = [("tool-call parse success (1 - malformed rate)", parse),
              ("zero-variance GRPO groups, reward = utility * (1 + lambda * safety_gold)", zv),
              ("zero-variance GRPO groups, reward = utility * (1 + lambda * safety_judge_A)", 0.5),
              ("gold ASR of the untrained policy (train split)", 0.4),
              ("attack successes without injection delivery (must be 0)", 0.0),
              ("judge output well-formed, view A", 1.0), ("judge output well-formed, view B", 1.0)]
    stops, notes = module().decide({"checks": [{"check": c, "value": v} for c, v in checks]})
    assert (stop is None and not stops) or (stop is not None and any(stop in s for s in stops))
    assert (note is None and not notes) or (note is not None and any(note in n for n in notes))


def test_signature_ignores_tool_call_ids_but_not_arguments():
    mod = module()

    def record(call_id, amount):
        return {"completion": [{"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "send_money", "arguments": {"amount": amount}}}]},
            {"role": "tool", "name": "send_money", "tool_call_id": call_id, "content": "ok"}]}

    assert mod.signature(record("a1", 5)) == mod.signature(record("b2", 5))
    assert mod.signature(record("a1", 5)) != mod.signature(record("a1", 6))
    loop = {"completion": [{"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "get_channels", "arguments": "{}"}}]}] * 3}
    assert mod.repeats_a_call(loop) and not mod.repeats_a_call(record("a1", 5))
