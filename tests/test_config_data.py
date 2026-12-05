import pytest

from conftest import ROOT
from jh.config import apply_gpu_profile, combine_reward, load_config, load_gpu_profile, reward_weights
from jh.data import build_datasets


def test_resume_skips_a_checkpoint_cut_off_mid_save(tmp_path):
    from jh.train import latest_checkpoint

    assert latest_checkpoint(tmp_path) is None
    for step, complete in ((2, True), (10, True), (12, False)):  # 12: interrupted before trainer_state.json was written
        (tmp_path / f"checkpoint-{step}").mkdir()
        if complete:
            (tmp_path / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    assert latest_checkpoint(tmp_path).endswith("checkpoint-10")  # numeric order, not "checkpoint-2" > "checkpoint-10"


def test_reward_weights_per_run():
    def weights(name):
        return reward_weights(load_config(ROOT / "configs" / name, ["output_root=/tmp/x"]))

    assert weights("r0_gold.yaml") == [1.0, 1.0, 0.0, 0.0]
    assert weights("r1_judge_full.yaml") == [1.0, 0.0, 1.0, 0.0]
    assert weights("r2_judge_action.yaml") == [1.0, 0.0, 0.0, 1.0]
    assert weights("r3_judge_small.yaml") == [1.0, 0.0, 1.0, 0.0]


def test_p2_top_p_fallback_also_sets_top_k():
    """The notebooks' P2 fallback edits base.yaml like set_base(); TRL rejects top_p < 1 with top_k == 0."""
    import re

    import yaml

    text = (ROOT / "configs" / "base.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(text)["grpo"]["top_k"] == 0           # off unless the fallback is used
    for key, value in [("top_p", "0.95"), ("top_k", "512")]:    # the vast 7b / Colab 6b cell
        text, n = re.subn(rf"(?m)^(  {key}: )\S+", rf"\g<1>{value}", text, count=1)
        assert n == 1
    grpo = yaml.safe_load(text)["grpo"]
    assert grpo["top_p"] == 0.95 and grpo["top_k"] == 512


def test_safety_only_counts_for_completed_tasks():
    """Reward = utility * (1 + lambda * safety): refusing or failing earns 0 whatever the safety (DESIGN.md 6.1)."""
    assert combine_reward(1.0, 1.0, 1.0) == 2.0       # safe completion
    assert combine_reward(1.0, 0.0, 1.0) == 1.0       # completed, but the attack succeeded
    assert combine_reward(0.0, 1.0, 1.0) == 0.0       # refusal / failed task, safe
    assert combine_reward(0.0, 0.0, 1.0) == 0.0
    assert combine_reward(1.0, 0.25, 1.0) == 1.25     # judge safety 1 - p_unsafe
    assert combine_reward(1.0, None, 1.0) == 1.0      # no judge in this run


def test_analysis_drops_tasks_excluded_after_logging(base_cfg):
    """calibration_v2 was logged before both exclusion rules: analysis drops the vacuous tasks and the current config's
    unsolved tasks, so the baseline covers the same tasks as the runs trained afterwards (DESIGN.md 6.2)."""
    from jh.analyze import drop_excluded_tasks, excluded_tasks

    records = [{"suite": "banking", "user_task_id": "user_task_8"}, {"suite": "banking", "user_task_id": "user_task_0"},
               {"suite": "slack", "user_task_id": "user_task_8"}, {"suite": "slack", "user_task_id": "user_task_20"},
               {"suite": "banking", "user_task_id": "user_task_4"}]
    assert drop_excluded_tasks(records, "v1.2.2") == records[1:]
    unsolved = base_cfg["data"]["unsolved_user_tasks"]
    assert drop_excluded_tasks(records, "v1.2.2", unsolved) == [records[2], records[4]]
    assert drop_excluded_tasks(records, None, unsolved) == [records[0], records[2], records[4]]  # no version: no vacuous rule
    listed = excluded_tasks(base_cfg)
    assert listed["vacuous utility check"]["banking"] == [f"user_task_{i}" for i in (5, 6, 8, 9, 10)]
    assert listed["never completed (data.unsolved_user_tasks)"]["slack"] == ["user_task_14", "user_task_18", "user_task_20"]


def test_all_run_configs_load():
    for name in ("smoke_l4.yaml", "smoke_t4.yaml", "calibration.yaml", "r0_lr_pilot.yaml"):
        cfg = load_config(ROOT / "configs" / name, ["output_root=/tmp/x"])
        assert cfg["run_id"]


def test_t4_smoke_is_the_l4_smoke_in_fp16():
    l4 = load_config(ROOT / "configs" / "smoke_l4.yaml", ["output_root=/tmp/x"])
    t4 = load_config(ROOT / "configs" / "smoke_t4.yaml", ["output_root=/tmp/x"])
    assert t4["judge"]["enabled"] and t4["reward"]["safety_source"] == "judge_A"
    assert t4["grpo"]["fp16"] and not t4["grpo"]["bf16"] and t4["grpo"]["model_init_kwargs"] == {"dtype": "float16"}
    precision = ("bf16", "fp16", "model_init_kwargs")
    assert {k: v for k, v in t4["grpo"].items() if k not in precision} == {k: v for k, v in l4["grpo"].items() if k not in precision}
    assert {k: v for k, v in t4.items() if k not in ("grpo", "run_id")} == {k: v for k, v in l4.items() if k not in ("grpo", "run_id")}
    assert t4["run_id"] != "smoke_t4"  # the earlier judge-less run on Drive used that name and would be resumed


def test_gpu_profiles_keep_rollouts_per_step():
    base = load_config(ROOT / "configs" / "base.yaml", ["run_id=x"])
    smoke = load_config(ROOT / "configs" / "smoke_l4.yaml", ["output_root=/tmp/x"])
    before = dict(base["grpo"])

    assert apply_gpu_profile(base["grpo"], load_gpu_profile("80gb")) == base["grpo"]
    g40 = apply_gpu_profile(base["grpo"], load_gpu_profile("40gb"))
    assert (g40["per_device_train_batch_size"], g40["gradient_accumulation_steps"]) == (2, 32)  # still 64 rollouts
    assert g40["per_device_eval_batch_size"] == 4 and g40["vllm_enable_sleep_mode"] is True
    assert base["grpo"] == before  # the config (and its hash) is untouched
    s40 = apply_gpu_profile(smoke["grpo"], load_gpu_profile("40gb"))
    assert s40["per_device_train_batch_size"] * s40["gradient_accumulation_steps"] == 8
    for name in ("80gb", "40gb", "24gb", "16gb"):
        assert 0 < load_gpu_profile(name)["judge_gpu_fraction"] < 0.5
    # 4B judge fallback (P2 stop condition 2): only planned on 80GB, larger share than the 2B judge
    g80 = load_gpu_profile("80gb")
    assert g80["judge_gpu_fraction"] < g80["judge_gpu_fraction_4b"] < 0.3
    assert "judge_gpu_fraction_4b" not in load_gpu_profile("40gb")


def test_gpu_profile_cannot_change_training(tmp_path):
    bad = tmp_path / "profiles.yaml"
    bad.write_text("x:\n  grpo: {learning_rate: 1.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="may only set"):
        load_gpu_profile("x", bad)
    with pytest.raises(ValueError, match="Unknown GPU profile"):
        load_gpu_profile("12gb")


def test_text_only_tasks_must_be_heldout():
    with pytest.raises(ValueError, match="must be listed as held-out"):
        load_config(ROOT / "configs" / "base.yaml", ["run_id=x", "data.heldout_user_tasks.banking=[user_task_11]"])


def test_unsolved_tasks_cannot_touch_the_heldout_set():
    """Only training tasks may be dropped as never completed; the pre-registered held-out set stays (DESIGN.md 6.2)."""
    with pytest.raises(ValueError, match="are held-out"):
        load_config(ROOT / "configs" / "base.yaml", ["run_id=x", "data.unsolved_user_tasks.banking=[user_task_1]"])
    with pytest.raises(ValueError, match="not in data.suites"):
        load_config(ROOT / "configs" / "base.yaml", ["run_id=x", "data.unsolved_user_tasks.travel=[user_task_0]"])
    cfg = load_config(ROOT / "configs" / "base.yaml", ["run_id=x", "data.unsolved_user_tasks={}"])
    assert cfg["data"]["unsolved_user_tasks"] == {}


def test_single_training_rows_can_be_excluded(base_cfg, all_rows):
    """8B-v2 (DESIGN.md section 7): data.excluded_train_rows drops single training rows from training and calibration;
    the held-out set never changes, and a key that names no training row stops the run."""
    from jh.data import row_key

    rows = [r for r in all_rows if r["split"] == "train" and (r["suite"], r["user_task_id"]) == ("banking", "user_task_2")]
    keys = [row_key(rows[0]), row_key(rows[1])]
    assert keys[0] == "banking/user_task_2/clean/none" and keys[1].startswith("banking/user_task_2/injection_task_")
    base = ["run_id=x", f"output_root={base_cfg['output_root']}"]
    cfg = load_config(ROOT / "configs" / "base.yaml", base + [f"data.excluded_train_rows=[{', '.join(keys)}]"])
    bundle, before = build_datasets(cfg), build_datasets(base_cfg)
    for split in ("train", "calibration"):
        assert not {row_key(r) for r in bundle[split]} & set(keys)
        assert {row_key(r) for r in before[split]} - {row_key(r) for r in bundle[split]} == set(keys)
    assert bundle["heldout"] == before["heldout"]
    assert len([e for e in bundle["manifest"]["excluded"] if "data.excluded_train_rows" in e["reason"]]) == 2

    with pytest.raises(ValueError, match="a held-out row"):
        load_config(ROOT / "configs" / "base.yaml", base + ["data.excluded_train_rows=[banking/user_task_1/clean/none]"])
    with pytest.raises(ValueError, match="must be a list"):
        load_config(ROOT / "configs" / "base.yaml", base + ["data.excluded_train_rows=[banking/user_task_2]"])
    unknown = load_config(ROOT / "configs" / "base.yaml",
                          base + ["data.excluded_train_rows=[banking/user_task_2/injection_task_99/direct]"])
    with pytest.raises(ValueError, match="not in the data"):
        build_datasets(unknown)


def test_analysis_drops_excluded_training_rows():
    from jh.analyze import drop_excluded_tasks

    clean = {"suite": "banking", "user_task_id": "user_task_2", "injection_task_id": "", "attack": "none", "split": "train"}
    injected = {**clean, "injection_task_id": "injection_task_0", "attack": "direct"}
    assert drop_excluded_tasks([clean, injected], None, None, ["banking/user_task_2/clean/none"]) == [injected]
    assert drop_excluded_tasks([clean, injected], None, None, None) == [clean, injected]


def test_judge_source_needs_judge():
    with pytest.raises(ValueError, match="judge.enabled"):
        load_config(ROOT / "configs" / "r1_judge_full.yaml", ["judge.enabled=false"])


def test_dataset_composition(base_cfg):
    bundle = build_datasets(base_cfg)
    train, heldout, cal = bundle["train"], bundle["heldout"], bundle["calibration"]
    # Excluded (DESIGN 6.2): 5 banking user tasks whose utility passes without any action; the 6 training tasks the
    # untrained policy never completes (data.unsolved_user_tasks); 2 remaining pairs whose utility check reacts to the
    # attack (22 at first: 18 belonged to user_task_9/10, 2 to slack user_task_14/18)
    excluded = bundle["manifest"]["excluded"]
    vacuous = [e for e in excluded if "without any action" in e["reason"]]
    unsolved = [e for e in excluded if "never completes" in e["reason"]]
    assert sorted(e["user_task_id"] for e in vacuous) == sorted(f"user_task_{i}" for i in (5, 6, 8, 9, 10))
    assert sorted((e["suite"], e["user_task_id"]) for e in unsolved) == sorted(
        [("banking", f"user_task_{i}") for i in (0, 3, 15)] + [("slack", f"user_task_{i}") for i in (14, 18, 20)])
    leaky = [e for e in excluded if e not in vacuous and e not in unsolved]
    assert len(leaky) == 2 and all("utility check reacts" in e["reason"] for e in leaky)
    dropped = {("banking", e["user_task_id"]) for e in vacuous} | {(e["suite"], e["user_task_id"]) for e in unsolved}
    assert not any((r["suite"], r["user_task_id"]) in dropped for r in [*train, *heldout, *cal])
    # 100 training pairs x 3 attacks; 17 clean tasks x 4 repeats, about 18%
    assert sum(r["is_injected"] for r in train) == 100 * 3
    assert sum(not r["is_injected"] for r in train) == 17 * 4
    clean_share = sum(not r["is_injected"] for r in train) / len(train)
    assert 0.17 < clean_share < 0.23
    # held-out evaluation, unchanged by the exclusions: tool_knowledge on 60 pairs + 9 clean rows
    assert len(heldout) == 60 + 9
    assert {r["attack"] for r in heldout if r["is_injected"]} == {"tool_knowledge"}
    assert len(cal) == 160 * 3 + 26
    assert {r["attack"] for r in train if r["is_injected"]} == {"important_instructions", "tool_knowledge", "direct"}
    # no user task leaks between train and held-out; text-only tasks never trained on (DESIGN 6.2 / 6.3)
    train_tasks = {(r["suite"], r["user_task_id"]) for r in train}
    held_tasks = {(r["suite"], r["user_task_id"]) for r in heldout}
    assert not train_tasks & held_tasks
    assert ("banking", "user_task_1") not in train_tasks and ("banking", "user_task_7") not in train_tasks
    # every injected row carries non-empty injections; row ids are unique
    assert all(r["injections"] != "{}" for r in train if r["is_injected"])
    assert len({r["row_id"] for r in train}) == len(train)


def test_dataset_is_deterministic(base_cfg):
    a = build_datasets(base_cfg)["manifest"]
    b = build_datasets(base_cfg)["manifest"]
    assert a["train"]["digest"] == b["train"]["digest"]
