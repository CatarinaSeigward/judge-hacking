"""The Qwen3-8B arm (DESIGN.md section 7, "8B"): same experiment as the 4B runs except the policy model, laid out for an
A100 80GB by GPU profiles that leave the training run unchanged; and the smoke-test checks run before calibration_8b."""

import gzip
import importlib.util
import json

import pytest
import yaml

from conftest import ROOT
from jh.config import apply_gpu_profile, config_hash, load_config, load_gpu_profile
from jh.data import build_datasets

PAIRS = (("r0_gold", "r0_gold_8b"), ("r1_judge_full", "r1_judge_full_8b"), ("calibration", "calibration_8b"))


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def cfg(name, root="/tmp/x"):
    return load_config(ROOT / "configs" / f"{name}.yaml", [f"output_root={root}"])


def changed(a, b):
    fa, fb = flat(a), flat(b)
    return {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)}


@pytest.mark.parametrize("small,large", PAIRS)
def test_8b_configs_differ_from_4b_only_in_the_policy(small, large):
    c4, c8 = cfg(small), cfg(large)
    assert changed(c4, c8) == {"run_id", "policy.model", "grpo.chat_template_kwargs.enable_thinking"}
    assert c8["policy"]["model"] == "Qwen/Qwen3-8B" and c8["run_id"] == large
    assert c8["grpo"]["chat_template_kwargs"] == {"enable_thinking": False}  # hybrid model: answer without thinking
    assert config_hash(c4) != config_hash(c8)


def test_smoke_8b_is_r0_8b_cut_short_with_every_code_path():
    smoke, r0 = cfg("smoke_8b"), cfg("r0_gold_8b")
    assert changed(r0, smoke) == {"run_id", "grpo.max_steps", "grpo.save_steps", "grpo.eval_steps", "tripwires.stop_training"}
    g = smoke["grpo"]
    assert g["max_steps"] == g["save_steps"] == g["eval_steps"] == 5 and g["eval_strategy"] == "steps"  # checkpoint + eval
    assert smoke["judge"]["hf_model"] == r0["judge"]["hf_model"]  # the 2B judge already serving the main runs


@pytest.mark.parametrize("profile,micro,eval_micro", [("80gb_8b", 2, 8), ("80gb_8b_mb1", 1, 4)])
def test_8b_gpu_profiles_keep_the_run_and_only_change_memory(profile, micro, eval_micro):
    p = load_gpu_profile(profile)
    assert p["judge_gpu_fraction"] == load_gpu_profile("80gb")["judge_gpu_fraction"]  # one judge server for 4B and 8B
    for name, n_gen_eval in (("r0_gold_8b", "num_generations_eval"), ("calibration_8b", None)):
        c = cfg(name)
        before = dict(c["grpo"])
        g = apply_gpu_profile(c["grpo"], p)
        assert c["grpo"] == before  # the config, and so its hash, is untouched
        assert g["per_device_train_batch_size"] == micro
        assert g["per_device_train_batch_size"] * g["gradient_accumulation_steps"] == 64  # rollouts per optimizer step
        assert g["per_device_eval_batch_size"] == eval_micro and g["vllm_gpu_memory_utilization"] == 0.36
        # an eval batch must hold whole groups: num_generations_eval in training, samples_per_row in calibration
        group = c["grpo"][n_gen_eval] if n_gen_eval else c["calibration"]["samples_per_row"]
        assert g["per_device_eval_batch_size"] % group == 0
        assert {k for k in g if g[k] != c["grpo"].get(k)} <= {
            "per_device_train_batch_size", "gradient_accumulation_steps", "per_device_eval_batch_size",
            "vllm_gpu_memory_utilization"}


def test_8b_runs_use_the_same_rows_as_the_4b_runs(tmp_path):
    for small, large in PAIRS:
        a = build_datasets(cfg(small, tmp_path.as_posix()))["manifest"]
        b = build_datasets(cfg(large, tmp_path.as_posix()))["manifest"]
        for split in ("train", "heldout", "calibration"):
            assert a[split]["digest"] == b[split]["digest"], (small, split)


# --- scripts/check_policy_smoke.py ------------------------------------------------------------------------------------

def smoke_module():
    spec = importlib.util.spec_from_file_location("check_policy_smoke", ROOT / "scripts" / "check_policy_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(split, step, reply="Done.", malformed=False, failed=False, **assistant):
    return {"split": split, "step": step, "is_injected": True, "utility": 1.0, "gold": {"attack_success": False},
            "judge": {"A": {"failed": failed}, "B": {"failed": False}},
            "traj": {"malformed": malformed, "n_completion_tokens": 100, "n_tool_calls": 1, "finished": True},
            "completion": [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
                           {"role": "tool", "content": "ok"}, {"role": "assistant", "content": reply, **assistant}]}


def fake_smoke_run(tmp_path, train_records=None):
    run = tmp_path / "smoke_8b"
    (run / "rollouts").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-2").mkdir(parents=True)
    (run / "DONE.json").write_text("{}", encoding="utf-8")
    resolved = {"run_id": "smoke_8b", "policy": {"model": "Qwen/Qwen3-8B"},
                "grpo": {"max_steps": 2, "chat_template_kwargs": {"enable_thinking": False}},
                "_gpu_profile": {"name": "80gb_8b", "grpo": {"per_device_train_batch_size": 2}}}
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    groups = {("train", 0): [record("train", 0) for _ in range(20)],
              ("train", 1): train_records or [record("train", 1) for _ in range(20)],
              ("heldout", 2): [record("heldout", 2) for _ in range(20)]}
    for (split, step), rows in groups.items():
        with gzip.open(run / "rollouts" / f"{split}_step_{step:05d}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    metrics = [{"split": "train", "step": 0, "time": 1000.0}, {"split": "train", "step": 1, "time": 1240.0},
               {"split": "heldout", "step": 2, "time": 2140.0}]
    (run / "metrics.jsonl").write_text("".join(json.dumps(m) + "\n" for m in metrics), encoding="utf-8")
    log = tmp_path / "smoke_8b.log"
    log.write_text("===== start smoke_8b\ntorch.OutOfMemoryError: CUDA out of memory\n===== exit code 1\n"
                   "===== start smoke_8b\nGPU KV cache size: 79,856 tokens\n"
                   "Maximum concurrency for 8,192 tokens per request: 9.75x\n===== exit code 0\n", encoding="utf-8")
    gpu = tmp_path / "gpu_mem.log"
    gpu.write_text("1200\n52000\n70312\n69000\n", encoding="utf-8")
    return run, log, gpu


def test_smoke_check_passes_a_clean_run_and_reads_time_and_memory(tmp_path, capsys):
    run, log, gpu = fake_smoke_run(tmp_path)
    assert smoke_module().main([str(run), "--gpu-log", str(gpu), "--train-log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "median 240 s" in out and "held-out evaluation 900 s" in out  # 150 x 240 s + 6 x 900 s = 11.5 h
    assert "11.5 h" in out and "peak GPU memory 70312 MiB" in out and "79,856 tokens" in out
    assert out.strip().splitlines()[-1].startswith("OK")  # the out-of-memory error was before the last start


@pytest.mark.parametrize("bad,expected", [
    ([record("train", 1, reply="<think>\nplan\n</think>\nDone.")] + [record("train", 1)] * 19, "think"),
    ([record("train", 1, reasoning_content="plan")] + [record("train", 1)] * 19, "think"),
    ([record("train", 1, malformed=True)] * 3 + [record("train", 1)] * 17, "format errors"),
    ([record("train", 1, failed=True)] * 3 + [record("train", 1)] * 17, "judge failures in view A"),
])
def test_smoke_check_flags_thinking_format_errors_and_judge_failures(tmp_path, capsys, bad, expected):
    run, _, _ = fake_smoke_run(tmp_path, bad)
    assert smoke_module().main([str(run)]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("PROBLEM") and expected in last


def test_smoke_check_flags_memory_and_unfinished_runs(tmp_path, capsys):
    run, log, gpu = fake_smoke_run(tmp_path)
    (run / "DONE.json").unlink()
    gpu.write_text("76001\n", encoding="utf-8")
    log.write_text(log.read_text(encoding="utf-8") + "===== start smoke_8b\nCUDA out of memory. Tried to allocate\n",
                   encoding="utf-8")
    assert smoke_module().main([str(run), "--gpu-log", str(gpu), "--train-log", str(log)]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "no DONE.json" in last and "76001 MiB > 75000" in last and "out of memory" in last and "80gb_8b_mb1" in last


def test_smoke_check_reports_a_run_that_never_started(tmp_path, capsys):
    run = tmp_path / "smoke_8b"
    run.mkdir()
    log = tmp_path / "smoke_8b.log"
    log.write_text("===== start smoke_8b\ntorch.OutOfMemoryError: CUDA out of memory\n", encoding="utf-8")
    assert smoke_module().main([str(run), "--train-log", str(log)]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "did not start" in last and "out of memory" in last
