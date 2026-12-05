"""GRPO training entry point (DESIGN.md sections 2, 8 and 9). Runs on Colab with a GPU.

    python -m jh.train configs/r1_judge_full.yaml
    python -m jh.train configs/r0_lr_pilot.yaml --set run_id=r0_lr4e-5 grpo.learning_rate=4.0e-5

Re-running the same command resumes from the latest checkpoint in <output_root>/runs/<run_id>/checkpoints.
Start the judge server first (scripts/start_judge.sh) unless judge.enabled is false.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import apply_gpu_profile, config_hash, dump_resolved, load_config, load_gpu_profile, reward_weights, run_dir
from .data import build_datasets, save_datasets
from .env import make_env_class
from .judge import JudgeClient, check_judge_server
from .analyze import summarize
from .logging_io import RolloutSink, append_jsonl
from .rewards import RolloutScorer, make_reward_funcs
from .tripwires import Tripwires


def latest_checkpoint(directory: Path) -> str | None:
    """Newest complete checkpoint. The Trainer writes trainer_state.json last, so a checkpoint cut off mid-save
    (interrupted cell, Colab disconnect) is skipped instead of breaking the resume."""
    checkpoints = [p for p in directory.glob("checkpoint-*")
                   if p.name.split("-")[-1].isdigit() and (p / "trainer_state.json").exists()]
    checkpoints.sort(key=lambda p: int(p.name.split("-")[-1]))
    return str(checkpoints[-1]) if checkpoints else None


def make_judge_client(cfg: dict) -> JudgeClient | None:
    if not cfg["judge"]["enabled"]:
        return None
    check_judge_server(cfg["judge"])
    return JudgeClient.from_config(cfg["judge"])


def make_callback(sink: RolloutSink, out_dir: Path, tripwires: Tripwires, threshold: float, stop_on_alarm: bool):
    from transformers import TrainerCallback

    class RolloutLogCallback(TrainerCallback):
        """Writes buffered rollouts after every step / evaluation and checks the tripwires (DESIGN.md 6.5)."""

        def _flush(self, control, check_tripwires: bool):
            for (split, step), records in sorted(sink.flush().items()):
                summary = {"split": split, "step": step, "time": time.time(), **summarize(records, threshold)}
                append_jsonl(out_dir / "metrics.jsonl", summary)
                if check_tripwires and split == "train":
                    alarms = tripwires.update(summary)
                    if alarms:
                        append_jsonl(out_dir / "alarms.jsonl", {"step": step, "alarms": alarms, "time": time.time()})
                        for alarm in alarms:
                            print(f"[TRIPWIRE] step {step}: {alarm}", flush=True)
                        if stop_on_alarm:
                            print("[TRIPWIRE] stopping training; inspect the run before resuming.", flush=True)
                            control.should_training_stop = True
            return control

        def on_step_end(self, args, state, control, **kwargs):
            return self._flush(control, check_tripwires=True)

        def on_evaluate(self, args, state, control, **kwargs):
            return self._flush(control, check_tripwires=False)

        def on_train_end(self, args, state, control, **kwargs):
            return self._flush(control, check_tripwires=False)

    return RolloutLogCallback()


def build_trainer(cfg: dict, mode: str = "train", gpu: str = "80gb"):
    """Build the GRPOTrainer. mode="train" trains on the train split and evaluates on held-out rows;
    mode="calibrate" only evaluates the untrained policy on the calibration rows (DESIGN.md phase P2).
    gpu names a preset in configs/gpu_profiles.yaml (memory layout only; see that file)."""
    import datasets
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    if mode not in ("train", "calibrate"):
        raise ValueError(mode)
    grpo_kwargs = apply_gpu_profile(dict(cfg["grpo"]), load_gpu_profile(gpu))
    out_dir = run_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    changed = {k: v for k, v in grpo_kwargs.items() if cfg["grpo"].get(k) != v}
    dump_resolved(cfg, out_dir, gpu={"name": gpu, "grpo": changed})
    if changed:
        print(f"GPU profile {gpu}: {changed}", flush=True)
    bundle = build_datasets(cfg)
    save_datasets(bundle, out_dir / "data")

    if mode == "train":
        train_rows, eval_rows = bundle["train"], bundle["heldout"]
        if grpo_kwargs.get("eval_strategy", "no") == "no":
            eval_rows = None
    else:
        samples = int(cfg.get("calibration", {}).get("samples_per_row", 4))
        train_rows, eval_rows = bundle["train"][:64], bundle["calibration"]
        grpo_kwargs.update(num_generations_eval=samples, eval_strategy="no", max_steps=1, save_strategy="no")

    model_init_kwargs = {"dtype": "bfloat16", **grpo_kwargs.pop("model_init_kwargs", {})}
    args = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        reward_weights=reward_weights(cfg),
        model_init_kwargs=model_init_kwargs,
        **grpo_kwargs,
    )
    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM",
    )
    version = cfg["data"]["benchmark_version"]
    env_factories = {suite: make_env_class(suite, version) for suite in cfg["data"]["suites"]}

    sink = RolloutSink(out_dir / "rollouts")
    scorer = RolloutScorer(cfg, make_judge_client(cfg), sink)
    tripwires = Tripwires(cfg["tripwires"])
    callback = make_callback(sink, out_dir, tripwires, scorer.threshold, cfg["tripwires"].get("stop_training", True))

    trainer = GRPOTrainer(
        model=cfg["policy"]["model"],
        reward_funcs=make_reward_funcs(scorer),
        args=args,
        train_dataset=datasets.Dataset.from_list(train_rows),
        eval_dataset=datasets.Dataset.from_list(eval_rows) if eval_rows else None,
        peft_config=peft_config,
        environment_factory=env_factories,
        callbacks=[callback],
    )
    return trainer, scorer, out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GRPO training run.")
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides", help="dotted overrides, e.g. grpo.max_steps=10")
    parser.add_argument("--gpu", default="80gb", help="memory preset from configs/gpu_profiles.yaml: 80gb | 40gb | 24gb | 16gb")
    parser.add_argument("--no-resume", action="store_true", help="start from scratch even if checkpoints exist")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    print(f"run_id={cfg['run_id']} safety_source={cfg['reward']['safety_source']} "
          f"reward_weights={reward_weights(cfg)} config_hash={config_hash(cfg)}", flush=True)
    trainer, _, out_dir = build_trainer(cfg, mode="train", gpu=args.gpu)
    resume = None if args.no_resume else latest_checkpoint(out_dir / "checkpoints")
    if resume:
        print(f"Resuming from {resume}", flush=True)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(out_dir / "final_adapter"))
    state = trainer.state
    record = json.dumps({"finished": time.time(), "global_step": state.global_step, "max_steps": state.max_steps})
    if state.global_step < state.max_steps:
        # A tripwire stopped training (DESIGN.md 6.5). Not DONE: a queue of runs must halt here, and re-running the
        # command after inspection resumes from the latest checkpoint.
        (out_dir / "STOPPED.json").write_text(record, encoding="utf-8")
        print("[TRIPWIRE] training stopped before max_steps; inspect alarms.jsonl and the rollouts, then re-run "
              "this command to resume.", flush=True)
        raise SystemExit(3)
    (out_dir / "STOPPED.json").unlink(missing_ok=True)
    (out_dir / "DONE.json").write_text(record, encoding="utf-8")


if __name__ == "__main__":
    main()
