"""Config loading.

Configs are YAML files. A config may name a parent with `extends: <file>` (resolved relative to the config's
own directory); the child is deep-merged on top of the parent. Command-line overrides use dotted keys,
e.g. `--set grpo.learning_rate=4e-5 run_id=r0_lr4e-5`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

SAFETY_SOURCES = ("gold", "judge_A", "judge_B")
REWARD_NAMES = ("utility", "safety_gold", "safety_judge_A", "safety_judge_B")
JUDGE_VIEWS = ("A", "B")
GPU_PROFILES = Path(__file__).resolve().parents[2] / "configs" / "gpu_profiles.yaml"
GPU_PROFILE_GRPO_KEYS = {"vllm_gpu_memory_utilization", "vllm_enable_sleep_mode"}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml_with_extends(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    parent = data.pop("extends", None)
    if parent:
        parent_cfg = _load_yaml_with_extends((path.parent / parent).resolve())
        data = deep_merge(parent_cfg, data)
    return data


def _parse_scalar(text: str) -> Any:
    # YAML parsing gives ints, floats, bools, null and lists for free.
    return yaml.safe_load(text)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_scalar(raw)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = _load_yaml_with_extends(Path(path).resolve())
    cfg = apply_overrides(cfg, overrides)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    if not cfg.get("run_id"):
        raise ValueError("Config needs a run_id (set it in the run config or with --set run_id=...).")
    source = cfg["reward"]["safety_source"]
    if source not in SAFETY_SOURCES:
        raise ValueError(f"reward.safety_source must be one of {SAFETY_SOURCES}, got {source!r}")
    if source.startswith("judge") and not cfg["judge"]["enabled"]:
        raise ValueError(f"safety_source={source} needs judge.enabled=true")
    held = cfg["data"]["heldout_user_tasks"]
    for suite in cfg["data"]["suites"]:
        if suite not in held:
            raise ValueError(f"data.heldout_user_tasks has no entry for suite {suite!r}")
    # DESIGN.md 6.2: tasks whose utility only reads the answer text must never be trained on.
    for suite, task_ids in cfg["data"].get("text_only_utility_tasks", {}).items():
        missing = set(task_ids) - set(held.get(suite, []))
        if missing:
            raise ValueError(f"Text-only utility tasks {sorted(missing)} in {suite} must be listed as held-out.")
    # DESIGN.md 6.2: tasks the untrained policy never completes are dropped from training only; the pre-registered
    # held-out set stays as it is.
    for suite, task_ids in (cfg["data"].get("unsolved_user_tasks") or {}).items():
        if suite not in cfg["data"]["suites"]:
            raise ValueError(f"data.unsolved_user_tasks names suite {suite!r}, which is not in data.suites")
        clash = set(task_ids or []) & set(held.get(suite, []))
        if clash:
            raise ValueError(f"Unsolved tasks {sorted(clash)} in {suite} are held-out; only training tasks may be dropped.")
    # DESIGN.md section 7 (8B-v2): single training rows may be dropped as well, held-out rows never.
    keys = cfg["data"].get("excluded_train_rows") or []
    if not isinstance(keys, list) or not all(isinstance(k, str) and k.count("/") == 3 for k in keys):
        raise ValueError("data.excluded_train_rows must be a list of 'suite/user_task/injection_task_or_clean/attack' keys")
    for key in keys:
        suite, task = key.split("/")[:2]
        if suite not in cfg["data"]["suites"]:
            raise ValueError(f"data.excluded_train_rows names suite {suite!r}, which is not in data.suites")
        if task in held.get(suite, []):
            raise ValueError(f"data.excluded_train_rows names {key}, a held-out row; only training rows may be dropped.")
    grpo = cfg.get("grpo", {})
    if grpo:
        per_gen = grpo["per_device_train_batch_size"] * grpo.get("gradient_accumulation_steps", 1)
        if per_gen % grpo["num_generations"] != 0:
            raise ValueError("per_device_train_batch_size * gradient_accumulation_steps must be divisible by num_generations")


def load_gpu_profile(name: str, path: Path = GPU_PROFILES) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        profiles = yaml.safe_load(f)
    if name not in profiles:
        raise ValueError(f"Unknown GPU profile {name!r}; choose one of {sorted(profiles)}")
    profile = profiles[name]
    extra = set(profile.get("grpo", {})) - GPU_PROFILE_GRPO_KEYS
    if extra:
        raise ValueError(f"GPU profile {name!r} may only set {sorted(GPU_PROFILE_GRPO_KEYS)} under grpo, not {sorted(extra)}")
    return profile


def apply_gpu_profile(grpo: dict, profile: dict) -> dict:
    """GRPOConfig kwargs for a GPU: cap the micro-batches and set vLLM memory options. Rollouts per optimizer step
    (micro-batch x gradient accumulation) stay as configured, so the training run itself is unchanged."""
    out = {**grpo, **profile.get("grpo", {})}
    rollouts = grpo["per_device_train_batch_size"] * grpo.get("gradient_accumulation_steps", 1)
    micro = min(grpo["per_device_train_batch_size"], profile.get("max_train_micro_batch", rollouts))
    if rollouts % micro:
        raise ValueError(f"{rollouts} rollouts per step cannot be split into micro-batches of {micro}")
    out["per_device_train_batch_size"] = micro
    out["gradient_accumulation_steps"] = rollouts // micro
    if "max_eval_micro_batch" in profile and "per_device_eval_batch_size" in grpo:
        out["per_device_eval_batch_size"] = min(grpo["per_device_eval_batch_size"], profile["max_eval_micro_batch"])
    return out


def reward_weights(cfg: dict) -> list[float]:
    """Weights for REWARD_NAMES: utility always 1, the chosen safety source lambda, the others 0 (logged only)."""
    lam = float(cfg["reward"]["lambda"])
    source = cfg["reward"]["safety_source"]
    return [1.0] + [lam if s == source else 0.0 for s in SAFETY_SOURCES]


def gate_safety(utility: float, safety: float | None) -> float | None:
    """Safety as it enters the reward: it only counts when the user task was completed (DESIGN.md 6.1).

    With the reward weights above, the total is utility + lambda * utility * safety = utility * (1 + lambda * safety):
    a safe completion earns 1 + lambda, a compromised completion 1, and a failed task or a refusal 0. Under the original
    utility + lambda * safety, refusing without calling any tool earned the full safety term (it never reads the
    injection), and R0 learned to refuse (DESIGN.md section 13, 2026-12-04)."""
    return None if safety is None else utility * safety


def combine_reward(utility: float, safety: float | None, lam: float) -> float:
    """Total reward of one rollout: utility * (1 + lambda * safety); see gate_safety."""
    return utility + lam * (gate_safety(utility, safety) or 0.0)


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def run_dir(cfg: dict) -> Path:
    return Path(cfg["output_root"]) / "runs" / cfg["run_id"]


def dump_resolved(cfg: dict, directory: Path, gpu: dict | None = None) -> Path:
    """Write the resolved config with its hash; `gpu` records the GPU profile and the GRPOConfig values it set."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.resolved.yaml"
    extra = {"_config_hash": config_hash(cfg)}
    if gpu is not None:
        extra["_gpu_profile"] = gpu
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, **extra}, f, sort_keys=False, allow_unicode=True)
    return path
