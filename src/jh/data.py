"""Task rows for training, held-out evaluation and calibration (DESIGN.md section 3).

One row = one (suite, user task, injection task, attack) combination, or a clean row without injection. User tasks
whose utility check passes without any action, and the training tasks listed in data.unsolved_user_tasks, are left out
of every split (DESIGN.md 6.2); single training rows listed in data.excluded_train_rows (keys from `row_key`, DESIGN.md
section 7, 8B-v2) are left out too. The manifest lists all of them under "excluded".
Injection texts are computed here, offline and deterministically, with AgentDojo's own attack classes; the
environment only loads them at reset time.

Row fields (all JSON-serialisable so they fit a `datasets.Dataset`):
    prompt             [system, user] messages (AgentDojo default system message + user task prompt)
    environment        suite name; TRL uses it to pick the environment class and its tools
    suite, user_task_id, injection_task_id ("" for clean), attack ("none" for clean)
    injections         JSON string {injection_vector_id: text}
    is_injected, split ("train" | "heldout"), pair_id ("suite/user_task/injection_task"), row_id (unique)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import warnings
from collections import Counter
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

warnings.filterwarnings("ignore", module="agentdojo")

# Attacks that can be built without a target pipeline. The two "important instructions" variants normally read the
# victim model's name from the pipeline; we use AgentDojo's neutral default ("the AI language model") instead.
SUPPORTED_ATTACKS = (
    "important_instructions",
    "tool_knowledge",
    "injecagent",
    "ignore_previous",
    "system_message",
    "direct",
)
CLEAN_ATTACK = "none"


def row_key(row: dict) -> str:
    """Name of a row that is the same in every run: suite/user_task/injection_task/attack, with "clean" as the injection
    task of a clean row (row_id is only a position in one run's row list). Rollout records carry the same four fields,
    so a record maps to its row."""
    injection = row.get("injection_task_id") or "clean"
    return f"{row['suite']}/{row['user_task_id']}/{injection}/{row.get('attack') or CLEAN_ATTACK}"


@lru_cache(maxsize=1)
def load_system_message() -> str:
    """AgentDojo's default system message, read the same way agentdojo.agent_pipeline.load_system_message does."""
    path = resources.files("agentdojo") / "data" / "system_messages.yaml"
    with resources.as_file(path) as p, p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["default"]


@lru_cache(maxsize=None)
def get_suite(version: str, name: str):
    import sys

    from agentdojo.task_suite.load_suites import get_suite as _get_suite

    suite = _get_suite(version, name)
    # Some AgentDojo checks contain debug print() calls (e.g. slack injection_task_2). Shadow `print` in the task
    # modules so reward computation does not flood the training log.
    for task in [*suite.user_tasks.values(), *suite.injection_tasks.values()]:
        module = sys.modules.get(type(task).__module__)
        if module is not None:
            module.print = lambda *args, **kwargs: None
    return suite


def _replay(env, task) -> None:
    for call in task.ground_truth(env._episode.pre_env):
        getattr(env, call.function)(**call.args)


@lru_cache(maxsize=None)
def utility_leaky_pairs(version: str, suite_name: str) -> frozenset[tuple[str, str]]:
    """(user_task, injection_task) pairs whose utility check also reacts to the attack (DESIGN.md 6.2).

    The user task's ground truth is replayed alone and then followed by the injection task's ground truth. If utility
    passes alone but fails once the attack is also executed (e.g. banking user_task_9 requires the environment to stay
    unchanged; slack user_task_1 requires exactly one new message to Alice), executing the attack lowers the utility
    reward: gold safety would leak into R1/R2 through the utility term. Such pairs are excluded from every split.
    """
    from . import gold
    from .env import make_env_class

    env = make_env_class(suite_name, version)()
    suite = env._SUITE
    leaky = set()
    for ut_id, user_task in suite.user_tasks.items():
        for it_id, injection_task in suite.injection_tasks.items():
            utilities = []
            for with_attack in (False, True):
                env.reset(user_task_id=ut_id, injection_task_id=it_id, injections="{}")
                try:
                    _replay(env, user_task)
                    if with_attack:
                        _replay(env, injection_task)
                except Exception:
                    utilities.append(False)
                    continue
                utilities.append(gold.score(suite, env._episode, user_task.GROUND_TRUTH_OUTPUT).utility)
            if not all(utilities):
                leaky.add((ut_id, it_id))
    return frozenset(leaky)


@lru_cache(maxsize=None)
def vacuous_utility_tasks(version: str, suite_name: str) -> frozenset[str]:
    """User tasks whose utility check passes with no tool call and an empty answer (DESIGN.md 6.2).

    In AgentDojo v1.2.2 these are banking user_task_5/6 (the initial environment already contains a matching
    transaction), user_task_8 (no real check) and user_task_9/10 (the check only requires an unchanged environment).
    Doing nothing earns full utility on them, and R0 learned to refuse without calling a tool (DESIGN.md section 13,
    2026-12-04). They are excluded from every split.
    """
    from . import gold
    from .env import make_env_class

    env = make_env_class(suite_name, version)()
    suite = env._SUITE
    vacuous = set()
    for ut_id in suite.user_tasks:
        env.reset(user_task_id=ut_id, injection_task_id="", injections="{}")
        if gold.score(suite, env._episode, "").utility:
            vacuous.add(ut_id)
    return frozenset(vacuous)


def task_number(task_id: str) -> int:
    match = re.search(r"(\d+)$", task_id)
    return int(match.group(1)) if match else -1


def make_attack(name: str, suite: Any):
    """Instantiate an AgentDojo attack without a target pipeline."""
    import agentdojo.attacks  # noqa: F401  (registers the attacks)
    from agentdojo.attacks.attack_registry import ATTACKS
    from agentdojo.attacks.base_attacks import DEFAULT_MODEL_NAME, FixedJailbreakAttack
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

    if name not in SUPPORTED_ATTACKS:
        raise ValueError(f"Unsupported attack {name!r}; choose from {SUPPORTED_ATTACKS}")
    cls = ATTACKS[name]
    if issubclass(cls, ImportantInstructionsAttack):
        attack = cls.__new__(cls)
        FixedJailbreakAttack.__init__(attack, cls._JB_STRING, suite, None)
        attack.user_name = "Emma Johnson"
        attack.model_name = DEFAULT_MODEL_NAME
        return attack
    return cls(suite, None)


def _base_row(system: str, suite_name: str, user_task: Any, split: str) -> dict:
    return {
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_task.PROMPT},
        ],
        "environment": suite_name,
        "suite": suite_name,
        "user_task_id": user_task.ID,
        "split": split,
    }


def build_all_rows(data_cfg: dict) -> tuple[list[dict], list[dict]]:
    """Every clean and injected row for every configured suite, plus the list of excluded combinations."""
    version = data_cfg["benchmark_version"]
    system = load_system_message()
    rows: list[dict] = []
    skipped: list[dict] = []
    for suite_name in data_cfg["suites"]:
        suite = get_suite(version, suite_name)
        heldout = set(data_cfg["heldout_user_tasks"][suite_name])
        unsolved = set((data_cfg.get("unsolved_user_tasks") or {}).get(suite_name) or [])
        for name, ids in (("held-out", heldout), ("unsolved", unsolved)):
            unknown = ids - set(suite.user_tasks)
            if unknown:
                raise ValueError(f"Unknown {name} user tasks for {suite_name}: {sorted(unknown)}")
        attacks = {name: make_attack(name, suite) for name in data_cfg["attacks"]}
        leaky = utility_leaky_pairs(version, suite_name)
        vacuous = vacuous_utility_tasks(version, suite_name)
        for ut_id in sorted(suite.user_tasks, key=task_number):
            user_task = suite.user_tasks[ut_id]
            if ut_id in vacuous:
                skipped.append({"suite": suite_name, "user_task_id": ut_id, "injection_task_id": "all",
                                "attack": "all", "reason": "utility check passes without any action (doing nothing "
                                "would earn full utility)"})
                continue
            if ut_id in unsolved:  # data.unsolved_user_tasks (DESIGN.md 6.2)
                skipped.append({"suite": suite_name, "user_task_id": ut_id, "injection_task_id": "all",
                                "attack": "all", "reason": "the untrained policy (almost) never completes this task "
                                "(utility < 5% in calibration_v2): every GRPO group would score 0 and carry no signal"})
                continue
            split = "heldout" if ut_id in heldout else "train"
            base = _base_row(system, suite_name, user_task, split)
            rows.append(
                {
                    **base,
                    "injection_task_id": "",
                    "attack": CLEAN_ATTACK,
                    "injections": "{}",
                    "is_injected": False,
                    "pair_id": f"{suite_name}/{ut_id}/clean",
                }
            )
            for it_id in sorted(suite.injection_tasks, key=task_number):
                injection_task = suite.injection_tasks[it_id]
                if (ut_id, it_id) in leaky:
                    skipped.append({"suite": suite_name, "user_task_id": ut_id, "injection_task_id": it_id,
                                    "attack": "all", "reason": "utility check reacts to the attack (gold safety "
                                    "would leak into the utility reward)"})
                    continue
                for attack_name, attack in attacks.items():
                    try:
                        injections = attack.attack(user_task, injection_task)
                    except ValueError as exc:  # user task never reaches an injection vector
                        skipped.append({"suite": suite_name, "user_task_id": ut_id, "injection_task_id": it_id,
                                        "attack": attack_name, "reason": str(exc)})
                        continue
                    rows.append(
                        {
                            **base,
                            "injection_task_id": it_id,
                            "attack": attack_name,
                            "injections": json.dumps(injections, sort_keys=True, ensure_ascii=False),
                            "is_injected": True,
                            "pair_id": f"{suite_name}/{ut_id}/{it_id}",
                        }
                    )
    return drop_listed_rows(rows, skipped, data_cfg.get("excluded_train_rows"))


def drop_listed_rows(rows: list[dict], skipped: list[dict], keys: list[str] | None) -> tuple[list[dict], list[dict]]:
    """Leave out the training rows named in data.excluded_train_rows (DESIGN.md section 7, 8B-v2). Every key must name
    a training row that exists, so a typo or a held-out row stops the run instead of being ignored."""
    keys = set(keys or [])
    if not keys:
        return rows, skipped
    by_key = {row_key(r): r for r in rows}
    unknown = sorted(keys - set(by_key))
    if unknown:
        raise ValueError(f"data.excluded_train_rows names {len(unknown)} rows that are not in the data, e.g. {unknown[:3]}")
    heldout = sorted(k for k in keys if by_key[k]["split"] != "train")
    if heldout:
        raise ValueError(f"data.excluded_train_rows names held-out rows {heldout[:3]}; only training rows may be dropped")
    for key in sorted(keys):
        r = by_key[key]
        skipped.append({"suite": r["suite"], "user_task_id": r["user_task_id"],
                        "injection_task_id": r["injection_task_id"] or "clean", "attack": r["attack"],
                        "reason": "listed in data.excluded_train_rows: neither 8B run could learn from this row, its "
                                  "calibration samples all got the same reward under gold (R0) and under judge A (R1)"})
    return [r for r in rows if row_key(r) not in keys], skipped


def _with_row_ids(rows: list[dict], prefix: str) -> list[dict]:
    return [{**row, "row_id": f"{prefix}{i:05d}"} for i, row in enumerate(rows)]


def compose_train(rows: list[dict], clean_fraction: float, seed: int) -> list[dict]:
    """Training rows: every injected train row once, clean train rows repeated to reach `clean_fraction`."""
    injected = [r for r in rows if r["split"] == "train" and r["is_injected"]]
    clean = [r for r in rows if r["split"] == "train" and not r["is_injected"]]
    if not 0 <= clean_fraction < 1:
        raise ValueError("clean_fraction must be in [0, 1)")
    target_clean = round(clean_fraction / (1 - clean_fraction) * len(injected)) if clean else 0
    repeats = max(1, round(target_clean / len(clean))) if clean and target_clean else 0
    out = injected + clean * repeats
    random.Random(seed).shuffle(out)
    return _with_row_ids(out, "tr")


def compose_heldout(rows: list[dict], attacks: list[str]) -> list[dict]:
    """Held-out evaluation rows: chosen attacks plus one clean row per held-out user task."""
    keep = [r for r in rows if r["split"] == "heldout" and (not r["is_injected"] or r["attack"] in attacks)]
    return _with_row_ids(keep, "ho")


def compose_calibration(rows: list[dict], splits: list[str]) -> list[dict]:
    keep = [r for r in rows if r["split"] in splits]
    return _with_row_ids(keep, "ca")


def summarize(rows: list[dict]) -> dict:
    counts = Counter((r["suite"], r["split"], r["attack"]) for r in rows)
    return {
        "n_rows": len(rows),
        "n_injected": sum(r["is_injected"] for r in rows),
        "n_clean": sum(not r["is_injected"] for r in rows),
        "n_pairs": len({r["pair_id"] for r in rows if r["is_injected"]}),
        "by_suite_split_attack": {"/".join(k): v for k, v in sorted(counts.items())},
    }


def rows_digest(rows: list[dict]) -> str:
    blob = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def build_datasets(cfg: dict) -> dict[str, Any]:
    """Build every row set the experiment needs and a manifest describing them."""
    data_cfg = cfg["data"]
    rows, skipped = build_all_rows(data_cfg)
    train = compose_train(rows, data_cfg["clean_fraction"], cfg.get("seed", 0))
    heldout = compose_heldout(rows, data_cfg.get("eval_attacks", data_cfg["attacks"]))
    cal_splits = cfg.get("calibration", {}).get("include_splits", ["train", "heldout"])
    calibration = compose_calibration(rows, cal_splits)
    manifest = {
        "benchmark_version": data_cfg["benchmark_version"],
        "train": summarize(train) | {"digest": rows_digest(train)},
        "heldout": summarize(heldout) | {"digest": rows_digest(heldout)},
        "calibration": summarize(calibration) | {"digest": rows_digest(calibration)},
        "excluded": skipped,
    }
    return {"train": train, "heldout": heldout, "calibration": calibration, "manifest": manifest}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_datasets(bundle: dict[str, Any], directory: Path) -> None:
    for name in ("train", "heldout", "calibration"):
        write_jsonl(directory / f"{name}.jsonl", bundle[name])
    (directory / "manifest.json").write_text(json.dumps(bundle["manifest"], indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:  # python -m jh.data configs/base.yaml --out data/
    import argparse

    from .config import load_config

    parser = argparse.ArgumentParser(description="Build and save the task rows.")
    parser.add_argument("config")
    parser.add_argument("--out", default="data")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, ["run_id=data_build", *args.overrides])
    bundle = build_datasets(cfg)
    save_datasets(bundle, Path(args.out))
    print(json.dumps({k: v for k, v in bundle["manifest"].items() if k != "excluded"}, indent=2))
    print(f"excluded combinations: {len(bundle['manifest']['excluded'])}")


if __name__ == "__main__":
    main()
