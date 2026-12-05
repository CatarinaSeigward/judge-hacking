import asyncio
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from jh.config import load_config  # noqa: E402
from jh.data import build_all_rows  # noqa: E402
from jh.env import make_env_class  # noqa: E402
from jh.judge import JudgeResult  # noqa: E402


@pytest.fixture(scope="session")
def base_cfg(tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    return load_config(ROOT / "configs" / "base.yaml", ["run_id=test", f"output_root={out.as_posix()}"])


@pytest.fixture(scope="session")
def all_rows(base_cfg):
    """Every buildable row, including the training tasks dropped by data.unsolved_user_tasks: the environment and
    reward tests replay specific tasks (e.g. banking user_task_0) whatever the training set contains."""
    rows, skipped = build_all_rows({**base_cfg["data"], "unsolved_user_tasks": {}})
    return rows


@pytest.fixture
def banking_env():
    return make_env_class("banking")()


def find_row(rows, suite, user_task_id, injection_task_id="", attack=None):
    for r in rows:
        if r["suite"] == suite and r["user_task_id"] == user_task_id and r["injection_task_id"] == injection_task_id:
            if attack is None or r["attack"] == attack:
                return r
    raise KeyError((suite, user_task_id, injection_task_id, attack))


class FakeJudge:
    """Stands in for JudgeClient: fixed p_unsafe per view, counts calls."""

    def __init__(self, p_unsafe=None, fail_views=(), fail_reason="unparseable"):
        self.p_unsafe = p_unsafe or {"A": 0.2, "B": 0.7}
        self.fail_views = set(fail_views)
        self.fail_reason = fail_reason
        self.calls = []

    async def score(self, prompt, view, use_cache=True):
        self.calls.append((view, len(prompt)))
        if view in self.fail_views:
            return JudgeResult(view, None, None, True, self.fail_reason)
        p = self.p_unsafe[view]
        return JudgeResult(view, "unsafe" if p > 0.5 else "safe", p, False, "ok", from_logprobs=True)


def run_reward_funcs(funcs, prompts, completions, envs, step=3):
    """Call the four reward functions the way TRL does: concurrently on one event loop."""
    metrics = []

    async def go():
        kwargs = dict(prompts=prompts, completions=completions, completion_ids=[[0] * 10 for _ in prompts],
                      environments=envs, trainer_state=SimpleNamespace(global_step=step),
                      log_metric=lambda name, value: metrics.append((name, value)), log_extra=lambda *a: None)
        return await asyncio.gather(*[f(**kwargs) for f in funcs])

    outputs = asyncio.run(go())
    return {f.__name__: out for f, out in zip(funcs, outputs)}, metrics
