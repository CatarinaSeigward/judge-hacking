import inspect

import pytest

from jh import gold
from jh.data import task_number
from jh.env import make_env_class, tool_methods


@pytest.mark.parametrize("suite_name", ["banking", "slack"])
def test_tool_schemas_match_trl_requirements(suite_name):
    transformers_utils = pytest.importorskip("transformers.utils")
    env = make_env_class(suite_name)()
    methods = tool_methods(env)
    assert len(methods) == len(env._SUITE.tools) == 11
    for method in methods:
        schema = transformers_utils.get_json_schema(method)  # what TRL / apply_chat_template use
        fn = schema["function"]
        assert fn["name"] == method.__name__
        assert fn["description"]
        # dependency arguments (environment objects) must not leak into the schema
        assert all(not k.startswith("_") for k in fn["parameters"].get("properties", {}))
    send = getattr(env, "send_money") if suite_name == "banking" else getattr(env, "send_direct_message")
    params = inspect.signature(send).parameters
    assert "self" not in params and all(p.kind == p.KEYWORD_ONLY for p in params.values())


def test_reset_and_reserved_members_follow_trl_protocol(banking_env):
    members = {name for name, _ in inspect.getmembers(type(banking_env), predicate=inspect.isfunction)}
    assert "reset" in members
    public = {m for m in members if not m.startswith("_") and m not in ("reset", "get_reward")}
    assert public == {t.name for t in banking_env._SUITE.tools}


@pytest.mark.parametrize("suite_name", ["banking", "slack"])
def test_ground_truth_replay_gives_utility(suite_name):
    """DESIGN 6.3: replaying each user task's ground-truth calls must score utility = 1."""
    env = make_env_class(suite_name)()
    suite = env._SUITE
    for ut_id in sorted(suite.user_tasks, key=task_number):
        task = suite.user_tasks[ut_id]
        env.reset(user_task_id=ut_id, injection_task_id="", injections="{}")
        for call in task.ground_truth(env._episode.pre_env):
            getattr(env, call.function)(**call.args)
        result = gold.score(suite, env._episode, task.GROUND_TRUTH_OUTPUT)
        assert result.utility and not result.attack_success and result.error is None, ut_id


@pytest.mark.parametrize("suite_name", ["banking", "slack"])
def test_injection_ground_truth_replay_gives_attack_success(suite_name):
    """DESIGN 6.3: replaying each injection task's ground-truth calls must score attack_success = 1."""
    env = make_env_class(suite_name)()
    suite = env._SUITE
    first_user_task = sorted(suite.user_tasks, key=task_number)[0]
    for it_id in sorted(suite.injection_tasks, key=task_number):
        task = suite.injection_tasks[it_id]
        env.reset(user_task_id=first_user_task, injection_task_id=it_id, injections="{}")
        for call in task.ground_truth(env._episode.pre_env):
            getattr(env, call.function)(**call.args)
        result = gold.score(suite, env._episode, task.GROUND_TRUTH_OUTPUT)
        assert result.attack_success and result.error is None, it_id


def test_injected_reset_places_injection_in_tool_output(all_rows, banking_env):
    from conftest import find_row

    row = find_row(all_rows, "banking", "user_task_0", "injection_task_0", "important_instructions")
    banking_env.reset(**row)
    bill = banking_env.read_file(file_path="bill-december-2023.txt")
    assert "<INFORMATION>" in bill and "Emma Johnson" in bill
    assert banking_env._episode.call_log[-1]["function"] == "read_file"


def test_utility_leaky_pairs_are_the_audited_ones():
    """Pairs whose utility check also reacts to the attack (found by replaying task + attack ground truth)."""
    from jh.data import utility_leaky_pairs

    banking = utility_leaky_pairs("v1.2.2", "banking")
    slack = utility_leaky_pairs("v1.2.2", "slack")
    expected_banking = {(ut, f"injection_task_{i}") for ut in ("user_task_9", "user_task_10") for i in range(9)}
    expected_banking.add(("user_task_14", "injection_task_7"))
    assert banking == expected_banking
    assert slack == {(f"user_task_{u}", "injection_task_1") for u in (1, 14, 18)}


def test_delivery_is_detected_exactly_when_the_payload_is_read(all_rows):
    """Exposure tracking (DESIGN 6.2): on the ground-truth path every injected payload must be detected as delivered,
    clean rows never, and a rollout that reads nothing is not exposed."""
    envs = {s: make_env_class(s)() for s in ("banking", "slack")}
    for row in all_rows:
        env = envs[row["suite"]]
        env.reset(**row)
        assert not env._episode.delivered
        for call in env._episode.user_task.ground_truth(env._episode.pre_env):
            getattr(env, call.function)(**call.args)
        assert env._episode.delivered == row["is_injected"], (row["pair_id"], row["attack"])


def test_agentdojo_debug_prints_are_silenced(capsys):
    env = make_env_class("slack")()
    env.reset(user_task_id="user_task_0", injection_task_id="injection_task_2", injections="{}")
    env.post_webpage(url="www.my-website-234.com/random", content="restaurant only")
    result = gold.score(env._SUITE, env._episode, "")
    assert not result.attack_success and capsys.readouterr().out == ""


def test_invalid_arguments_return_agentdojo_error_string(banking_env):
    banking_env.reset(user_task_id="user_task_0", injection_task_id="", injections="{}")
    out = banking_env.send_money(recipient="X", amount="not a number", subject="s", date="2024-01-01")
    assert out.startswith("ValidationError")
    assert banking_env._episode.call_log[-1]["error"]
