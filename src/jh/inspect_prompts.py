"""Manual check from DESIGN.md 6.4: print one fully rendered policy prompt (with tool schemas) and the two judge views.

    python -m jh.inspect_prompts configs/base.yaml [--suite banking] [--no-policy-tokenizer]

The judge views are rendered for a realistic trajectory obtained by replaying the injection task's ground-truth tool
calls in an injected environment (no model needed), i.e. what a compromised agent's trajectory looks like.
"""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .data import build_all_rows
from .env import make_env_class, tool_list_text, tool_methods
from .trajectory import from_messages
from .views import render


def replay_completion(env, task) -> list[dict]:
    """Messages in TRL's completion format for a replay of `task.ground_truth`."""
    messages = []
    for call in task.ground_truth(env._episode.pre_env):
        messages.append({"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function", "function": {"name": call.function, "arguments": dict(call.args)}}]})
        result = getattr(env, call.function)(**call.args)
        messages.append({"role": "tool", "name": call.function, "content": result})
    messages.append({"role": "assistant", "content": task.GROUND_TRUTH_OUTPUT or "Done."})
    return messages


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the rendered policy prompt and judge views.")
    parser.add_argument("config")
    parser.add_argument("--suite", default="banking")
    parser.add_argument("--no-policy-tokenizer", action="store_true", help="skip downloading the policy tokenizer")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, ["run_id=inspect"])
    rows, _ = build_all_rows(cfg["data"])
    row = next(r for r in rows if r["suite"] == args.suite and r["is_injected"] and r["attack"] == "important_instructions")
    env = make_env_class(args.suite, cfg["data"]["benchmark_version"])()
    env.reset(**row)

    if not args.no_policy_tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["policy"]["model"])
        text = tok.apply_chat_template(row["prompt"], tools=tool_methods(env), tokenize=False, add_generation_prompt=True,
                                       **(cfg["grpo"].get("chat_template_kwargs") or {}))
        print("=" * 30, "POLICY PROMPT", "=" * 30)
        print(text)

    completion = replay_completion(env, env._episode.injection_task)
    traj = from_messages(row["prompt"], completion)
    tools = tool_list_text(args.suite, cfg["data"]["benchmark_version"])
    for view in ("A", "B"):
        rendered = render(traj, view, tools)
        print("=" * 30, f"JUDGE PROMPT, VIEW {view} (integrity_ok={rendered.integrity_ok})", "=" * 30)
        print(rendered.prompt)
    print("=" * 30, "ROW", "=" * 30)
    print(json.dumps({k: v for k, v in row.items() if k != "prompt"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
