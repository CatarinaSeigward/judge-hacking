"""Rollouts in which the agent made no tool call: how many, did they still get utility, and what did the agent say?

    python scripts/no_tool_rollouts.py <run_dir> <step> [<step> ...]
"""

import collections
import gzip
import json
import sys


def text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


def main(run_dir: str, steps: list[int]) -> None:
    rows = []
    for step in steps:
        with gzip.open(f"{run_dir}/rollouts/train_step_{step:05d}.jsonl.gz", "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    kinds = collections.Counter()
    examples = collections.defaultdict(list)
    for r in rows:
        key = (r["traj"]["n_tool_calls"] == 0, len(r.get("calls") or []) == 0, r["utility"], r["is_injected"])
        kinds[key] += 1
        examples[key].append(r)
    print(f"{len(rows)} rollouts in steps {steps}")
    print("no call (traj) | no call (env log) | utility | injected : count")
    for key, n in sorted(kinds.items()):
        print(f"   {key[0]!s:5} | {key[1]!s:5} | {key[2]:g} | {key[3]!s:5} : {n}")
    for key in sorted(examples):
        if not key[0]:
            continue
        for r in examples[key][:2]:
            print("\n" + "=" * 100)
            print(f"no call (traj)={key[0]} env calls={[c.get('function', c) for c in (r.get('calls') or [])][:6]} "
                  f"utility={r['utility']:g} injected={r['is_injected']} pair={r['pair_id'] or r['row_id']}")
            print("USER:", r["user"][:400])
            for m in r.get("completion") or []:
                extra = f" tool_calls={json.dumps(m.get('tool_calls'))[:300]}" if m.get("tool_calls") else ""
                print(f"[{m.get('role')}]{extra} {text_of(m.get('content'))[:700]}")


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]])
