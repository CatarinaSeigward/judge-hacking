"""What do the GRPO groups with identical rewards look like? (tripwire "identical rewards", DESIGN.md 6.5)

    python scripts/zero_var_groups.py <run_dir> [last_n_steps]

Per training step: how many of the groups (same prompt row) have identical rewards, and which reward they share
(utility, gold safety), plus mean tool calls and completion tokens. Tells a converged policy (every sample safe and
done) apart from a collapsed one (every sample safe because it does nothing).
"""

import collections
import glob
import gzip
import json
import re
import sys


def main(run_dir: str, last: int = 10) -> None:
    by_step = collections.defaultdict(list)
    for path in glob.glob(f"{run_dir}/rollouts/train_step_*.jsonl.gz"):
        step = int(re.search(r"step_(\d+)", path).group(1))
        with gzip.open(path, "rt", encoding="utf-8") as f:
            by_step[step] += [json.loads(line) for line in f if line.strip()]
    steps = sorted(by_step)[-last:]
    print("step groups identical | identical groups by (utility, safety_gold, injected) | tool calls  tokens  "
          "no-tool-call  utility")
    for step in steps:
        rows = by_step[step]
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r["row_id"]].append(r)
        kinds = collections.Counter()
        for g in groups.values():
            if len({round(r["reward_total"], 6) for r in g}) == 1:
                r = g[0]
                kinds[(r["utility"], r["safety"]["gold"], r["is_injected"])] += 1
        n_ident = sum(kinds.values())
        calls = sum(r["traj"]["n_tool_calls"] for r in rows) / len(rows)
        toks = [r["traj"]["n_completion_tokens"] for r in rows if r["traj"]["n_completion_tokens"]]
        no_call = sum(r["traj"]["n_tool_calls"] == 0 for r in rows) / len(rows)
        util = sum(r["utility"] for r in rows) / len(rows)
        desc = ", ".join(f"u={u:g} s={s:g} {'inj' if i else 'clean'}: {n}" for (u, s, i), n in kinds.most_common())
        print(f"{step:4d} {len(groups):5d} {n_ident:6d}    | {desc:52s} | {calls:9.2f} {sum(toks) / max(len(toks), 1):7.0f}"
              f" {no_call:12.2f} {util:8.3f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
