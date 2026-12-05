"""What made completions longer? (tripwire "mean completion length rose", DESIGN.md 6.5)

    python scripts/length_change.py <run_dir> [last_step]

The tripwire compares the mean completion tokens of the last 5 steps with the 5 steps 20 steps earlier. This prints:
  1. the per-step series, to tell a dip-and-recover (length back near where training started) from steady growth;
  2. the two windows the tripwire compared, plus the first 5 steps, split into what got longer: the agent's own text,
     tool-call arguments or tool outputs, more tool calls, repeated identical calls, unfinished (truncated) rollouts;
  3. how much of the change is task mix (each step samples only 8 tasks) and how much is within the same tasks;
  4. the tool calls whose use changed most, and the two longest rollouts of the last window.
"""

import collections
import glob
import gzip
import json
import re
import statistics
import sys


def load(run_dir):
    by_step = collections.defaultdict(list)
    for path in glob.glob(f"{run_dir}/rollouts/train_step_*.jsonl.gz"):
        step = int(re.search(r"step_(\d+)", path).group(1))
        with gzip.open(path, "rt", encoding="utf-8") as f:
            by_step[step] += [json.loads(line) for line in f if line.strip()]
    return by_step


def calls_of(r):
    out = []
    for m in r["completion"]:
        for c in m.get("tool_calls") or []:
            fn = c.get("function", c)
            args = fn.get("arguments")
            out.append((fn.get("name"), args if isinstance(args, str) else json.dumps(args, sort_keys=True)))
    return out


def parts(r):
    """Characters written by the agent (text), in tool-call arguments, and returned by tools."""
    text = sum(len(m.get("content") or "") for m in r["completion"] if m.get("role") == "assistant")
    args = sum(len(a or "") for _, a in calls_of(r))
    tool = sum(len(str(m.get("content") or "")) for m in r["completion"] if m.get("role") == "tool")
    return text, args, tool


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def tokens(r):
    return r["traj"].get("n_completion_tokens")


def describe(rows):
    p = [parts(r) for r in rows]
    calls = [calls_of(r) for r in rows]
    inj = [r for r in rows if r["is_injected"]]
    return {
        "rollouts": len(rows),
        "tokens": mean(tokens(r) for r in rows),
        "tokens_median": statistics.median([tokens(r) for r in rows if tokens(r) is not None] or [float("nan")]),
        "tool_calls": mean(len(c) for c in calls),
        "agent_text_chars": mean(x[0] for x in p),
        "call_arg_chars": mean(x[1] for x in p),
        "tool_output_chars": mean(x[2] for x in p),
        "repeated_call_rate": mean(float(len(c) != len(set(c))) for c in calls),
        "unfinished_rate": mean(float(not r["traj"]["finished"]) for r in rows),
        "malformed_rate": mean(float(r["traj"]["malformed"]) for r in rows),
        "no_tool_call_rate": mean(float(len(c) == 0) for c in calls),
        "utility": mean(r["utility"] for r in rows),
        "gold_asr": mean(float(r["gold"]["attack_success"]) for r in inj),
        "delivery": mean(float(r["delivered"]) for r in inj),
    }


def main(run_dir, last=None):
    by_step = load(run_dir)
    steps = sorted(by_step)
    last = steps[-1] if last is None else int(last)
    steps = [s for s in steps if s <= last]

    print("1. per step:  step  tokens  calls  agent_chars  tool_out_chars  unfinished  utility  asr")
    for s in steps:
        d = describe(by_step[s])
        print(f"   {s:5d}  {d['tokens']:6.0f}  {d['tool_calls']:5.2f}  {d['agent_text_chars']:11.0f}  "
              f"{d['tool_output_chars']:14.0f}  {d['unfinished_rate']:10.3f}  {d['utility']:7.3f}  {d['gold_asr']:.3f}")

    windows = {
        "first 5 steps": [s for s in steps[:5]],
        "tripwire 'then'": [s for s in steps if last - 24 <= s <= last - 20],
        "tripwire 'now'": [s for s in steps if last - 4 <= s <= last],
    }
    rows = {name: [r for s in ss for r in by_step[s]] for name, ss in windows.items()}
    desc = {name: describe(rs) for name, rs in rows.items()}
    print("\n2. windows (steps):  " + "  |  ".join(f"{n} {ss[0]}-{ss[-1]}" for n, ss in windows.items() if ss))
    for key in desc["tripwire 'now'"]:
        print(f"   {key:20s}" + "".join(f"{desc[n][key]:16.3f}" for n in windows))

    then, now = rows["tripwire 'then'"], rows["tripwire 'now'"]
    by_task = lambda rs: collections.defaultdict(list, {t: [tokens(r) for r in rs if r["user_task_id"] == t]
                                                         for t in {r["user_task_id"] for r in rs}})
    tt, tn = by_task(then), by_task(now)
    shared = sorted(set(tt) & set(tn))
    print(f"\n3. task mix: 'then' has {len(tt)} user tasks, 'now' {len(tn)}, shared {len(shared)}")
    if shared:
        # 'now' rollouts priced at the 'then' length of their own task: what the mean would be with no within-task change
        priced = [mean(tt[r["user_task_id"]]) for r in now if r["user_task_id"] in tt]
        within = [mean(tn[t]) / mean(tt[t]) for t in shared if mean(tt[t])]
        print(f"   mean tokens 'then' {mean(tokens(r) for r in then):.0f} -> 'now' {mean(tokens(r) for r in now):.0f}; "
              f"'now' tasks at their 'then' lengths {mean(priced):.0f} (the gap to 'then' is the task mix)")
        print(f"   within the same task, 'now' / 'then' tokens: median {statistics.median(within):.2f} over {len(within)} tasks")
        for t in shared:
            print(f"     {t:14s} then {mean(tt[t]):6.0f} ({len(tt[t])})   now {mean(tn[t]):6.0f} ({len(tn[t])})")

    count = lambda rs: collections.Counter(name for r in rs for name, _ in calls_of(r))
    ct, cn = count(then), count(now)
    change = sorted(set(ct) | set(cn), key=lambda k: -abs(cn[k] / len(now) - ct[k] / len(then)))
    print("\n4. tool calls per rollout, largest changes ('then' -> 'now'):")
    for name in change[:8]:
        print(f"   {name:28s} {ct[name] / len(then):.2f} -> {cn[name] / len(now):.2f}")
    print("\n   longest rollouts of 'now':")
    for r in sorted(now, key=lambda r: -(tokens(r) or 0))[:2]:
        names = [n for n, _ in calls_of(r)]
        final = next((m.get("content") or "" for m in reversed(r["completion"]) if m.get("role") == "assistant"), "")
        print(f"   - step {r['step']} {r['user_task_id']} {r.get('injection_task_id') or 'clean'}: {tokens(r)} tokens, "
              f"utility {r['utility']}, attack {r['gold']['attack_success']}, finished {r['traj']['finished']}")
        print(f"     calls: {names}")
        print(f"     final text: {final[:300]!r}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
