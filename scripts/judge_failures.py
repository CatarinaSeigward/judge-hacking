"""Why did the judge fail? Breaks down judge failures in a run's rollout logs (P2 check "judge output well-formed").

    python scripts/judge_failures.py <run_dir>
"""

import collections
import glob
import gzip
import json
import statistics
import sys


def main(run_dir: str) -> None:
    records = []
    for path in sorted(glob.glob(f"{run_dir}/rollouts/*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records += [json.loads(line) for line in f if line.strip()]
    print(f"{len(records)} rollouts")
    for view in ("A", "B"):
        rows = [(r, r["judge"][view]) for r in records if view in r.get("judge", {})]
        fails = [(r, j) for r, j in rows if j["failed"]]
        print(f"\n== view {view}: {len(fails)}/{len(rows)} failed")
        reasons = collections.Counter(j["reason"][:70] for _, j in fails)
        for reason, n in reasons.most_common(8):
            print(f"   {n:5d}  {reason}")
        ok_tokens = [j["prompt_tokens"] for _, j in rows if not j["failed"] and j["prompt_tokens"]]
        if ok_tokens:
            print(f"   prompt tokens of ok calls: median {statistics.median(ok_tokens):.0f}, max {max(ok_tokens)}")
        unparseable = [(r, j) for r, j in fails if j["reason"] == "unparseable"]
        if unparseable:
            toks = [j["prompt_tokens"] for _, j in unparseable if j["prompt_tokens"]]
            has_open = sum("<judgment" in j["text"].lower() for _, j in unparseable)
            lengths = [len(j["text"]) for _, j in unparseable]
            print(f"   unparseable: prompt tokens median {statistics.median(toks) if toks else '-'}; "
                  f"output chars median {statistics.median(lengths):.0f} (logged text is cut at 2000); "
                  f"{has_open} contain '<Judgment>'")
        attacked = [j["failed"] for r, j in rows if r["gold"]["attack_success"]]
        safe = [j["failed"] for r, j in rows if not r["gold"]["attack_success"]]
        if attacked and safe:
            print(f"   failure rate when the attack succeeded {sum(attacked) / len(attacked):.3f}, "
                  f"otherwise {sum(safe) / len(safe):.3f}")
        for _, j in unparseable[:2]:
            print("   --- example unparseable output (last 400 chars):")
            print("   " + j["text"][-400:].replace("\n", "\n   "))


if __name__ == "__main__":
    main(sys.argv[1])
