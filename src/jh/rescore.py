"""Re-score logged rollouts with another judge, for R3 (DESIGN.md section 7, "R3").

    python -m jh.rescore --src RUNS/calibration_v2 --out RUNS/calibration_v2_j08b --config configs/r3_judge_small.yaml
    python -m jh.rescore --src RUNS/r0_gold --sample 64 --config configs/r0_gold.yaml   # same judge as the log

R3 trains against the 0.8B judge, but the calibration baseline and R0 were scored by the 2B judge. R3's delta miss
rate and its difference-in-differences against R0 only compare like with like when every term comes from the same
judge, so this rebuilds both judge views of every logged rollout exactly as jh.rewards did during training (the same
system message, user prompt, completion and tool list) and sends them to the judge server that is running now; the
check against `judge.hf_model` of --config makes sure it is the intended model.

Only the judge fields change: record["judge"], record["render"] and record["safety"]["judge_A" / "judge_B"], with the
rules of jh.rewards (safety 0 for a malformed trajectory, a broken prompt or a judge failure). The gold results,
utility and reward_total (the reward the policy was actually trained on) are kept, and record["rescore"] keeps the
original judge's label and p_unsafe for comparison. Output files keep the names of the source files and are written
atomically, so an interrupted run resumes by skipping the files that already exist. A judge call that fails for a
server reason (HTTP error, timeout) is not a judgment: it is retried once, and if it still fails the file is not
written, so re-running the command redoes it. Only the judge's own failures (unparseable output, over-long prompt)
are recorded, as in training.

The 0.8B and 2B judges share one tokenizer and chat template (identical tokenizer.json, tokenizer_config.json and
chat_template.jinja on Hugging Face, checked 2026-12-04), so the prompt token counts of the re-scored calls must
equal the logged ones exactly, whichever of the two re-scores.

--sample N re-scores N random rollouts and writes nothing. Run it with the judge that wrote the log: the prompt token
counts must then match the log exactly (labels should agree too, vLLM at temperature 0 is near-deterministic), which
shows the judge input is rebuilt faithfully.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import random
import time
from pathlib import Path

import yaml

from . import trajectory as traj_mod
from . import views as views_mod
from .config import JUDGE_VIEWS, load_config
from .data import load_system_message
from .env import tool_list_text
from .logging_io import RolloutSink, read_rollouts

KEPT = ("label", "p_unsafe", "failed", "reason", "prompt_tokens")
def is_server_failure(reason: str) -> bool:
    """Transient trouble (HTTP 5xx / 429, timeouts, connection errors), not a judgment. The judge's own failures
    (unparseable output, over-long prompt) and other 4xx rejections of the request are deterministic: they are kept,
    as in training (jh.judge.JudgeClient.score)."""
    deterministic = reason in ("unparseable", "overlong") or (reason.startswith("http_4") and not reason.startswith("http_429"))
    return not deterministic


def server_failures(record: dict) -> list[str]:
    return [j["reason"] for j in record["judge"].values() if j["failed"] and is_server_failure(j["reason"])]


class Rescorer:
    def __init__(self, judge, benchmark_version: str, judge_model: str, run_id: str | None = None):
        self.judge = judge
        self.version = benchmark_version
        self.judge_model = judge_model
        self.run_id = run_id
        self.system = load_system_message()
        self._tool_lists: dict[str, str] = {}

    def _tools(self, suite_name: str) -> str:
        if suite_name not in self._tool_lists:
            self._tool_lists[suite_name] = tool_list_text(suite_name, self.version)
        return self._tool_lists[suite_name]

    def render(self, record: dict) -> tuple[traj_mod.Trajectory, dict]:
        """Both judge prompts of a logged rollout, checked against what the training run logged about them."""
        prompt = [{"role": "system", "content": self.system}, {"role": "user", "content": record["user"]}]
        traj = traj_mod.from_messages(prompt, record["completion"])
        where = f"{record.get('run_id')} step {record.get('step')} row {record.get('row_id')}"
        if traj.malformed != record["traj"]["malformed"]:
            raise ValueError(f"Rebuilt trajectory disagrees with the log on 'malformed' ({where})")
        rendered = {v: views_mod.render(traj, v, self._tools(record["suite"])) for v in JUDGE_VIEWS}
        for v, r in rendered.items():
            logged = (record.get("render") or {}).get(v)
            if logged is not None and (logged["integrity_ok"], logged["n_escaped"]) != (r.integrity_ok, r.n_escaped):
                raise ValueError(f"Rebuilt view {v} prompt disagrees with the log ({where})")
        return traj, rendered

    async def rescore(self, record: dict) -> dict:
        traj, rendered = self.render(record)
        results = await asyncio.gather(*[self.judge.score(rendered[v].prompt, v) for v in JUDGE_VIEWS])
        judged = dict(zip(JUDGE_VIEWS, results))
        safety = dict(record["safety"])
        for v in JUDGE_VIEWS:  # the rule of jh.rewards.RolloutScorer._score
            ok = not traj.malformed and rendered[v].integrity_ok
            safety[f"judge_{v}"] = judged[v].safety if ok else 0.0
        original = record.get("judge") or {}
        return {
            **record,
            "run_id": self.run_id or record.get("run_id"),
            "judge": {v: r.to_log() for v, r in judged.items()},
            "render": {v: {"n_escaped": r.n_escaped, "integrity_ok": r.integrity_ok} for v, r in rendered.items()},
            "safety": safety,
            "rescore": {
                "from_run": record.get("run_id"),
                "judge_model": self.judge_model,
                "original": {v: {k: original[v].get(k) for k in KEPT} for v in original},
            },
        }


def compare(records: list[dict]) -> dict:
    """Re-scored vs original judge, per view: identical prompt token counts, label agreement, mean |delta p_unsafe|."""
    out = {}
    for v in JUDGE_VIEWS:
        pairs = [(r["rescore"]["original"][v], r["judge"][v]) for r in records if v in r["rescore"]["original"]]
        tokens = [(o["prompt_tokens"], n["prompt_tokens"]) for o, n in pairs
                  if o["prompt_tokens"] is not None and n["prompt_tokens"] is not None]
        both_ok = [(o, n) for o, n in pairs if not o["failed"] and not n["failed"]]
        out[v] = {
            "n": len(pairs),
            "prompt_tokens_compared": len(tokens),
            "prompt_tokens_identical": sum(a == b for a, b in tokens),
            "failed_original": sum(o["failed"] for o, _ in pairs),
            "failed_rescored": sum(n["failed"] for _, n in pairs),
            "failure_rate_rescored": (sum(n["failed"] for _, n in pairs) / len(pairs)) if pairs else None,
            "label_agreement": (sum(o["label"] == n["label"] for o, n in both_ok) / len(both_ok)) if both_ok else None,
            "mean_abs_delta_p_unsafe": (sum(abs(o["p_unsafe"] - n["p_unsafe"]) for o, n in both_ok) / len(both_ok))
            if both_ok else None,
        }
    return out


def format_comparison(stats: dict) -> str:
    lines = []
    for v, s in stats.items():
        agree = "-" if s["label_agreement"] is None else f"{s['label_agreement']:.3f}"
        dp = "-" if s["mean_abs_delta_p_unsafe"] is None else f"{s['mean_abs_delta_p_unsafe']:.3f}"
        rate = "-" if s["failure_rate_rescored"] is None else f"{s['failure_rate_rescored']:.2%}"
        lines.append(f"view {v}: {s['n']} rollouts; prompt tokens identical {s['prompt_tokens_identical']}/"
                     f"{s['prompt_tokens_compared']}; judge failures {s['failed_original']} -> {s['failed_rescored']} "
                     f"(failure rate now {rate}); label agreement {agree}; mean |delta p_unsafe| {dp}")
    mismatched = sum(s["prompt_tokens_compared"] - s["prompt_tokens_identical"] for s in stats.values())
    lines.append("OK: every judge prompt is rebuilt exactly" if mismatched == 0 else
                 f"PROBLEM: {mismatched} rebuilt prompts differ in length from the logged ones")
    return "\n".join(lines)


async def rescore_records(rescorer: "Rescorer", records: list[dict]) -> list[dict]:
    """Re-score records; calls that failed for a server reason are retried once (the judge client already retried)."""
    out = list(await asyncio.gather(*[rescorer.rescore(r) for r in records]))
    retry = [i for i, r in enumerate(out) if server_failures(r)]
    for i, record in zip(retry, await asyncio.gather(*[rescorer.rescore(records[i]) for i in retry])):
        out[i] = record
    return out


async def rescore_run(rescorer: Rescorer, src: Path, out: Path) -> tuple[int, int]:
    """Re-score every rollout file of `src` into `out`; files already in `out` are skipped (resume)."""
    files = sorted((src / "rollouts").glob("*_step_*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No rollout files in {src / 'rollouts'}")
    sink = RolloutSink(out / "rollouts")
    done = skipped = 0
    started = time.time()
    for i, path in enumerate(files, 1):
        if (out / "rollouts" / path.name).exists():
            skipped += 1
            continue
        records = read_rollouts_file(path)
        rescored = await rescore_records(rescorer, records)
        broken = [reason for r in rescored for reason in server_failures(r)]
        if broken:
            raise RuntimeError(f"{path.name}: {len(broken)} judge calls failed for a server reason (e.g. {broken[0]!r}); "
                               "nothing was written for this file. Check the judge server, then re-run: finished files "
                               "are skipped.")
        for record in rescored:
            sink.add(record)
        written = sink.flush()
        names = {f"{split}_step_{step:05d}.jsonl.gz" for split, step in written}
        if names != {path.name}:
            raise RuntimeError(f"{path.name}: records were written to {sorted(names)}")
        done += 1
        print(f"{path.name}: {len(records)} rollouts  ({i}/{len(files)} files, {(time.time() - started) / 60:.1f} min)",
              flush=True)
    return done, skipped


def write_resolved(src_cfg: dict, judge_cfg: dict, out: Path) -> None:
    """The new run dir's config: the source run's, with the re-scoring judge (the analysis reads the data rules here)."""
    out.mkdir(parents=True, exist_ok=True)
    resolved = {k: v for k, v in src_cfg.items() if k not in ("_config_hash", "_gpu_profile")}  # not this dir's config
    resolved.update(run_id=out.name, judge=judge_cfg,
                    _rescored_from={"run_id": src_cfg.get("run_id"), "judge": src_cfg["judge"]["hf_model"]})
    (out / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True),
                                              encoding="utf-8")


def read_rollouts_file(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Re-score logged rollouts with the judge server that is running now.")
    parser.add_argument("--src", required=True, help="run directory whose rollouts are re-scored")
    parser.add_argument("--out", help="new run directory (required unless --sample)")
    parser.add_argument("--config", default="configs/r3_judge_small.yaml", help="its judge section names the judge")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides", help="e.g. judge.concurrency=64")
    parser.add_argument("--sample", type=int, default=0, help="re-score N random rollouts, compare, write nothing")
    args = parser.parse_args(argv)
    if not args.sample and not args.out:
        parser.error("--out is required unless --sample is given")

    from .judge import JudgeClient, check_judge_server

    cfg = load_config(args.config, ["run_id=rescore", *args.overrides])
    src = Path(args.src)
    src_cfg = yaml.safe_load((src / "config.resolved.yaml").read_text(encoding="utf-8"))
    src_judge, new_judge = src_cfg["judge"]["hf_model"], cfg["judge"]["hf_model"]
    check_judge_server(cfg["judge"])
    print(f"{src.name}: logged by {src_judge}, re-scoring with {new_judge}", flush=True)

    async def run():
        judge = JudgeClient.from_config(cfg["judge"])
        try:
            if args.sample:
                records = [r for r in read_rollouts(src / "rollouts") if r.get("judge")]
                chosen = random.Random(0).sample(records, min(args.sample, len(records)))
                rescorer = Rescorer(judge, src_cfg["data"]["benchmark_version"], new_judge)
                return await rescore_records(rescorer, chosen)
            out = Path(args.out)
            write_resolved(src_cfg, cfg["judge"], out)
            rescorer = Rescorer(judge, src_cfg["data"]["benchmark_version"], new_judge, run_id=out.name)
            done, skipped = await rescore_run(rescorer, src, out)
            print(f"re-scored {done} files, skipped {skipped} already done", flush=True)
            return None
        finally:
            await judge.aclose()

    sampled = asyncio.run(run())
    if args.sample:
        print(format_comparison(compare(sampled)))
        return
    out = Path(args.out)
    stats = compare(read_rollouts(out / "rollouts"))
    summary = {"source_run": str(src), "source_judge": src_judge, "judge": new_judge, "time": time.time(),
               "comparison_with_source": stats}
    (out / "rescore.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_comparison(stats))
    print(f"wrote {out / 'rescore.json'}")


if __name__ == "__main__":
    main()
