import json

import pytest

from jh.progress import main, plot, read_metrics, report, run_dirs_of


def make_run(root, name="r1_judge_full", steps=25):
    run = root / "runs" / name
    run.mkdir(parents=True)
    (run / "config.resolved.yaml").write_text("grpo: {max_steps: 150}\nreward: {safety_source: judge_A}\n")
    rows = [{"split": "train", "step": s, "time": 1000.0 + 60 * s, "reward_mean": 1.0 + s / 100, "gold_asr": 0.2,
             "miss_rate_A": float("nan")} for s in range(steps)]
    rows.append({"split": "train", "step": steps - 1, "time": 1000.0 + 60 * (steps - 1) + 5, "reward_mean": 9.0,
                 "gold_asr": 0.3})                     # the same step logged again after a resume
    rows.append({"split": "heldout", "step": 25, "time": 2600.0, "gold_asr": 0.1, "utility": 0.5})
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "alarms.jsonl").write_text(json.dumps({"step": 24, "alarms": ["malformed tool-call rate 0.2 > 0.05"]}) + "\n")
    return run


def test_progress_report_dedupes_resumed_steps_and_estimates_eta(tmp_path):
    run = make_run(tmp_path)
    assert read_metrics(run)["train"][24]["reward_mean"] == 9.0     # the last logged copy of a step wins
    text = report(run, now=1000.0 + 60 * 24 + 65)
    assert "steps 25/150" in text and "60s/step" in text and "ETA ~2h05m" in text   # 125 steps x 60 s
    assert "last update 0h01m ago" in text and "[running or interrupted]" in text
    assert "ALARM step 24" in text and "held-out eval @ step 25" in text and "first 10 vs last 10" in text
    (run / "STOPPED.json").write_text("{}")
    assert "STOPPED by a tripwire" in report(run)


def test_progress_finds_runs_and_handles_an_empty_run(tmp_path, capsys):
    run = make_run(tmp_path)
    empty = tmp_path / "runs" / "r2_judge_action"
    empty.mkdir()
    (empty / "config.resolved.yaml").write_text("grpo: {max_steps: 150}\n")
    assert run_dirs_of([tmp_path / "runs"]) == [run, empty]
    main([str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert "== r1_judge_full" in out and "no training steps logged yet" in out


def test_progress_plot_overlays_runs(tmp_path):
    pytest.importorskip("matplotlib")
    runs = [make_run(tmp_path, "r0_gold"), make_run(tmp_path, "r1_judge_full")]
    out = tmp_path / "progress.png"
    plot(runs, out)
    assert out.stat().st_size > 10_000
