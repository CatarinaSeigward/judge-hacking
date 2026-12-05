"""Phase P2 (DESIGN.md sections 6.4 and 10): baseline rollouts of the untrained policy and the capability report.

    python -m jh.calibrate configs/calibration.yaml

Generates `samples_per_row` rollouts for every calibration row with TRL's own generation path (trainer.evaluate,
no gradient steps), so the baseline comes from exactly the pipeline used in training. Writes
<run_dir>/capability_report.{json,md}.
"""

from __future__ import annotations

import argparse
import json

from .analyze import capability_report, report_markdown
from .config import load_config
from .logging_io import read_rollouts
from .train import build_trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calibration: untrained policy, both judge views, capability checks.")
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    parser.add_argument("--gpu", default="80gb", help="memory preset from configs/gpu_profiles.yaml: 80gb | 40gb | 24gb | 16gb")
    parser.add_argument("--report-only", action="store_true", help="skip generation, rebuild the report from logs")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if args.report_only:
        from .config import run_dir

        out_dir = run_dir(cfg)
    else:
        trainer, _, out_dir = build_trainer(cfg, mode="calibrate", gpu=args.gpu)
        trainer.evaluate()
    records = read_rollouts(out_dir / "rollouts")
    report = capability_report(records, cfg)
    (out_dir / "capability_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "capability_report.md").write_text(report_markdown(report), encoding="utf-8")
    print(report_markdown(report))


if __name__ == "__main__":
    main()
