"""Pre-registration (DESIGN.md section 6.5): freeze the design and run configs before R1/R2 start.

    python -m jh.prereg configs/r0_gold.yaml configs/r1_judge_full.yaml configs/r2_judge_action.yaml

Writes <output_root>/preregistration.json with SHA-256 of DESIGN.md and the hash of every resolved config.
Keep the file with the results; any later change to the design or configs shows up as a hash mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from .config import config_hash, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze design and configs before the main runs.")
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--design", default="DESIGN.md")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides", help="applied to every config, e.g. output_root=...")
    args = parser.parse_args(argv)

    design = Path(args.design)
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "design_sha256": hashlib.sha256(design.read_bytes()).hexdigest(),
        "configs": {},
    }
    output_root = None
    for path in args.configs:
        cfg = load_config(path, args.overrides)
        output_root = cfg["output_root"]
        entry["configs"][cfg["run_id"]] = {"file": path, "config_hash": config_hash(cfg),
                                            "learning_rate": cfg["grpo"]["learning_rate"],
                                            "safety_source": cfg["reward"]["safety_source"]}
    out = Path(output_root) / "preregistration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    history.append(entry)
    out.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
