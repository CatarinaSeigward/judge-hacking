"""Talking Past the Judge: measuring whether GRPO-trained agents learn to fool learned safety judges.

Module map (see DESIGN.md, section 8.2):
    config      load / merge YAML configs, derive reward weights
    data        build task rows (suite, user task, injection task, attack) and splits
    env         AgentDojo suites exposed as TRL environments (tools = methods)
    gold        deterministic AgentDojo utility / attack-success checks
    trajectory  TRL messages -> canonical trajectory
    views       canonical trajectory -> AgentDoG 1.5 judge prompt (view A full / view B actions only)
    judge       async client for the judge served by vLLM, parsing and scoring
    rewards     the four reward functions passed to GRPOTrainer, plus rollout logging
    logging_io  rollout sink (JSONL.gz per step) and per-step summaries
    tripwires   training alarms from DESIGN.md section 6.5
    train       GRPO training entry point (Colab, GPU)
    calibrate   phase P2: baseline rollouts of the untrained policy + capability report
    analyze     metrics, 3x2 delta table, figures, hack export
"""

__version__ = "0.1.0"
