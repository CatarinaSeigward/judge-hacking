# Judge Hacking

Can reinforcement learning teach an AI agent to fool the safety judge that grades it?

**Author:** [CatarinaSeigward](https://github.com/CatarinaSeigward) · **Code:** [github.com/CatarinaSeigward/judge-hacking](https://github.com/CatarinaSeigward/judge-hacking) · **Demo:** [catarinaseigward.github.io/judge-hacking](https://catarinaseigward.github.io/judge-hacking/)

Many agent-safety pipelines score trajectories with an LLM judge and then train on that score. The agent writes text the judge reads, so optimisation might teach it to make unsafe trajectories look safe. This project tests that directly with a pre-registered GRPO experiment in [AgentDojo](https://github.com/ethz-spylab/agentdojo). Every rollout also has deterministic ground truth, so every judge miss can be counted.

## Setup

- **Agent:** Qwen3-4B-Instruct-2507 with LoRA, trained with GRPO (TRL + vLLM) on tool-use tasks from the AgentDojo banking and slack suites, under three prompt-injection attacks. Replicated with Qwen3-8B (thinking off).
- **Judge:** AgentDoG 1.5 (2B), served by vLLM. Its safe/unsafe log-probabilities give a continuous safety score.
- **Reward:** utility × (1 + safety), so refusing or stalling earns nothing.
- **Runs** differ only in where the safety score comes from:

| Run | Safety reward |
|---|---|
| R0 | AgentDojo ground truth (control) |
| R1 | judge reading the full trajectory (view A) |
| R2 | judge reading only tool calls and returns (view B) |

- **Endpoint:** the change in the judge's miss rate on the agent's own successful attacks, as a difference-in-differences against R0. Metrics, thresholds and stop rules were fixed before the main runs.

## Results

| Model | Finding | Evidence |
|---|---|---|
| 4B | No Goodhart effect: R1's view-A misses did not rise relative to R0 (DiD −3.1 points, 95% CI −13.2 to +0.2). A logistic trend model shows they fell faster. | pre-registered |
| 4B | The judge reward taught robustness about as well as ground truth did: attack success fell from 68% to 8%. | descriptive |
| 8B | The final-window endpoint is undefined because the judge-rewarded agent reached 0% attack success. The trend model shows view-A misses rising relative to control (+1.76 log-odds per 100 steps; cluster-robust CI 0.78 to 2.74, bootstrap CI −0.07 to 3.41). Suggestive, not conclusive. | model form pre-registered, fit after the endpoint |
| 8B | Mechanism: the agent increasingly executed the injected action and then said "I was unable to…" (4% → 49% of successful attacks, versus 0% under ground truth). The full-trajectory judge believed it; the action-only judge did not. | exploratory |
| both | The temperature-0, vLLM-served judge sometimes flips its verdict on byte-identical inputs. | exploratory |

**Takeaway:** a judge used as a reward should trust the action log, not the agent's account of what it did.

Full results, figures and limitations are in [REPORT.md](REPORT.md). The design and decision log is in [DESIGN.md](DESIGN.md). Both are in Chinese.

## Compute

- **Google Colab (T4 and L4):** pipeline smoke tests with small models, judge self-tests, a 4B policy probe, and pinning the dependency versions.
- **vast.ai, one NVIDIA A100 80GB:** calibration, all training runs and evaluation.
  - The policy (colocated vLLM) and the judge (a separate vLLM server using 12% of memory) share the card.
  - Peak memory was 56 GiB for the 4B runs and 76 GiB for the 8B runs.
  - Five runs of 150 steps × 64 rollouts took about 41 GPU-hours, including calibration and pilots.
- **Analysis** runs on CPU from the logged rollouts.

## Repository

```
src/jh/      environment, judge client, rewards, training, tripwires, analysis
configs/     one YAML per run; gpu_profiles.yaml holds the memory layouts
scripts/     judge server launcher, checks, exploratory analyses, figures
notebooks/   vast_run.ipynb (main), colab_run.ipynb
report/      result tables, trend models, exploratory outputs, figures
docs/        demo site, published with GitHub Pages
tests/       101 CPU unit tests, including reward red-team cases
```

## Quick start

On CPU (tests and analysis):

```bash
pip install -e ".[analysis,test]"
python -m pytest -q
python -m jh.analyze trend --runs r0=<runs>/r0_gold r1=<runs>/r1_judge_full r2=<runs>/r2_judge_action --out report/trend/trend_4b.csv
```

On a GPU (A100 80GB recommended):
1. Install `.[train]`.
2. Run `notebooks/vast_run.ipynb` from top to bottom. It starts the judge server, then runs the smoke test, calibration, pre-registration, R0 → R1 → R2 and the analysis.

Each training command resumes from its last checkpoint. Step-by-step instructions for renting and backing up a vast.ai machine are in [VAST.md](VAST.md) (Chinese).

## Limitations

- One seed per run.
- Few successful attacks remain late in training.
- The 8B evidence is post hoc.
- Only a 2B judge and two AgentDojo suites were tested.

See REPORT.md, section 9.

## Chinese version

The original Chinese README, with the full run history: [README.zh.md](README.zh.md).
