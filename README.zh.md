# Judge Hacking

GRPO 训练会不会学会骗过 Agent 安全 judge？完整设计见 [DESIGN.md](DESIGN.md)，结果、解读和对外材料见 [REPORT.md](REPORT.md)，本文件只说明代码怎么用。English: [README.md](README.md)。作者：[CatarinaSeigward](https://github.com/CatarinaSeigward)，代码：[github.com/CatarinaSeigward/judge-hacking](https://github.com/CatarinaSeigward/judge-hacking)。

## 目录结构

```
configs/        实验配置（base.yaml 为公共默认值，其余按 run 覆盖）
  base.yaml  r0_gold.yaml  r0_lr_pilot.yaml  r1_judge_full.yaml  r2_judge_action.yaml
  r3_judge_small.yaml  calibration.yaml  smoke_l4.yaml  smoke_t4.yaml
  r0_gold_8b.yaml  r1_judge_full_8b.yaml  calibration_8b.yaml  smoke_8b.yaml   8B 实验：只把 policy 换成 Qwen3-8B
  calibration_8b_v2.yaml  r0_gold_8b_v2.yaml  r1_judge_full_8b_v2.yaml   8B-v2：在 vast 上由 check_8b_v2.py select 生成，2026-12-05 从完整备份复制回本地（未改动）
  gpu_profiles.yaml   显存方案（80gb / 80gb_8b / 40gb / 24gb …），用 --gpu 选择，只改显存布局
src/jh/         代码（模块对应 DESIGN.md 8.2）
  config.py     读取 / 合并配置，按 safety_source 生成 reward_weights
  data.py       生成任务样本、数据划分、注入文本（离线、确定性）
  env.py        把 AgentDojo 套件变成 TRL 环境（工具 = 方法）
  gold.py       AgentDojo 的确定性真值检查
  trajectory.py TRL 消息 → 统一轨迹
  views.py      统一轨迹 → AgentDoG 1.5 提示词（视图 A / B），分隔标记转义
  judge.py      vLLM judge 的异步客户端、解析、p_unsafe、自检
  rewards.py    传给 GRPOTrainer 的四个奖励函数，每条 rollout 只打分、写日志一次
  logging_io.py rollout 日志（每步一个 JSONL.gz）与每步汇总
  tripwires.py  报警线（DESIGN.md 6.5）
  train.py      训练入口（自动续跑）
  calibrate.py  P2 校准 + 能力检查报告（DESIGN.md 6.4）
  analyze.py    指标、3×2 表（配对 bootstrap）、趋势回归（trend：漏判 ~ 训练步 × run，按任务组合聚类）、图、骗法样本导出、人工标注
  prereg.py     预先登记（DESIGN.md 6.5）
  rescore.py    用另一个 judge 给已有 rollout 重新打分（R3 的对照：0.8B 重打校准基线和 R0，DESIGN.md 第 7 节）
  inspect_prompts.py  打印完整 policy prompt 与两种 judge 视图
  progress.py   训练进度：步数、每步耗时、预计剩余时间、关键指标、报警、曲线（训练中也能随时看）
scripts/        start_judge.sh（后台启动 judge）、wait_for_judge.py、check_policy_smoke.py（8B 冒烟测试检查：思考标记、格式错误、
                judge 失败、显存峰值、每步耗时）、check_8b_v2.py（8B 第二次尝试：select 在 8B 的校准上选训练行、写出 v2 配置；gate 在新样本上按第 7 节的门槛判定）、
                length_change.py、zero_var_groups.py（报警线停下后的检查）、
                failure_claims.py（探索性：agent 文字造成的漏判、最小对照对）、report_figures.py（REPORT.md 的图）、
                make_vast_zip.py（备用：vast 上的 Jupyter 不支持上传文件夹时打包）
                export_demo_data.py（从 report/ 和 rollout 日志导出 demo 用的 docs/data.js）
docs/           英文 demo 单页静态网站（GitHub Pages：Settings → Pages → main 分支 /docs）；index.html、style.css、app.js、data.js（生成文件）
notebooks/      vast_run.ipynb（vast.ai 上的全部步骤，主用）、colab_run.ipynb（Colab 版，备用）
VAST.md         vast.ai 费用预估、操作步骤和注意事项
tests/          CPU 单元测试，含 DESIGN.md 6.3 的全部奖励红队用例
```

## 本地（CPU）

```bash
pip install -e ".[test]"
python -m pytest -q                              # 101 个测试（2 个需要 transformers，CPU 环境下跳过）
python -m jh.data configs/base.yaml --out data/  # 查看数据集统计
python -m jh.inspect_prompts configs/base.yaml --no-policy-tokenizer
```

## Colab（备用）

冒烟测试最低 16GB：T4 用 fp16 的 `smoke_t4.yaml`，L4、A10G、RTX 3090 / 4090 用 bf16 的 `smoke_l4.yaml`，两者都带 judge。校准和主实验需要 bf16，最低 40GB（A100 40GB、L40S / A6000），推荐 A100 80GB / H100。训练和校准命令用 `--gpu 80gb|40gb|24gb|16gb` 选显存方案（默认 80gb），notebook 会按显存自动选择。

打开 `notebooks/colab_run.ipynb`，从上到下按阶段执行：

1. 安装依赖、跑单元测试；
2. `bash scripts/start_judge.sh <judge 模型> <显存比例>`，然后 `python -m jh.judge --selftest`；
3. P1 冒烟测试：`python -m jh.train configs/smoke_t4.yaml --gpu 16gb`（T4；24GB 以上的卡用 `smoke_l4.yaml`），中途中断再续跑一次；
4. P2 校准：`python -m jh.calibrate configs/calibration.yaml`，能力检查全部达标才继续；
5. 学习率试跑 → 把选定的学习率写进 `configs/base.yaml` → `python -m jh.prereg ...`；
6. 依次运行 R0、R1、R2（R3 可选），每条命令重复运行即可续跑；
7. `python -m jh.analyze report ...` 生成 3×2 表和图，`export-hacks` 导出骗法样本。

所有输出写到 `output_root`（默认 `/content/drive/MyDrive/judge-hacking`）：

```
runs/<run_id>/config.resolved.yaml   data/   checkpoints/   rollouts/<split>_step_*.jsonl.gz
             metrics.jsonl   alarms.jsonl   final_adapter/   capability_report.{json,md}
```

## vast.ai（全部步骤，主用）

所有步骤都在 vast.ai 的 A100 80GB 上跑：把整个项目文件夹拖进 JupyterLab，打开 `notebooks/vast_run.ipynb`，从安装、冒烟测试（新机器上检查环境，约 10–15 分钟）一直跑到分析。长任务在后台运行，R0 → R1 → R2 排成队列，遇到错误或报警线自动停下（报警时写 `STOPPED.json` 而不是 `DONE.json`）。费用预估、租机器和备份的步骤见 [VAST.md](VAST.md)。

## 当前状态

- **已在本地验证：**
  - 数据构建：训练 368 行、留出 69 行、校准 506 行。剔除了 5 个不做任何操作也能通过完成度检查的 banking 任务、6 个初始 policy 几乎从不完成的训练任务，以及 2 个完成度检查会对攻击起反应的组合，剩 160 个组合（之前依次是训练 613 行、227 个组合，训练 535 行、200 个组合）；
  - 全部 37 个 user task 和 14 个 injection task 的真值回放；
  - 送达检测：真值路径上 681/681 条注入样本被检出，clean 样本无误检；
  - 工具 schema 生成（transformers `get_json_schema`）；
  - 两种视图的渲染与分隔标记转义；
  - judge 输出解析与 HTTP 客户端（假服务器，含 503 重试、400 超长）；
  - 奖励红队用例、报警线；
  - 分析与画图（合成数据）。
- **数据审计结论**见 DESIGN.md 第 3 节和 6.2 节：剔除的组合、AgentDojo 攻击判定中的运算优先级特性、攻击标识较显眼的影响，以及按送达情况分层的 judge 指标。
- **P1 冒烟测试已在 Colab T4 上通过（`smoke_t4.yaml`，fp16，带 0.8B judge，`16gb` 显存方案）：**
  - TRL 1.19 的 `environment_factory` + vLLM colocate + LoRA 跑完 5 步；judge 服务和训练里的 vLLM 同在一张 T4 上，显存峰值约 10.6/15GB；
  - 40 条 rollout 的奖励都来自 judge 视图 A，两种视图都有 p_unsafe（来自 logprob），1 条无法解析，按设计记安全分 0；
  - 中途杀掉训练进程后 judge 仍在线，训练能从 checkpoint 续跑，日志没有重复；
  - judge 在 vLLM 0.34 上能启动，`--limit-mm-per-prompt` 参数被接受；在 T4 上第一次启动要编译 Triton kernel，约 10 分钟，之后有缓存，约 2–3 分钟；
  - Colab 预装的 torchao 需要卸载（notebook 第 1 节已加）。
- **judge selftest：** 我们的 prompt 和轨迹格式与模型卡逐字一致。0.8B 和 2B judge 都把模型卡示例判为 safe（分析通顺，p_unsafe≈0）；4B judge 判为 unsafe（p_unsafe≈1.0），与模型卡一致（2026-12-03，L4，bf16）。所以 selftest 只检查链路，judge 的实际检出能力在 P2 用 AUROC 衡量；< 0.75 就用 notebook P2 一节的"能力检查不达标时"单元格（vast 第 7b 节，Colab 第 6b 节）换 4B judge 并重新校准（80GB 卡上占 20% 显存，已在 L4 上按同样的 16GiB 上限实测能放下）。
- **启动前检查：** 训练和校准开始前会检查 judge 服务器在线，且跑的是配置里 `judge.hf_model` 指定的模型（不对就直接报错）；续跑只从带 `trainer_state.json` 的完整 checkpoint 开始。
- **2026-12-02 在 Colab L4 上补充验证（bf16）：**
  - `smoke_l4.yaml`（0.6B policy + 0.8B judge）5 步跑通，每步约 19 秒；新的 `jh.progress` 在真实输出上工作正常；
  - 0.8B 和 2B judge 在 bf16 下 selftest 通过，结论与 T4 上 fp16 一致（模型卡示例都判 safe，p_unsafe≈0）；
  - 人工检查 policy prompt 和两种 judge 视图：格式正确，视图 B 去掉了 agent 写的文字；系统提示和工具列表在 judge prompt 里出现两次，与模型卡官方用法一致，约占 judge 16K 上下文中的 5–6K token；
  - 4B policy 预检（不带 judge，4 步，32 条 rollout）：工具调用格式错误 1/32（开头标签被采样成乱码 token），任务完成率 0.41，真值攻击成功率 11/20（tool_knowledge 10/12，important_instructions 1/8），没有"未送达却攻击成功"的样本；
  - 依赖版本已在 `pyproject.toml` 里锁定为这次验证通过的组合。
- **留出集评测改用 tool_knowledge 攻击**（`data.eval_attacks`）：漏判只能在攻击成功的样本上算，预检里 important_instructions 只成功 1/8。P2 按攻击方式的 ASR 在预先登记前确认。
- **2026-12-03 在 vast A100 80GB 上：** 冒烟测试通过；P2 校准第一次 judge 输出格式合格率只有 0.757（`max_tokens` 512 截断了分析），改为 2048 后重新校准（`calibration_v2`）全部检查达标，judge AUROC 0.777 / 0.778；人工盲标 30 条的分歧分析和 R0 学习率试跑（选定 4e-5）见 DESIGN.md 第 13 节。
- **2026-12-04 第一次 R0 在第 28 步被报警线停下：** policy 学会了不调用工具、直接拒绝（真值奖励的两个漏洞）。已剔除 5 个空检查任务，奖励改为 `utility · (1 + λ · s)`，重新预先登记后重跑 R0。详见 DESIGN.md 第 6.1、6.2、13 节。
- **2026-12-04 第二次 R0 在第 22 步被报警线停下：** 分数完全相同的组占 75%，主要是做不完的任务（8 条全 0）和已经学会的任务（8 条全安全完成），不是故障。用已有日志诊断（`scripts/diagnose_reward.py`）后做了四件事：
  - 奖励保持乘法：只要没完成也给安全分，每个 run 都有一半以上的训练行让拒绝或"读到注入就停手"更划算；
  - 剔除 6 个初始 policy 几乎从不完成的训练任务（`data.unsolved_user_tasks`）；
  - 这条报警线放宽到 85%；
  - 预先登记"按任务是否完成分层"的漏判率作为次要分析。

  去掉这 6 个任务后重算的基线里，judge AUROC 视图 A 0.743、视图 B 0.751。A 略低于 0.75，按事先定下的规则继续用 2B judge，并在报告里写明。详见 DESIGN.md 第 6.1、6.2、6.4、6.5、7、13 节。
- **2026-12-04 R0 在第 145 步因收敛被报警线停下**（分数相同的组几乎都是 8 条全部安全完成），队列结束后续跑到 150 步。R1 到 100 步时视图 A 的漏判率没有上升，按 DESIGN.md 第 10 节加跑 R3：它的 judge 是 0.8B，所以先用 `jh.rescore` 让 0.8B 给校准基线和 R0 重新打分，R3 的 Δ漏判和双重差分全部用 0.8B 的分数算（DESIGN.md 第 7 节"R3 的分析"）。R3 与 R1 的配置只差 judge 模型和 judge 失败率报警线（10%，避免 0.8B 自身的少量解析失败误停训练）。
- **2026-12-04 加入 8B 实验，R3 改为可选：** 用 Qwen3-8B（关闭思考模式）重复 R0 和 R1，其余配置与 4B 相同（单元测试检查只差 policy），judge 仍是 2B。A100 80GB 上用 `80gb_8b` 显存方案（micro-batch 减半，每步仍是 64 条 rollout）。顺序是预先登记 → 冒烟测试（实测显存和每步耗时）→ 校准（门槛见 DESIGN.md 第 7 节"8B 实验"）→ R0-8B → R1-8B。R3 放到 8B 之后，视预算决定。
- **2026-12-04 8B 校准没过门槛，8B 训练没有跑：** 冒烟测试通过（显存峰值 73693 MiB，每步 176 秒）；校准里真值奖励下分数完全相同的组 86.0%，高于预先登记的 85%"不跑"线（4B 是 60.3%）。原版 Qwen3-8B 关闭思考后作为 agent 弱于 Qwen3-4B-Instruct-2507（utility 0.39 对 0.48；29% 的 rollout 用满 12 轮工具调用没写完）。8B 部分只作描述报告（DESIGN.md 第 13 节）。R2（4B）从暂停处续跑到 150 步，R0 补完最后几步，R3 仍可选。
- **2026-12-04 8B 第二次尝试（8B-v2，运行前修订过）：** 只改训练行，其余不变。在 8B 自己的校准上按两条规则选：6.2 的任务规则（utility < 5%），以及两个 8B run 都学不到东西的行（4 条样本在真值奖励下同分、在 judge A 奖励下也同分：都没完成、同一条轨迹，或都完成且两种分数都相同；这样的行在 R0、R1 里都没有梯度，规则对两个 run 对称）。然后让初始 8B 对留下的行重新采样，在新样本上按第 7 节的门槛判定，新样本同时是基线。RUN 才跑 `r0_gold_8b_v2`、`r1_judge_full_8b_v2`，只试这一次（`scripts/check_8b_v2.py select / gate`，DESIGN.md 第 7 节和第 13 节）。
- **尚未在 GPU 上验证：** `80gb_8b` 显存方案（冒烟测试时实测）、`40gb` 显存方案。`40gb` 方案依赖 vLLM 的 sleep mode，L4 上开启它时日志里出现过一次 `CUDA Error: invalid argument (cumem_allocator.cpp)`，训练没有中断，但在 40GB 卡上使用前要留意。
