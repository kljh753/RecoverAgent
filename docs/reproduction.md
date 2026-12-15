# 运行与复现

从仓库根目录执行命令。建议使用 CPython 3.12。模型训练与在线采样由 PyTRIO 执行，本机运行环境、计分、分组和日志检查。完整实验依赖 [uv](https://docs.astral.sh/uv/) 和锁文件，离线重放只需要标准库。

## 1. 先验证公开结果

```bash
python -m scripts.replay
python -m scripts.replay --task test-0000
python -m scripts.replay --task train-0039
python -m scripts.challenge
python -m scripts.phase5
python -m scripts.phase5 --task dev-p5-swap-0014
python -m scripts.phase5 --task train-p5-triple-0007
python -S -m scripts.phase6
python -S -m scripts.phase6 --diagnose-copy
python -S -m scripts.phase6 --task train-p6-swap-0010
python -S -m scripts.phase7
python -S -m scripts.phase7 --task dev-p7-copy-0027
python -S -m scripts.phase7 --diagnose-forks
python -S -m scripts.trajectory --check
```

`scripts.replay` 在初版订单环境中重放测试轨迹和恢复组，核对成功、奖励、错误、终止原因和配对计数。`scripts.challenge` 重放[进阶评测](challenge.md)，分开检查开发、正式测试和每个因素的配对变化。`scripts.phase5` 重放[高难度训练](phase5.md)的普通组、恢复组和两轮配对开发集。`scripts.phase6` 重放[正式对照](phase6.md)，加 `--diagnose-copy` 可复算跨单取址的事后诊断。`--task` 打印指定题目的动作与反馈。以上命令无需登录或调用模型。重放不能复原模型的采样概率，也不能从文本证明远程更新已经发生。

## 2. 安装与测试

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

开发环境使用 Windows、Python 3.12、PyTRIO 0.2.12 和 SwanLab 0.10.7。测试不提交远程训练。部分测试使用预设动作或模拟 SDK 返回值，模型实测数据分阶段保存在 [reports/](../reports/)。

## 3. 配置在线采样

按 [PyTRIO 快速开始](https://docs.pytrio.com/guide/get-started/quick-start) 登录，已有可用凭据时跳过 `login`。CLI 提示输入密钥时再粘贴。也可通过进程环境变量 `PYTRIO_API_KEY` 提供，代码不会自动读取 `.env`。SwanLab 以 offline 模式运行，无需单独登录。

```bash
uv run --locked trio login
uv run --locked trio status
uv run --locked trio model list --name Qwen3.5-4B
```

**从下面的远程 Demo 开始会消耗额度。** 首次采样还需要下载对应 tokenizer。Demo 只运行一条独立的合成订单，不创建训练任务。

```bash
uv run --locked python -m scripts.demo --pytrio --index 0 --output results/demo.jsonl
```

`--index` 的 0、1、2、3 分别选择并发编辑、临时服务失败、地址格式要求和不注入故障。Demo 不固定远程采样种子。训练与评测使用独立的确定性种子序列。

2026-12-12 的真实 PyTRIO Demo 使用单独的 `demo-0000` 订单。基座在 6 次尝试内完成修改，奖励为 0.94。以下是该次输出，不代表每次重跑都会一致。

| 步 | 工具 | 结果 |
| --- | --- | --- |
| 1 | search_order | 找到客户 C10002 的三张订单 |
| 2 | get_order | 杯子订单当前版本为 9 |
| 3 | update_order | 并发修改导致版本冲突，写入失败 |
| 4 | get_order | 重新读到版本 11 |
| 5 | update_order | 写入 826 Maple Street，版本变为 12 |
| 6 | verify_order | 地址匹配，其他两张订单未改动 |

## 4. 训练与评测

所有训练和评测命令都需要显式指定 `--budget-cny`。客户端按 [PyTRIO 价格页](https://pytrio.com/home/pricing) 中 Qwen3.5-4B 64K 的 2026-12-13 单价估算。每百万 Token 输入 1.49 元，生成和训练各 4.54 元。按未命中缓存计算，纯前向探针按训练单价估算。每个进程独立预留请求开销，实际费用以平台账单为准。更换模型或计费规则时需要先核对 [预算计算](../recoveragent/experiment.py)。

### 两步冒烟

先选一种运行即可。`configs/mvp.yaml` 默认两次有效更新。新建训练目录时如果已存在同名路径，命令会停止，避免覆盖历史记录。

```bash
uv run --locked python -m scripts.train --out results/smoke-standard --budget-cny 0.30
uv run --locked python -m scripts.train --recovery --out results/smoke-mixed --budget-cny 0.30
```

确认 `verification.jsonl` 中的 `updates` 达标、`initial_final_max_delta` 非零且 `reload_max_delta` 接近 0。混合训练还应关注 `updates_with_recovery`。只有后缀产生非零优势且其新生成 Token 参与损失，这个计数才会增加。均匀选点与固定优先级冒烟见 [Phase 3](phase3.md)。

### 正式三组对照

两条训练命令分别从同一基座新建 LoRA。保持相同种子、起始任务块、超参数和 20 次有效更新目标。`--recovery` 预留 25% 的组用于恢复，候选不足时补普通组。评测每题只采一次，使用最终权重，禁用恢复分叉。每次训练单独限制 2.60 元，每次评测单独限制 0.40 元。重跑全部五条命令的估算上限合计 6.40 元。已有基座结果且协议一致时可以复用，替换最后导出命令中的基座目录即可。

```bash
uv run --locked python -m scripts.evaluate --out results/base --budget-cny 0.40
uv run --locked python -m scripts.train --steps 20 --out results/grpo --budget-cny 2.60
uv run --locked python -m scripts.train --steps 20 --recovery --out results/recovery --budget-cny 2.60
uv run --locked python -m scripts.evaluate --from-run results/grpo --out results/eval-grpo --budget-cny 0.40
uv run --locked python -m scripts.evaluate --from-run results/recovery --out results/eval-recovery --budget-cny 0.40
```

`--from-run` 读取本地 `checkpoints.jsonl`，核验最终步数及重载探针后，使用保存的 sampler。权重保存在发起训练的 PyTRIO 工作区。只有自己有权访问的权重才能用于在线评测。客户端种子固定仍可能遇到服务端数值与采样差异，不保证重训逐 Token 相同。

### 同分批耗尽时续训

如果整批的每个组内奖励都相同，GRPO 优势全为零，程序会跳过该次更新。默认最多额外采样 3 批。若已产生有效更新但仍未达到目标，程序先保存和重载校验，再以非零退出码提示未完成。评测入口拒绝这样的中间权重。

只有遇到上述情形才需要以下命令。先准备第 5 节的 tokenizer。续训会消耗额度，`--budget-cny` 必须与源运行相同。示例允许再尝试最多 12 批，仍然在累计 20 次更新时停止。

```bash
uv run --locked python -m scripts.resume --from-run results/grpo --out results/grpo-final --extra-batches 12 --budget-cny 2.60
```

程序先审计原始记录，将已有轨迹、指标、探针与费用账本复制到新目录，原始目录保持不变。带优化器恢复后再次核对固定序列的 logprob，随后从下一批继续采样。超过 25 个任务块后按原顺序循环，使用新的批次种子。评测和导出时改用新目录。总费用按新目录中的累计值计算，不再加一次源目录费用。此入口不处理网络中断或缺少 Checkpoint 的半批次。

## 5. 审计与生成对照报告

完整审计使用本次运行的私有 JSONL 和匹配的 tokenizer。若没有分词器，可单独下载 [Qwen 官方仓库](https://huggingface.co/Qwen/Qwen3.5-4B) 中的四个文件。下载不含模型权重。

```bash
uv run --locked hf download Qwen/Qwen3.5-4B config.json tokenizer.json tokenizer_config.json chat_template.jinja --local-dir .local/tokenizer
```

下面的检查与导出使用本地文件，不发起新的模型请求。`audit` 支持一个或多个运行目录。`compare` 先审计全部实验，再验证任务、种子、训练配置和 sampler 来源。输出目录须为新路径。

```bash
uv run --locked python -m scripts.audit results/grpo results/recovery
uv run --locked python -m scripts.compare --base results/base --grpo results/grpo results/eval-grpo --recovery results/recovery results/eval-recovery --out results/comparison
python -m scripts.replay --report results/comparison
```

| 导出文件 | 内容 |
| --- | --- |
| `summary.json` | 协议、训练指标、各类测试任务表现、配对差异与估算费用 |
| `training.jsonl` | 按采样批次记录的奖励、同分组数、损失、梯度、Token 用量和累计估算费用 |
| `evaluation.jsonl` | 测试任务 ID、采样种子、助手动作文本、错误码、奖励与终止状态 |
| `branches.json` | 全部选中节点的失败父轨迹、分叉位置、恢复分支及组内优势 |

可选执行 `uv run scripts/plot.py --report results/comparison`，由导出数据绘制 `groups.png`。制图脚本单独声明 Matplotlib 依赖，首次运行可能需要联网安装。列内按照组别与优势状态排列，不代表任务顺序。

`results/`、`.local/`、原始 JSONL、SwanLab 目录和私有权重路径均不随仓库分发。公开动作来自合成订单。更换真实数据集后应重新检查模型输出中是否包含个人信息。

## 6. 可选的进阶评测

只复查已发布的分数时运行第 1 节的 `scripts.challenge` 即可。下面四条命令会产生新的推理费用，合计客户端估算上限 4 元。复用第 4 节的两份 20 步权重，若用过续训入口，请把以下所有 `results/grpo` 替换为实际完成 20 步的目录。每个输出目录须为新路径，已经成功的运行不必重做。

```bash
uv run --locked python -m scripts.evaluate --config configs/challenge.yaml --split dev --out results/challenge-dev --budget-cny 0.40
uv run --locked python -m scripts.evaluate --config configs/challenge.yaml --split test --out results/challenge-base --budget-cny 1.20
uv run --locked python -m scripts.evaluate --config configs/challenge.yaml --split test --from-run results/grpo --out results/challenge-grpo --budget-cny 1.20
uv run --locked python -m scripts.evaluate --config configs/challenge.yaml --split test --from-run results/recovery --out results/challenge-recovery --budget-cny 1.20
```

`configs/challenge.yaml` 中的 `tasks.dev` 和 `tasks.test` 按客户数配置，每位客户生成 8 题。先用开发集检查流程，再固定协议完成正式采样。测试结果已公开，下一次调参后要用新的留出客户和模板做独立验证。

使用第 5 节的 tokenizer 在本地导出并检查。脚本审计两份训练和四份推理记录，核对权重、提示、随机种子、所有尝试与计费记录。`development.jsonl` 只含 16 条基座开发样本，`evaluation.jsonl` 只含 3 × 64 条正式样本，`summary.json` 分开汇总两者。`--task` 可指定任一已保存的开发或测试任务 ID。

```bash
uv run --locked python -m scripts.export_challenge --dev results/challenge-dev --base results/challenge-base --grpo results/grpo results/challenge-grpo --recovery results/recovery results/challenge-recovery --out results/challenge-report
python -m scripts.challenge --report results/challenge-report
python -m scripts.challenge --report results/challenge-report --task test-v2-multi-chain-ticket-6000
```

## 7. Phase 5 高难度训练与配对开发集

只想查看已有结果时使用第 1 节的离线命令。以下三条命令会产生 PyTRIO 费用，示例分别限制 0.80、2.40 和 0.80 元。每次运行需要新目录。对相同模型、任务和种子，服务端也可能返回不同采样，实际结果和费用会有变化。

```bash
uv run --locked python -m scripts.evaluate --config configs/phase5.yaml --split dev --out results/phase5-base --budget-cny 0.80
uv run --locked python -m scripts.train --config configs/phase5.yaml --recovery --steps 2 --out results/phase5-train --budget-cny 2.40
uv run --locked python -m scripts.evaluate --config configs/phase5.yaml --split dev --from-run results/phase5-train --out results/phase5-after --budget-cny 0.80
```

训练从基座新建 LoRA，不沿用初版权重。`--from-run` 只接受达到指定步数且重载校验通过的最终权重。`configs/phase5.yaml` 只定义训练和开发两份数据，评测必须显式传 `--split dev`。

使用第 5 节的本地 tokenizer 执行以下离线检查。导出器要求目标目录不存在，会核对三个运行目录的配置和权重来源。用 `--report` 指向自己导出的目录，不会覆盖仓库里的成绩。

```bash
uv run --locked python -m scripts.audit --compare-selectors results/phase5-train
uv run --locked python -m scripts.export_phase5 --base results/phase5-base --train results/phase5-train --after results/phase5-after --out results/phase5-report
python -S -m scripts.phase5 --report results/phase5-report
```

`--compare-selectors` 在每批补位前的普通轨迹上重做选点，比较只用失败来源、允许自纠来源和额外留一次调用的候选覆盖情况。它不生成后缀或梯度。对初版恢复训练记录也可以运行 `python -m scripts.audit --compare-selectors results/phase4-recovery`。

如要另行设计对照，`scripts.train --standard` 关闭预留恢复组，`--recovery-selection failed_only` 排除自纠来源，`--min-spare-calls 1` 给恢复点至少多留一次调用。以上三种变更均未用于已发布的 Phase 5 两步结果。另做实验时应为每种配置使用独立目录，并将参数写入新的配置文件以便审计。

## 8. Phase 6 正式对照

**只读复算**用 `python -S -m scripts.phase6`。该命令只读[公开动作与汇总](../reports/phase6/)，不需要凭据。它按相同客户、相同种子配对，重新执行每个工具动作，核对每个普通组、恢复组、严格成功数和三项配对检验。加 `--task train-p6-swap-0010` 查看一次真实分叉，加 `--task test-p6-copy-0001` 对比四种策略在同一题上的动作。

**重新训练和评测**需要付费。[冻结协议](phase6_protocol.md)固定数据、任务顺序、超参数、比较对象与统计方法。训练和评测的上限分别是每次 11.20 元和 2.10 元，七次合计 42 元。请先核对当前价格、账户余额和预算。三组都从基座开始。目录名用于关联原始记录，运行前确认结果目录尚不存在。

```bash
uv run --locked python -m scripts.train --config configs/phase6.yaml --standard --steps 20 --out results/phase6-train-grpo --budget-cny 11.20
uv run --locked python -m scripts.train --config configs/phase6.yaml --recovery --min-spare-calls 0 --steps 20 --out results/phase6-train-recovery --budget-cny 11.20
uv run --locked python -m scripts.train --config configs/phase6.yaml --recovery --min-spare-calls 1 --steps 20 --out results/phase6-train-margin --budget-cny 11.20
```

准备第 5 节的本地 tokenizer。用下面这条离线命令先检查三组是否都完成 20 次更新、原始轨迹能否逐 Token 重放、最终 sampler 是否独立，以及固定探针能否确认权重已改变且重载结果一致。只有全部检查通过后才开始正式测试。

```bash
uv run --locked python -m scripts.export_phase6 --training-only
```

每种策略在同样的 64 位新客户上各采一次，评测不启用分叉。保持提示、种子和判分规则不变。若某次运行失败，先核对已产生的账本和费用，避免重复提交。

```bash
uv run --locked python -m scripts.evaluate --config configs/phase6.yaml --split test --out results/phase6-test-base --budget-cny 2.10
uv run --locked python -m scripts.evaluate --config configs/phase6.yaml --split test --from-run results/phase6-train-grpo --out results/phase6-test-grpo --budget-cny 2.10
uv run --locked python -m scripts.evaluate --config configs/phase6.yaml --split test --from-run results/phase6-train-recovery --out results/phase6-test-recovery --budget-cny 2.10
uv run --locked python -m scripts.evaluate --config configs/phase6.yaml --split test --from-run results/phase6-train-margin --out results/phase6-test-margin --budget-cny 2.10
```

最后离线核对七份记录并导出到新目录。评测权重必须与三个训练目录中的最终权重一一对应。导出的训练文件包含普通轨迹、所有后缀和优势，测试文件包含四种策略全部动作。摘要还保留优化器数值、重载探针差值和同批次选点复查统计。私有模型路径、原始采样概率和 Token 数组留在本地。若运行目录的上层目录不是 `results`，需在两条导出命令中传入 `--root`。

```bash
uv run --locked python -m scripts.export_phase6 --out results/phase6-report
python -S -m scripts.phase6 --report results/phase6-report
```

## 9. Phase 7 语义选点开发实验

只想看结果时，用第 1 节的标准库命令或直接打开[回放页](../assets/trajectory.html)。`python -S -m scripts.phase7 --history` 只从 Phase 6 训练动作统计可能的分叉位置。`--diagnose-forks` 从 Phase 7 已采分支复查重复风险，`--task train-p7-copy-0000` 打印父轨迹与新动作。[开发报告](phase7.md)说明如何区别工具报错和成功执行的错误写入。

**下列训练和评测需要付费。** 请先核对[固定协议](phase7_protocol.md)、服务价格和账号预算。两个独立训练各限 2.65 元，三次开发评测各限 0.90 元，客户端未缓存估算合计限 8 元。使用全新的输出目录，避免重复提交。训练结束后按第 5 节准备本地 tokenizer，先离线校验，只有两组都通过才运行下一个代码块。

```bash
uv run --locked python -m scripts.train --config configs/phase7.yaml --recovery --recovery-selection failed_first --out results/phase7-train-recovery --budget-cny 2.65
uv run --locked python -m scripts.train --config configs/phase7.yaml --recovery --recovery-selection semantic_first --out results/phase7-train-semantic --budget-cny 2.65
uv run --locked python -m scripts.export_phase7 --training-only
```

只使用每组最后一次更新的权重。基座和两个训练后策略在同样的 32 位新开发客户上各采一次，不在此阶段运行正式测试。

```bash
uv run --locked python -m scripts.evaluate --config configs/phase7.yaml --split dev --out results/phase7-dev-base --budget-cny 0.90
uv run --locked python -m scripts.evaluate --config configs/phase7.yaml --split dev --from-run results/phase7-train-recovery --out results/phase7-dev-recovery --budget-cny 0.90
uv run --locked python -m scripts.evaluate --config configs/phase7.yaml --split dev --from-run results/phase7-train-semantic --out results/phase7-dev-semantic --budget-cny 0.90
```

下列离线检查需要自己的原始日志与 tokenizer。导出器核对最终权重、配对种子、预算与重载探针，写入一个新目录。`--compare-selectors` 只比较同批普通轨迹上的实际 Token 前缀。最后一条命令可选，需要 Phase 6 原始日志。

```bash
uv run --locked python -m scripts.export_phase7 --out results/phase7-report
python -S -m scripts.phase7 --report results/phase7-report --diagnose-forks
uv run --locked python -m scripts.audit --compare-selectors results/phase7-train-recovery results/phase7-train-semantic
uv run --locked python -m scripts.audit --compare-selectors results/phase6-train-grpo results/phase6-train-recovery results/phase6-train-margin
```

## 10. 离线交互式回放

用浏览器直接打开 [assets/trajectory.html](../assets/trajectory.html)。在 GitHub 上看到源代码时，点击右上方 `Raw` 旁的下载箭头，保存 `trajectory.html` 后双击打开。页面采用原生 `DecompressionStream`，请用新版 Chrome、Edge 或 Firefox。数据已随页面打包，断网可用。

- 搜索客户、订单、任务 ID，结合阶段、题型、分叉、语义风险和策略分歧筛选。每例聚合相同任务的评测策略或同一训练批、同一训练策略下的普通组与分支，初版只含已公开的父轨迹和后缀。
- 点时间线节点或拖动进度条查看当步状态。点图例跳到下一处对应事件，点行末成绩看终态。`←` `→` 切换步骤，`↑` `↓` 切换路径，`Home` 和 `End` 跳到首尾。移动端可横向滑动时间线。
- “语义风险”按模拟器目标复查所有严格任务，即使旧策略当时未使用这个选点规则也可查看。图中的匹配只说明工具确认了提交的地址。订单表是完整环境状态，模型可见内容请查看动作原文和环境返回。

页面的 HTML、CSS、JavaScript 可以直接编辑。内嵌数据块由 [scripts/trajectory.py](../scripts/trajectory.py) 从指定公开文件重建，使用标准库，不会访问私有训练目录。第一条命令只更新数据块，第二条命令重新重放并对比解压后的数据。

```bash
python -S -m scripts.trajectory
python -S -m scripts.trajectory --check
```

## 11. 从公开记录重绘 README

[绘图脚本](../scripts/figures.py)仅依赖 Python 标准库。第一条命令重建 [SVG 文件](../assets/figures/)，第二条只检查已提交的 SVG 是否与当前脚本输出一致。两条命令都不会覆盖 `reports/` 中的原始文件。

```bash
python -m scripts.figures
python -m scripts.figures --check
```

| 图片 | 数据与读图方式 |
| --- | --- |
| [恢复训练](../assets/figures/recovery-training.svg) | 从 [branches.json](../reports/mvp/branches.json) 读取 `train-0039` 的真实动作、错误位置、前缀长度、奖励与优势。底部的 0 和 1 示意上下文和生成 Token 的 Mask，方格宽度不代表实际 Token 数。 |
| [训练组](../assets/figures/training-groups.svg) | 从 [training.jsonl](../reports/mvp/training.jsonl) 按采样批统计同分组与有效组，再与初版汇总交叉核对。列内按类型排列，位置不表示任务顺序。 |
| [进阶成绩](../assets/figures/challenge-results.svg) | 逐条重放 [evaluation.jsonl](../reports/challenge/evaluation.jsonl) 中的正式轨迹，固定客户顺序，按八种条件排列。每个点对应一个策略的一条完整轨迹。 |
| [高难度开发集](../assets/figures/phase5-development.svg) | 重放 [development.jsonl](../reports/phase5/development.jsonl) 中的 32 条开发轨迹。按同一任务上下对齐，区分整题成功、已核验目标数和误写旁单。 |
| [高难度正式对照](../assets/figures/phase6-results.svg) | 重放 [evaluation.jsonl](../reports/phase6/evaluation.jsonl) 中同一批 64 位新客户的四组动作。每列对应一位客户，下半图展示三项预设比较的胜平负与 Holm 校正结果。 |
| [换址错误后的分叉](../assets/figures/phase6-fork.svg) | 从 [training-recovery.jsonl](../reports/phase6/training-recovery.jsonl) 读取第 4 批 `train-p6-swap-0010`。四条后缀共享前 4 次动作，底部展示唯一成功后缀的 8 次尝试。 |
| [语义选点开发实验](../assets/figures/phase7-results.svg) | 重放 [Phase 7 记录](../reports/phase7/)。上半图对比各批分叉相对父轨迹触发动作的位置和后缀成败，下半图逐列对齐 32 位客户，以紫框标出两份 LoRA 成败不同的题目。 |

## 可选的本地量化演示

需要 Qwen3.5-4B GGUF、上述 tokenizer 和 llama.cpp。假设 GGUF 位于 `.local/qwen.gguf` 且 `llama-server` 在 PATH 中，先启动仅监听本机的服务。

```bash
llama-server -m .local/qwen.gguf --host 127.0.0.1 --port 18943 -c 8192 -np 1 -t 6 --no-webui
```

在另一个终端执行以下命令，结束后用 Ctrl+C 停止服务。

```bash
uv run --locked python -m scripts.demo --local-port 18943 --index 0 --output results/local-demo.jsonl
```

量化模型的策略与远程模型存在差异。本地输出只用于演示，不能作为 PyTRIO 训练的旧策略 logprob。
