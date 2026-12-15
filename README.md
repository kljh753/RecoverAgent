# RecoverAgent

**工具调用出错后，模型能否根据反馈修正下一步？** RecoverAgent 用可重放的订单环境，比较 Qwen3.5-4B 基座、标准 GRPO 和加入失败轨迹重采样的 GRPO。模型自己决定如何查询、修改和核验订单。环境记录每一步的动作与结果。

[交互式回放](assets/trajectory.html) · [语义选点](docs/phase7.md) · [正式对照](docs/phase6.md) · [高难度开发集](docs/phase5.md) · [进阶评测](docs/challenge.md) · [初版对照](docs/phase4.md) · [运行与复现](docs/reproduction.md) · [架构与算法](docs/design.md) · [公开数据](reports/) · [参考与许可](THIRD_PARTY.md)

## 交互式轨迹回放

**[回放页](assets/trajectory.html)收录了 478 个案例、1,892 条公开轨迹和 56 个分叉点。** 在 GitHub 上打开文件页，点 **Download raw file**，双击下载的 HTML 即可离线使用。数据已嵌入页面，无需 Python、API Key 或服务器。

点击节点查看当步工具参数、原始 JSON、订单版本及核验状态。用 `←` `→` 逐步回放，`↑` `↓` 切换路径。点击图例跳到下一次报错、语义风险或地址匹配。订单表展示模拟器状态，模型实际看到的返回值以 JSON 为准。

| 搜索任务 ID | 可以观察什么 |
| --- | --- |
| `train-p6-swap-0010` | 默认案例。第 4 步报错后，只有分支 3 换对并核验了两张订单。 |
| `train-p7-copy-0000` | 第 8 步误写旁单。点「动作前分叉」回到第 7 步，对照四条新路径。 |
| `dev-p7-copy-0027` | 两份 LoRA 都读到了来源地址，原恢复组却连续五次用错版本。 |

## Phase 7 · 在风险动作前重新采样

**工具返回成功，也可能改错订单。** 新规则在最终失败的普通轨迹中寻找误写旁单、写错目标地址或核验匹配了错误地址的步骤，回到动作前重新采样。没有合格节点时沿用报错后分叉。风险标签只用于训练选点和离线分析。

![Phase 7 训练与开发集结果。原恢复组的 16 条后缀通过 3 条，语义组通过 0 条。32 位开发客户中，基座、原恢复组、语义组分别通过 4、6、7 题。两份 LoRA 仅一题成败不同。](assets/figures/phase7-results.svg)

两组各训练 4 步。语义组有 3 批从动作前分叉，**这 12 条后缀都未完成整题**，部分进度和成本差异仍使 3,264 个新生成 Token 参与损失。第 4 批按工具错误分叉，4 条也都失败。

在相同的 32 位新开发客户上，基座通过 **4/32**，原恢复组 **6/32**，语义组 **7/32**。语义组相对原恢复组 1 胜、31 平、0 负，双侧精确 McNemar `p = 1`。只有一个训练种子，未做正式测试，无法确认性能提升。详见[选点和失败分析](docs/phase7.md)、[实验协议](docs/phase7_protocol.md)与[本轮 224 条轨迹](reports/phase7/)。

## Phase 6 · 高难度正式对照

**64 位新客户中，基座完成 19 题，标准 GRPO 完成 41 题，两种恢复策略各完成 42 题。** 三份 LoRA 从同一基座独立训练，各更新 20 步。每题有 6 张订单，模型需在 16 次调用内处理连续故障，改对并核验 2–3 张目标订单，且不能误写其他订单。四种策略各答一次，测试时不分叉。

![四种策略在相同的 64 位客户上逐题对齐。标准 GRPO 通过 41 题，恢复组和多留一次调用组各通过 42 题。恢复组相对标准组 6 胜、53 平、5 负。](assets/figures/phase6-results.svg)

- **恢复训练的额外收益尚不确定。** 恢复组相对标准组多通过 1 题，逐题比较为 6 胜、53 平、5 负。三项预设配对比较经 Holm 校正后均为 `p = 1`。本轮仅有一个训练种子。
- **多留一次调用没有改变选点。** 图中 Recovery + 1 要求分叉时比乐观下界多剩一次调用。对两组共 40 批普通轨迹分别套用两种规则，选点均相同。两份权重最终同分，但有 10 题结果不同。
- **跨单取址最难。** 标准组完成 4/16，两个恢复组各完成 6/16。模型有时读到了正确的来源地址，仍把另一张订单的地址写入目标。详见[失败分析与真实分支图](docs/phase6.md)、[固定协议](docs/phase6_protocol.md)和[全部 1,216 条动作记录](reports/phase6/)。

## 恢复训练如何工作

![一次真实的失败轨迹重采样。Qwen3.5-4B 在第 3 步提交了错误版本，四条后缀从相同快照出发，两个成功，两个失败。只有新生成的助手 Token 参与后缀损失。](assets/figures/recovery-training.svg)

图中展示初版第 3 个采样批次的 [`train-0039`](reports/mvp/branches.json)。模型读到版本 3，却提交了版本 4。原轨迹最终失败。从第 3 步的错误反馈出发，四条新轨迹中有两条再次提交 4，另两条改用 3 并完成核验。

1. **选取错误节点。** 每批 4 组，每组 4 条。恢复训练预留 1 组，优先从本批最终失败的普通轨迹中选取合格节点。自 Phase 5 起，名额不足时还可以从曾出错、最终自行纠正的轨迹取点。没有候选时补普通组。
2. **独立恢复。** 每条分支复制分叉点的订单、剩余故障和环境随机数状态，使用同一策略和不同采样种子。图中从工具报错后继续，四个分支共享 436 个前缀 Token，各剩 3 次调用机会。Phase 7 的语义分叉则重新生成触发风险的那一步。
3. **分别计算优势。** 普通轨迹按任务分组，恢复后缀按错误前缀分组。各组奖励减去本组均值。图中后缀的优势为 `[-0.5, -0.5, +0.5, +0.5]`。
4. **更新 LoRA。** 历史前缀与工具反馈的 Mask 为 0。图中 Token 方格示意各段是否计入损失，长度未按比例绘制。有非零优势的普通轨迹和后缀一起做 PPO-Clip 更新。

初版奖励为 `success - 0.05 × repeated_errors - 0.01 × tool_calls`，后缀只计算新步骤的惩罚。Phase 5 进一步区分已核验的部分进度、误写旁单和必须重试的连续故障。机制参考 [Fission-GRPO](https://arxiv.org/abs/2601.15625)，这里采用固定组比例和原生环境错误反馈，未实现论文的完整训练流程。

## Phase 5 · 高难度开发集

每位客户有 6 张订单。模型要在 16 次调用内改对并核验 2–3 张，处理连续故障，部分任务还要从另一张订单读取原地址。任何一次成功写入未指定订单都会导致整题失败。训练池有 128 题，本次从基座新建 LoRA，只完成两步更新，实际抽到 6 道不同训练题。

![16 道高难度开发题的配对结果。基座成功 5 题，两步后成功 6 题。只有第 14 号互换地址任务从失败变为成功，两种策略均未通过跨单取址和三单改址。](assets/figures/phase5-development.svg)

**开发集上，基座完成 5/16，两步后完成 6/16。** 新通过的是 `dev-p5-swap-0014`。跨单取址和三单改址均为 0/4。两个恢复组共 8 条后缀都未完整成功，其中一组因部分进度和调用成本不同产生了非零优势。单个种子、两步训练且没有同配置标准组，无法把多通过的 1 题归因于恢复训练。详见[逐题结果与失败分析](docs/phase5.md)和[全部 64 条训练、开发轨迹](reports/phase5/)。

## 初版与进阶评测

### 进阶评测 · 连续故障、双订单与新指令模板

冻结基座和初版两份 20 步 LoRA，在相同的 64 道新任务上各采一条轨迹。每题最多调用 12 次，所有目标地址都要写对并逐单核验，不能误写其他订单。**标准 GRPO 完成 62/64，恢复组 56/64，基座 50/64。** 恢复组比标准组少完成的 6 题中，有 3 题来自同一个客户的不同变体。

![八位客户在八种配对条件下的逐题结果。双订单、连续两次故障且使用新模板时，基座、标准组和恢复组分别成功 2、7、4 题，分母均为 8。](assets/figures/challenge-results.svg)

每行对应一种条件，同一位置始终是同一位客户。橙色叉号标记失败。切换到未见过的工单或来信模板后，基座从 30/32 降到 20/32，恢复组从 30/32 降到 26/32。标准组两次都是 31/32，但失败的题目换了一道。64 题来自 8 位合成客户，只有一个训练种子。详见[配对结果与失败分析](docs/challenge.md)和[全部进阶动作](reports/challenge/)。

### 初版 · 单订单、同模板

两组独立 LoRA 各完成 **20 次有效更新**。在相同的 50 道合成测试题上，两个训练后策略都比基座多完成 18 题。两组都达到满分，**没有观察到恢复重采样相对标准 GRPO 的额外成功率收益**。

| 策略 | 任务成功 | 出错后成功 | 重复无效调用 | 平均尝试 | 成功且核验 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 32/50 | 25/43 | 15/275 | 5.50 | 30/50 |
| GRPO | 50/50 | 38/38 | 0/255 | 5.10 | 49/50 |
| GRPO + 恢复重采样 | 50/50 | 38/38 | 0/256 | 5.12 | 50/50 |

每题每个策略只采一次，测试时没有分叉。出错后成功率以出现过错误的轨迹为分母。重复无效调用以全部尝试为分母。训练和测试订单互斥，但使用相同任务模板。本次只有一个训练种子，不能据此推断真实业务表现。

## 不用 API，直接重放

在仓库根目录用 Python 3.12 运行。以下命令只需要标准库，使用公开的模型动作重新执行环境，不下载权重。

```bash
git clone https://github.com/kljh753/RecoverAgent.git
cd RecoverAgent
python -m scripts.trajectory --check
python -m scripts.phase7
python -m scripts.phase7 --task train-p7-copy-0000
python -m scripts.phase7 --task dev-p7-copy-0027
python -m scripts.phase6
python -m scripts.phase6 --diagnose-copy
python -m scripts.phase6 --task test-p6-copy-0057
python -m scripts.phase6 --task train-p6-swap-0010
python -m scripts.replay
python -m scripts.replay --task test-0001
python -m scripts.replay --task train-0039
python -m scripts.challenge
python -m scripts.challenge --task test-v2-multi-one-ticket-6000
python -m scripts.phase5
python -m scripts.phase5 --task dev-p5-swap-0014
python -m scripts.phase5 --task train-p5-triple-0007
```

- `test-p6-copy-0057` 对比版本冲突和临时故障后的动作。`train-p6-swap-0010` 展示换址失败后，四条恢复后缀如何从同一个错误节点继续。
- `test-0001` 展示同一次临时写入失败后，三种策略如何行动。标准 GRPO 最后一步才写入，恢复组还完成了核验。
- `train-0039` 重放上方方法图的失败父轨迹与四条恢复后缀，逐条打印工具反馈与优势。
- `test-v2-multi-one-ticket-6000` 展示恢复组虽然核验了两张目标订单，却把键盘的地址也写进了相机订单，因此严格判定失败。
- `dev-p5-swap-0014` 对照互换地址时两种策略的版本处理。`train-p5-triple-0007` 展示剩余调用紧张时，四条恢复后缀为什么同分。

## 初版恢复分支实际贡献了多少训练信号？

![按采样批次标出有非零优势的普通组和恢复组。实际采到 6 个恢复组，只有第 2、3、4 批的恢复组贡献了梯度。](assets/figures/training-groups.svg)

每列是一批，方块代表普通组，菱形代表恢复组。实心表示组内有非零优势，空心表示同分。恢复训练预留了 21 个位置，其中 6 个采到合格前缀，15 个回退到普通任务。3 个恢复组产生了非零优势，合计 **992 个新生成 Token** 参与损失。三个节点都来自模型自己提交了错误版本号的任务。标准组和恢复组的更新次数相同，实际采样批数分别为 29 和 21，不能把费用差直接归因于算法。

## 开发与训练

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

训练使用 PyTRIO、LoRA rank 16、PPO clip 0.2、学习率 `1e-5`。[MVP 配置](configs/mvp.yaml)每条最多 6 次调用，[Phase 5 配置](configs/phase5.yaml)为 16 次，二者默认更新两步。[Phase 6 配置](configs/phase6.yaml)固定为 16 次调用、20 次更新。[Phase 7 配置](configs/phase7.yaml)保留 16 次调用，每组更新 4 步，只评开发集。在线训练和评测需要登录并指定人民币估算上限，详见[运行与复现](docs/reproduction.md)。

| 从哪里开始 | 对应内容 |
| --- | --- |
| [environment.py](recoveragent/environment.py) · [tasks.py](recoveragent/tasks.py) | 有状态订单、故障注入、快照与数据隔离 |
| [hard_tasks.py](recoveragent/hard_tasks.py) · [高难度重放](scripts/phase5.py) | 跨单依赖、独立故障队列、训练与开发轨迹核验 |
| [schedule.py](recoveragent/schedule.py) · [正式对照重放](scripts/phase6.py) | 三组训练任务对齐、四策略留出测试、配对检验与跨单失败分析 |
| [语义选点重放](scripts/phase7.py) · [回放页生成](scripts/trajectory.py) | 复查动作前快照、分支结果和配对开发题，离线重建交互页面 |
| [challenge.py](recoveragent/challenge.py) · [进阶重放](scripts/challenge.py) | 生成配对任务，逐题重算严格成功与各因素的影响 |
| [rollout.py](recoveragent/rollout.py) · [recovery.py](recoveragent/recovery.py) | 多轮工具调用、原始采样 ID、错误前缀选择与分叉 |
| [advantages.py](recoveragent/advantages.py) · [trainer.py](recoveragent/trainer.py) | 组内优势、右移 Mask、混合训练与权重校验 |
| [replay.py](scripts/replay.py) · [audit.py](scripts/audit.py) · [compare.py](scripts/compare.py) | 无凭据重放、原始轨迹审计与结果导出 |
| [开发日志](docs/development_log.md) · [早期试验](docs/phase3.md) | 技术取舍、零信号试验和已知限制 |
| [绘图源文件](scripts/figures.py) · [SVG](assets/figures/) | 用 `python -m scripts.figures` 从公开记录重新生成七张图 |

公开仓库包含合成任务的动作、分支、训练曲线和评测汇总。模型权重、私有 Checkpoint 地址、原始 Token 日志和本地凭据不随仓库分发。
