# RecoverAgent

RecoverAgent 是一个智能体强化学习（Agentic RL）项目，研究**模型如何在工具调用出错后自行纠正**。你可以在模拟订单系统中回放 Qwen3.5-4B 的每一步操作，观察它从同一次失败中尝试的不同解法，并比较标准 GRPO 和恢复训练在相同任务上的表现。

[交互式回放](assets/trajectory.html) · [算法设计](docs/design.md) · [实验报告](docs/phase6.md) · [公开数据](reports/) · [复现指南](docs/reproduction.md) · [参考与许可](THIRD_PARTY.md)

## 从一次版本冲突看恢复训练

一位客户要求修改手表订单的收货地址。模型查到订单版本是 `3`，写入时却提交了 `4`。工具拒绝了修改。模型重新读取订单后又提交了 `4`，最终耗尽了调用次数。

RecoverAgent 恢复第一次报错时的对话和订单状态，让同一模型从这里独立尝试四次。[训练记录](reports/mvp/branches.json)显示，两条分支重复了错误，另外两条改用版本 `3`，写入并核验成功。

![手表订单的四条恢复分支共享报错前缀。两条再次提交错误版本，两条完成核验。图中同时展示了组内优势、Token 掩码和 LoRA 更新。](assets/figures/recovery-training.svg)

**想看模型每一步做了什么？** 打开 [trajectory.html](assets/trajectory.html)，点击 GitHub 文件页 `Raw` 旁的下载箭头，双击下载的文件，搜索 `train-0039`。用 `←` `→` 逐步查看调用，用 `↑` `↓` 切换分支。点击「查看 JSON」可以区分模型实际收到的反馈与模拟器的完整状态。

回放页内嵌 **478 个案例、1,892 条轨迹和 56 个分叉点**，下载后可离线使用，无需安装 Python 或配置 API Key。

## 智能体如何与环境交互

模型每轮生成一个 JSON 工具调用。环境维护订单地址、版本和核验状态，还可以连续触发版本冲突和临时故障。模型根据用户指令和工具反馈决定下一步，无法提前得知故障安排。

| 工具 | 模型可以做什么 |
| --- | --- |
| `search_order` | 根据客户号查询商品和订单 ID |
| `get_order` | 读取指定订单的当前地址和版本号 |
| `update_order` | 带版本号写入新地址，获取写入结果或错误原因 |
| `verify_order` | 检查保存的地址是否与模型提交的地址一致 |

**工具执行成功，任务仍可能失败。** 例如，用户要求把椅子订单的原地址复制到杯子订单。模型若把这个地址写回椅子订单，即使地址没变，版本号也会增加。严格任务禁止修改未指定的订单，这次写入就会导致整题失败。

## 如何从失败轨迹中学习

标准 GRPO 从任务起点采样完整轨迹。RecoverAgent 在每批 4 个采样组中预留 1 组用于恢复训练，每组 4 条轨迹。没有合格分叉点时，预留位置用于普通采样。

1. **选择分叉点。** 优先从当前批次中最终失败的轨迹选点。工具报错时保留错误反馈，从下一步继续。语义选点策略还会识别误写旁单、写错目标地址等风险，回到动作前重新决策。
2. **恢复环境。** 每条分支分别恢复订单、剩余故障和随机数状态。各分支共享相同的历史上下文，看不到原轨迹的后续动作。
3. **计算组内优势。** 普通轨迹按任务分组，恢复分支按共享前缀分组。每条轨迹的优势等于奖励减去本组平均奖励。上图中，两条失败分支的优势都是 `−0.5`，两条成功分支都是 `+0.5`。
4. **更新策略。** 历史前缀和工具反馈不计入分支损失。只有非零优势轨迹中新生成的助手 Token 参与 PPO-Clip 更新，通过 PyTRIO 训练 LoRA 参数。

分叉只用于训练。评测时每种策略每题独立作答一次，模型需要在给定调用次数内自行恢复。分支采样机制参考了 [Fission-GRPO](THIRD_PARTY.md)，具体实现见[算法设计](docs/design.md)。

## 实验结果

测试集包含 **64 位未参与训练的合成客户**，每人有 6 张订单。模型要在 16 次调用内完成双单改址、跨单取址、地址互换或三单改址。严格成功要求所有目标地址正确、逐单核验通过，且没有误写其他订单。

| 策略 | 严格成功 | 成功率 | 跨单取址 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B 基座 | 19/64 | 29.69% | 6/16 |
| 标准 GRPO | 41/64 | 64.06% | 4/16 |
| GRPO + 恢复重采样 | 42/64 | 65.63% | 6/16 |
| 恢复重采样（余量 +1） | 42/64 | 65.63% | 6/16 |

三份 LoRA 各训练 20 步，使用同一个训练种子。“余量 +1”只影响训练时的选点。假设完成任务至少还需 5 次调用，这个策略要求分叉时至少剩 6 次。各组评测上限均为 16 次。

![每列对应同一位客户。恢复组相对标准 GRPO 有 6 题独自通过、5 题独自失败，其余 53 题结果相同。](assets/figures/phase6-results.svg)

**恢复组比标准 GRPO 多通过 1 题，尚无证据表明恢复训练带来稳定增益。** 逐题比较为 6 胜、53 平、5 负。三项预设比较经 Holm 校正后均为 `p = 1`。可查阅[完整结果与失败案例](docs/phase6.md)、[对照协议](docs/phase6_protocol.md)和[逐条轨迹](reports/phase6/)。

### 更多实验与失败分析

<details>
<summary><strong>提前到错误动作之前重新采样，效果如何？</strong></summary>

两种恢复策略各训练 4 步。在相同的 32 道开发题上，基座通过 4 题，报错后恢复策略通过 6 题，语义选点策略通过 7 题。两份 LoRA 仅有一题成败不同，双侧精确 McNemar 检验 `p = 1`。

从风险动作前重新采样的 12 条分支全部失败，其中 8 条再次出现同类风险，6 条仍获得正优势。部分核验进度和调用代价会影响奖励，所以即使整组都失败，仍有分支能超过组内均值。

![四批训练中各次分叉的位置与分支成败，以及三份策略在 32 道开发题上的配对结果。](assets/figures/phase7-results.svg)

[语义选点分析](docs/phase7.md) · [实验协议](docs/phase7_protocol.md) · [动作记录](reports/phase7/)

</details>

<details>
<summary><strong>连续故障和新指令模板会怎样影响表现？</strong></summary>

在 8 位客户、每人 8 个任务变体的评测中，基座完成 50/64，标准 GRPO 完成 62/64，恢复组完成 56/64。其中，恢复组在常用模板下通过 30/32，在训练时未见的工单或来信模板下通过 26/32。同一客户的变体彼此相关，不能当作 64 位独立客户。

![按客户对齐单订单与双订单、单次与连续故障、常用与新模板的八种组合。](assets/figures/challenge-results.svg)

[跨模板评测](docs/challenge.md) · [动作记录](reports/challenge/)

</details>

<details>
<summary><strong>多订单任务中，哪些题型最难完成？</strong></summary>

在 16 道开发题上，基座通过 5 题，两步恢复训练后通过 6 题。两种策略在跨单取址和三单改址上均为 0/4。这组小规模实验没有同配置的标准 GRPO 对照。

![16 道多订单开发题的成功情况、核验进度和旁单误写次数。](assets/figures/phase5-development.svg)

[多订单任务分析](docs/phase5.md) · [动作记录](reports/phase5/)

</details>

<details>
<summary><strong>采到的恢复分支有多少真正参与了训练？</strong></summary>

单订单实验中，21 个预留位置有 6 个采到了恢复组，其中 3 组产生非零优势，共有 992 个新生成 Token 参与分支损失。50 道同模板测试题上，基座通过 32 题，标准 GRPO 和恢复组都通过 50 题。这里按最终地址判分，核验情况单独统计。

![逐批展示普通组和恢复组，实心标记表示组内存在非零优势。](assets/figures/training-groups.svg)

[单订单训练对照](docs/phase4.md) · [动作记录](reports/mvp/)

</details>

## 本地复现

使用 Python 3.12 即可重放公开轨迹。以下命令只依赖标准库，无需下载模型权重。

```bash
git clone https://github.com/kljh753/RecoverAgent.git
cd RecoverAgent
python -m scripts.replay --task train-0039
python -m scripts.trajectory --check
```

第一条 Python 命令打印手表订单的原始轨迹、四条分支的动作与反馈，以及分支奖励和优势。第二条核对五套公开报告与交互式回放页的数据是否一致。

开发和测试使用 [uv](https://docs.astral.sh/uv/) 管理依赖。

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

在线训练和评测使用 PyTRIO，需要登录并设置费用上限。仓库公开了合成任务、模型动作和实验汇总，未分发模型权重、私有检查点地址或原始采样概率。完整命令与核验范围见[运行与复现](docs/reproduction.md)。

## 代码导览

| 想了解什么 | 从哪里读起 |
| --- | --- |
| 任务生成、故障注入与快照恢复 | [hard_tasks.py](recoveragent/hard_tasks.py) · [environment.py](recoveragent/environment.py) |
| 多轮采样、工具调用与分叉点选择 | [rollout.py](recoveragent/rollout.py) · [recovery.py](recoveragent/recovery.py) |
| 组内优势、Token 掩码与 LoRA 更新 | [advantages.py](recoveragent/advantages.py) · [trainer.py](recoveragent/trainer.py) |
| 训练、评测与原始日志审计 | [train.py](scripts/train.py) · [evaluate.py](scripts/evaluate.py) · [audit.py](scripts/audit.py) |
| 交互式回放与实验图表 | [trajectory.py](scripts/trajectory.py) · [figures.py](scripts/figures.py) |
