# RecoverAgent

**工具调用出错后，模型能否根据反馈修正下一步？** RecoverAgent 用可重放的订单环境，比较 Qwen3.5-4B 基座、标准 GRPO 和加入失败轨迹重采样的 GRPO。模型自己决定如何查询、修改和核验订单。环境根据最终订单状态计分。

[实验结果](docs/phase4.md) · [运行与复现](docs/reproduction.md) · [架构与算法](docs/design.md) · [公开数据](reports/mvp/) · [参考实现与许可](THIRD_PARTY.md)

## 先看结果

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
python -m scripts.replay
python -m scripts.replay --task test-0001
python -m scripts.replay --task train-0039
```

- `test-0001` 展示同一次临时写入失败后，三种策略如何行动。标准 GRPO 最后一步才写入，恢复组还完成了核验。
- `train-0039` 展示失败父轨迹与四条后缀。模型读到订单版本 3 却提交了 4。恢复后两个分支仍传 4，另外两个改用 3 并成功核验。四个分支的组内优势为 `[-0.5, -0.5, +0.5, +0.5]`。

## 恢复训练如何工作

```mermaid
flowchart LR
    A[当前 LoRA 策略] --> B[普通任务组]
    B --> C[最终失败的轨迹]
    C --> D[错误后的提示与环境快照]
    D --> E[各自恢复并重新采样]
    A --> E
    B --> F[同一任务内计算优势]
    E --> G[同一前缀内计算优势]
    G --> H[只训练新助手 Token]
    F --> I[一次 PPO 反传与 LoRA 更新]
    H --> I
```

1. `OrderEnv` 维护订单、版本、待触发故障和随机数状态。环境支持并发编辑、临时失败和地址格式限制，工具反馈不会提供修复策略。
2. 每批 4 组，每组 4 条。恢复模式预留 1 组，从批内最终失败轨迹中取合格错误节点。每条后缀独立恢复环境，沿用剩余尝试次数。没有候选时补普通组。
3. 普通轨迹和恢复后缀均按 `success - 0.05 × repeated_errors - 0.01 × tool_calls` 计分。后缀不重复扣历史惩罚。工具反馈和历史前缀只作上下文。PPO 使用新生成的助手 Token 及其采样 logprob。
4. 组内奖励减均值得到优势。同分组不参与反传。有效普通组与恢复组使用同一版采样策略，共同更新 LoRA。

机制参考 [Fission-GRPO](https://arxiv.org/abs/2601.15625)，这里采用固定组比例和原生环境错误反馈，未实现论文的完整训练流程。

## 恢复分支实际贡献了多少训练信号？

![按采样批次展示有非零优势的普通组和恢复组](reports/mvp/groups.png)

每格代表一组轨迹，深色表示有非零优势。恢复训练预留了 21 个位置，其中 6 个采到合格前缀，15 个回退到普通任务。3 个恢复组产生了非零优势，合计 **992 个新生成 Token** 参与损失。三个节点都来自模型自己提交了错误版本号的任务。标准组和恢复组的更新次数相同，实际采样批数分别为 29 和 21，不能把费用差直接归因于算法。

## 开发与训练

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

正式训练使用 PyTRIO、LoRA rank 16、PPO clip 0.2、学习率 `1e-5`、每条最多 6 次调用。默认配置只做两次有效更新。在线训练和评测需要登录并指定人民币估算上限，详见[运行与复现](docs/reproduction.md)。

| 从哪里开始 | 对应内容 |
| --- | --- |
| [environment.py](recoveragent/environment.py) · [tasks.py](recoveragent/tasks.py) | 有状态订单、故障注入、快照与数据隔离 |
| [rollout.py](recoveragent/rollout.py) · [recovery.py](recoveragent/recovery.py) | 多轮工具调用、原始采样 ID、错误前缀选择与分叉 |
| [advantages.py](recoveragent/advantages.py) · [trainer.py](recoveragent/trainer.py) | 组内优势、右移 Mask、混合训练与权重校验 |
| [replay.py](scripts/replay.py) · [audit.py](scripts/audit.py) · [compare.py](scripts/compare.py) | 无凭据重放、原始轨迹审计与结果导出 |
| [开发日志](docs/development_log.md) · [早期试验](docs/phase3.md) | 技术取舍、零信号试验和已知限制 |

公开仓库包含合成任务的动作、分支、训练曲线和评测汇总。模型权重、私有 Checkpoint 地址、原始 Token 日志和本地凭据不随仓库分发。
