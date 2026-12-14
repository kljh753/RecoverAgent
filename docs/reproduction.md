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
```

`scripts.replay` 在初版订单环境中重放测试轨迹和恢复组，核对成功、奖励、错误、终止原因和配对计数。`scripts.challenge` 重放[进阶评测](challenge.md)，分开检查开发、正式测试和每个因素的配对变化。`scripts.phase5` 重放[高难度训练](phase5.md)的普通组、恢复组和两轮配对开发集。`--task` 打印指定题目的动作与反馈。以上命令无需登录或调用模型。重放不能复原模型的采样概率，也不能从文本证明远程更新已经发生。

## 2. 安装与测试

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

开发环境使用 Windows、Python 3.12、PyTRIO 0.2.12 和 SwanLab 0.10.7。测试不提交远程训练。部分测试使用预设动作或模拟 SDK 返回值，模型实测数据单独保存在 [reports/mvp](../reports/mvp/)、[reports/challenge](../reports/challenge/) 和 [reports/phase5](../reports/phase5/)。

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

## 8. 从公开记录重绘 README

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
