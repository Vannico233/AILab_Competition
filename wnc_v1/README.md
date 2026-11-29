# WNC v1

WNC v1 是 MegaLab R1 的固定站位双臂操作代码，包含 Isaac Sim 仿真环境、专家轨迹采集、Qwen3.5 LoRA 微调和闭环评测。四个任务分别初始化，机器人以 12° 前倾姿态进入控制阶段，动作接口控制双臂和夹爪。

| 任务 | 初始状态与目标 |
| --- | --- |
| `open` | 机器人正对冰箱。左手操作把手并推开门，门稳定在 90° 以上。 |
| `retrieve` | 冰箱门已打开。左手从侧面夹取深孔板，抬升并带出冰箱。 |
| `close` | 门已打开，左手已持板。右手关门并撤开。 |
| `handoff` | 机器人已在桌前，左手持板。右手接板并放入板座，再松手撤离。 |

`env/` 包含任务配置、相机标定、动作接口和 USD 资产。`experts/` 实现各任务的复位和专家策略。`agent_loop/` 为训练和推理共用对话、观测历史和模型编码。`train/` 和 `eval/` 提供微调和评测入口。Galbot 资产附带其 Apache 2.0 许可，见 [env/sim/galbot/LICENSE](env/sim/galbot/LICENSE)。

## 环境

以下命令均从 `wnc_v1/` 运行。采集和闭环评测使用 Isaac Sim 4.5 的 Python 环境，需要 RTX GPU、NumPy、SciPy 和 Pillow。训练和模型推理使用带 CUDA 的 PyTorch 环境，需要软件包 `transformers`（提供 `Qwen3_5ForConditionalGeneration`）、`peft` 和 `Pillow`，以及本地 Qwen3.5 基座权重。闭环评测可以用 `--model-python` 指定独立的模型解释器。

仓库提供运行所需的场景、模型接口和配置。轨迹由下方采集命令生成，也可以通过 `--dataset` 使用已有数据。`--base` 和可选的 `--adapter` 接收本地模型目录，训练后每个 `epoch-N` 目录可用作 LoRA adapter。

## 采集专家轨迹

使用 Isaac Sim 的 Python 解释器，输出目录须为新目录。下例每个任务采一条训练轨迹。

```bash
for task in open retrieve close handoff; do
    python -m experts.collect "$task" "dataset/$task/pilot_00" --slot 0
done
```

每条轨迹含 `turns.jsonl`、`result.json`、种子参数 `variation.json` 和头部、左腕、右腕三路图像。批量采集原强光方案时，每任务的 slot 0–99 用于训练、100–104 用于验证、105–109 用于测试。`python -m experts.batch "$PWD" retrieve 0` 在 Linux 上采集 `retrieve` 的第 0 分片。四个分片（0–3）合计覆盖 slot 5–109，slot 0–4 用单条入口采集。若训练使用整个批次，将单条入口生成的 slot 0–4 也放到 `dataset/strong_light_110/<task>/` 下，每条一目录。`--reserve` 可指定记录中的备用种子。

用 Pillow 可离线核对上面采集的四条 `pilot_00` 轨迹及训练和评测消息的一致性。

```bash
python -m eval.check_dataset --dataset dataset
```

## 微调与闭环评测

在模型环境中训练。`--dataset` 指向以四个任务为子目录的数据根目录，例如上面的 `dataset`，或批量采集后的 `dataset/strong_light_110`。训练读取成功轨迹，按 `variation.json` 跳过验证和测试样本。多卡训练可用 `torchrun --standalone --nproc-per-node=4 -m train.sft` 加同样的参数，其中 `--accum` 表示全局批大小，须能被进程数整除。

```bash
python -m train.sft --dataset dataset --base /path/to/qwen-base --output runs/sft
```

用 Isaac Sim 的 Python 解释器评测。下例选择 `handoff` 的测试 slot 105。评测目录须为新目录，结果包含 `result.json`、每步模型回复和观测图像。

```bash
python -m eval.run handoff --slot 105 \
    --base /path/to/qwen-base --adapter runs/sft/epoch-4 \
    --model-python /path/to/model-env/bin/python --output runs/eval_handoff
```

训练和评测共享最多八轮历史，按头部、左腕、右腕顺序传图。末端位姿在机器人基座坐标系中表达，+X 向前、+Y 向左、+Z 向上。动作契约和观测字段见 [env/system_prompt.txt](env/system_prompt.txt) 和 [env/tool.py](env/tool.py)。模型输出 `done` 后由仿真环境判定任务是否成功。
