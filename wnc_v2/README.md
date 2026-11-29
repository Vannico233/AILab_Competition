# WNC v2 · C1 400-demo SFT

该目录复现 MegaLab C1 的 scale100 实验。Open、Pick、Close、Place 各有 100 条训练 demo，共 400 条轨迹、3,896 个监督决策。H100 和 Ascend 两路均从同一 Qwen3.5 基座训练 3 epochs，共 732 次 optimizer update。全局 batch 为 16，学习率为 5e-5，LoRA rank 16、alpha 32。

每次决策使用当前头部与两路腕部图像、机器人状态、上一动作及反馈和 grounding。SFT 与推理均关闭 thinking，训练目标为专家动作 JSON 及结束符。动作接口见 [env/actions.py](env/actions.py)，输入模板见 [configs/policy/](configs/policy/)。

| 目录 | 用途 |
| --- | --- |
| `train/` | CUDA 和 Ascend SFT 入口及数据校验 |
| `eval/` | 标准闭环评测、Pick/Place surface guard 复评、离线决策评测 |
| `configs/` | 模型输入模板、工位校准和测试重置参数 |
| `env/`、`batches/` | 动作接口、USD 场景、评测使用的冻结仿真和复位代码 |
| `checkpoints/` | H100 和 Ascend 各一份 Epoch 3 LoRA adapter |
| `results/` | 训练参数、权重校验和及已验证的评测汇总 |
| `dataset/` | 训练和离线评测数据的本地挂载位置 |

## 训练

以下命令从 `wnc_v2/` 执行。模型环境需要支持 `Qwen3_5ForConditionalGeneration` 的 Transformers、PyTorch、PEFT、Accelerate 和 Pillow。Ascend 环境另外需要 `torch_npu` 和 HCCL。将实验所用的 Qwen3.5 基座准备为本地目录 `base_model/`，也可把命令中的基座路径替换为自己的绝对路径。两份 adapter 配置里的基座路径为相对位置。

将训练数据放到 `dataset/c1_scale100/`。数据根目录提供 `manifest.json`、`policy_prompt.txt`、`task_instructions.json` 和各任务的 `train_NNN/turns.jsonl` 与三路图像。校验输出应为 `{'train': 3896, 'validation': 0}`。

```bash
python -m train.sft --check-data

# 原实验的 CUDA 路径，8 张 H100，每张卡累积 2 步
torchrun --standalone --nproc-per-node=8 -m train.sft \
  --base base_model --dataset dataset/c1_scale100 --output runs/h100 \
  --epochs 3 --accum 2 --lr 5e-5

# 原实验的 Ascend 路径，16 张 910B，每张卡累积 1 步
torchrun --standalone --nproc-per-node=16 -m train.sft_ascend \
  --base base_model --dataset dataset/c1_scale100 --output runs/ascend \
  --epochs 3 --accum 1 --lr 5e-5
```

## 评测

闭环仿真使用 Isaac Sim 4.5、NumPy、SciPy 和 Pillow。仿真解释器与模型解释器可独立配置。发布的两个 adapter 都由评测脚本在 CUDA 模型进程中加载。

Windows 用户应把仓库放在较短的路径下，例如 `D:\AILab`，以便 USD 加载嵌套纹理和物理图层。

```bash
ISAAC_PY=/path/to/isaac-sim/python.sh
MODEL_PY=/path/to/model-env/bin/python

# 索引 0 是 configs/test_resets.json 中的第一条测试重置。
"$ISAAC_PY" -m eval.eval . configs/test_resets.json runs/closed_loop/000 \
  "$MODEL_PY" base_model checkpoints/h100/epoch-3 checkpoints/ascend/epoch-3 0

# Pick/Place 的 surface guard 复评使用独立的 40 条重置。
"$ISAAC_PY" -m eval.eval_surface . configs/surface_resets.json runs/surface/000 \
  "$MODEL_PY" base_model checkpoints/h100/epoch-3 checkpoints/ascend/epoch-3 0
```

标准闭环的测试索引为 0–79，每一条重置使用独立输出目录。可用 `--only h100` 或 `--only ascend` 只跑一份 adapter。仿真由随包重置配置生成场景和图像，启动闭环时直接使用 `configs/policy/` 的静态输入模板。

离线评测读取原有固定测试数据，需将其放到 `dataset/c1_scale100_test/`。预期为 80 条轨迹、779 个决策。分片合并命令如下。

```bash
for index in 0 1 2 3 4 5 6 7; do
  "$MODEL_PY" -m eval.offline_scale100 . base_model \
    checkpoints/h100/epoch-3 checkpoints/ascend/epoch-3 runs/offline \
    --index "$index" --shards 8
done
"$MODEL_PY" -m eval.offline_scale100 aggregate runs/offline --shards 8
```

## 已完成结果

| adapter | Open | Pick | Close | Place | 标准闭环 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 Epoch 3 | 9/20 | 2/20 | 14/20 | 0/20 | **25/80** |
| Ascend Epoch 3 | 1/20 | 5/20 | 1/20 | 0/20 | **7/80** |

同一对 adapter 在 surface guard 版本的 Pick/Place 复评中分别为 **3/40** 和 **1/40**。标准闭环、surface guard 复评和离线结果各有独立 JSON，见 [results/](results/)。
