"""Train a Qwen3.5 LoRA policy on the published C1 decision dataset."""

import argparse
import json
from pathlib import Path


DATASET = Path(__file__).resolve().parents[1] / "dataset/c1_scale100"
CAMERAS = ("head", "left_wrist", "right_wrist")
INPUT_FIELDS = ("robot_state", "last_action", "last_feedback", "grounding")
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def load_dataset(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    system = (root / "policy_prompt.txt").read_text(encoding="utf8").strip()
    tasks = json.loads((root / "task_instructions.json").read_bytes())
    splits = {"train": [], "validation": []}
    for entry in manifest["episodes"]:
        task, split = entry["task"], entry["split"]
        if split not in splits:
            continue
        folder = Path(entry["path"])
        if len(folder.parts) != 2 or folder.parts[0] != task or not folder.name.startswith(f"{split}_"):
            raise ValueError(f"Invalid episode path {folder}")
        turns = (root / folder / "turns.jsonl").read_text(encoding="utf8").splitlines()
        previous = None
        if not turns or len(turns) != entry["steps"]:
            raise ValueError(f"Incomplete episode {folder}")
        for step, line in enumerate(turns):
            row = json.loads(line)
            obs, action = row["input"], row["action"]
            if set(obs) != {*INPUT_FIELDS, "rgb"} or obs["last_action"] != previous:
                raise ValueError(f"Invalid current-step observation in {folder}, step {step}")
            if step == 0 and obs["last_feedback"] is not None:
                raise ValueError(f"First action must start without previous feedback in {folder}")
            rgb = [Path(path) for path in obs["rgb"]]
            if len(rgb) != 3 or any(path.is_absolute() or len(path.parts) != 2 or path.parts[0] != camera
                                    for path, camera in zip(rgb, CAMERAS)):
                raise ValueError(f"Expected current head, left wrist, right wrist images in {folder}, step {step}")
            images = [root / folder / path for path in rgb]
            if any(not image.is_file() for image in images):
                raise FileNotFoundError(f"Missing RGB in {folder}, step {step}")
            op = action["op"]
            if op not in {"move_eepose", "set_gripper", "done"} or (op == "done") != (step == len(turns) - 1):
                raise ValueError(f"Invalid six-action target in {folder}, step {step}")
            previous = action
            if row["supervise"] is True:
                prompt = f"{system}\n\nAssigned task\n{tasks[task]}"
                text = compact({field: obs[field] for field in INPUT_FIELDS})
                splits[split].append((prompt, text, images, compact(action)))
    if not splits["train"]:
        raise ValueError(f"No supervised training decisions in {root}")
    return splits


def collate(examples, processor):
    import torch
    from PIL import Image

    (prompt, text, paths, action), = examples
    messages = [
        {"role": "system", "content": [{"type": "text", "text": prompt}]},
        {"role": "user", "content": [{"type": "text", "text": text},
                                      *({"type": "image", "image": str(p)} for p in paths)]},
    ]
    tokenizer = processor.tokenizer
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    inputs = processor(text=[prefix], images=images, return_tensors="pt")
    tokens = tokenizer.encode(action, add_special_tokens=False)
    answer = torch.tensor([[*tokens, tokenizer.eos_token_id]])
    inputs["input_ids"] = torch.cat((inputs["input_ids"], answer), dim=1)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            suffix = answer.new_full(answer.shape, int(key == "attention_mask"), dtype=inputs[key].dtype)
            inputs[key] = torch.cat((inputs[key], suffix), dim=1)
    # The logit immediately before the answer predicts its first token.
    inputs["labels"] = torch.cat((answer.new_full((1, 1), -100), answer), dim=1)
    inputs["logits_to_keep"] = inputs["labels"].shape[1]
    return inputs


def action_loss(outputs, labels, num_items_in_batch=None):
    from torch.nn.functional import cross_entropy

    logits = outputs.logits[:, :-1].flatten(0, 1).float()
    targets = labels[:, 1:].reshape(-1)
    count = targets.numel() if num_items_in_batch is None else num_items_in_batch
    return cross_entropy(logits, targets, reduction="sum") / count


def main(backend="cuda"):
    from functools import partial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--base", help="Local Qwen3.5 base checkpoint")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accum", type=int, default=8, help="Gradient accumulation steps per device")
    parser.add_argument("--lr", type=float, default=5e-5)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", help="Resume from a checkpoint directory under the training output")
    start.add_argument("--adapter", type=Path, help="Warm-start LoRA weights with a new optimizer and schedule")
    parser.add_argument("--check-data", action="store_true", help="Check the published dataset and exit")
    args = parser.parse_args()
    if not args.check_data and (not args.base or args.output is None or min(args.epochs, args.accum) < 1 or args.lr <= 0):
        parser.error("Training requires --base, --output and positive --epochs, --accum and --lr")
    data = load_dataset(args.dataset)
    if args.check_data:
        print({split: len(rows) for split, rows in data.items()})
        return

    import torch
    if backend == "npu":
        import torch_npu  # Registers the NPU device and HCCL backend.
    if not getattr(torch, backend).is_available():
        parser.error(f"No available {backend} device")

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments, set_seed

    options = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=args.accum,
        bf16=True, optim="adamw_torch", seed=1711, label_names=["labels"], remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_backend="nccl" if backend == "cuda" else "hccl", ddp_find_unused_parameters=False,
        dataloader_pin_memory=backend == "cuda", eval_strategy="epoch" if data["validation"] else "no",
        prediction_loss_only=True, save_strategy="epoch", logging_steps=10, report_to="none",
    )
    if options.device.type != backend:
        parser.error(f"Expected {backend}, got {options.device}")
    if options.n_gpu > 1:
        parser.error("Use torchrun for multiple devices, or expose one device for a single process")
    set_seed(options.seed)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa" if backend == "cuda" else "eager",
    )
    model.config.text_config.use_cache = False
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter.resolve(strict=True)), is_trainable=True)
    else:
        layers = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
                  and ".language_model." in name and name.rsplit(".", 1)[-1] in PROJECTIONS]
        if not layers:
            raise ValueError("No Qwen3.5 language projections found for LoRA")
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=layers, task_type="CAUSAL_LM"))
    trainer = Trainer(model=model, args=options, train_dataset=data["train"], eval_dataset=data["validation"] or None,
                      data_collator=partial(collate, processor=processor), processing_class=processor,
                      compute_loss_func=action_loss)
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model()


if __name__ == "__main__":
    main()
