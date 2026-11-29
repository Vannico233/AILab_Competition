"""LoRA SFT on assistant action tokens, with the same conversation as online inference."""
import argparse
import json
import os
import random
from datetime import timedelta
from pathlib import Path

from agent_loop.loop import Conversation, encode
from agent_loop.model import action_inputs, append_tokens, load_model
from env.env import ROOT, ROLLOUT, TASK_CONFIG


def examples(dataset):
    for task in TASK_CONFIG:
        for file in sorted((dataset / task).glob("*/turns.jsonl")):
            manifest = file.parent / "variation.json"
            if manifest.is_file() and json.loads(manifest.read_text())["split"] != "train":
                continue
            if not json.loads((file.parent / "result.json").read_text())["passed"]:
                continue
            chat = Conversation(task)
            for line in file.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                images = [file.parent / path for path in row["rgb"]]
                messages = chat.observe(row["context"], images)
                action = row["action"]
                chat.reply(action)
                yield messages, encode(action)
            if chat.previous != {"op": "done"}:
                raise ValueError(f"Truncated episode: {file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--accum", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.accum) < 1:
        parser.error("epochs and accum must be positive")
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import set_seed

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(device)
    if args.accum % world:
        parser.error("--accum (global batch size) must be divisible by the number of ranks")
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=1))
    set_seed(1711)
    rows = list(examples(args.dataset))
    if not rows:
        raise ValueError("No completed training episodes")
    processor, base = load_model(args.base)
    layers = [
        name
        for name, mod in base.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and ".language_model." in name
        and name.rsplit(".", 1)[-1]
        in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    ]
    if not layers:
        raise ValueError("Checkpoint has no matching Qwen language projections")
    model = get_peft_model(
        base, LoraConfig(r=16, lora_alpha=32, target_modules=layers, task_type="CAUSAL_LM")
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)
    network = (torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], broadcast_buffers=False)
               if world > 1 else model)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "resume.pt"
    completed = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        completed = saved["step"]
    if rank == 0:
        print(f"Loaded {len(rows)} training decisions on {world} ranks, resuming at {completed}", flush=True)
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        random.Random(1711 + epoch).shuffle(order)
        for first in range(0, len(rows), args.accum):
            step += 1
            if step <= completed:
                continue
            batch = order[first : first + args.accum]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(batch), world):
                index = offset + rank
                # Every rank participates in the final reduction, even for a partial batch.
                messages, answer = rows[batch[min(index, len(batch)-1)]]
                inputs = action_inputs(messages, processor, model, thinking=ROLLOUT.get("sft_thinking", True))
                tokens = processor.tokenizer.encode(answer, add_special_tokens=False)
                tokens.append(processor.tokenizer.eos_token_id)
                targets = torch.tensor([tokens], device=model.device)
                append_tokens(inputs, targets)
                logits = network(**inputs, use_cache=False, logits_to_keep=len(tokens) + 1).logits
                loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), targets[0])
                (loss * (world if index < len(batch) else 0) / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            last = first + args.accum >= len(rows)
            if rank == 0:
                if step == 1 or step % 10 == 0:
                    print(f"Epoch {epoch+1} update {step} rank0 loss {loss.item():.4f}", flush=True)
                if last:
                    model.save_pretrained(args.output / f"epoch-{epoch+1}")
                if step % 25 == 0 or last:
                    tmp = checkpoint.with_suffix(".pending")
                    torch.save(dict(step=step, adapter=get_peft_model_state_dict(model),
                                    optimizer=optimizer.state_dict()), tmp)
                    tmp.replace(checkpoint)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
