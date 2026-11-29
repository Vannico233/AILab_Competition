"""Shared Qwen input encoding and local checkpoint inference for the Isaac worker."""
import argparse
import json
import sys


def inputs_for(messages, processor, device, *, thinking=True):
    from PIL import Image

    images = []
    for message in messages:
        for part in message["content"]:
            if part["type"] == "image":
                with Image.open(part["image"]) as im:
                    images.append(im.convert("RGB"))
    text = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    ending = "<think>" if thinking else "<think>\n\n</think>"
    if not text.rstrip().endswith(ending):
        raise ValueError("The checkpoint template does not match the selected action mode")
    return processor(text=[text], images=images, return_tensors="pt").to(device)


def append_tokens(inputs, tokens):
    import torch
    for key in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            extra = tokens if key == "input_ids" else torch.full_like(tokens, int(key == "attention_mask"))
            inputs[key] = torch.cat((inputs[key], extra.to(inputs[key].dtype)), dim=1)


def think(model, inputs, tokenizer):
    """Generate an unsupervised prefix from the observations alone before predicting the action."""
    import torch
    from env.env import ROLLOUT
    end = tokenizer.encode("</think>", add_special_tokens=False)
    if len(end) != 1:
        raise ValueError("Expected Qwen's single thinking-end token")
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            sequence = model.generate(**inputs, max_new_tokens=ROLLOUT["thinking_budget_tokens"],
                                      eos_token_id=end[0], do_sample=False, use_cache=True)
        prefix = sequence[:, inputs.input_ids.shape[1]:]
        if int(prefix[0,-1]) != end[0]:
            prefix = torch.cat((prefix,prefix.new_tensor([end])),dim=1)
        append_tokens(inputs, prefix)
        append_tokens(inputs, prefix.new_tensor([tokenizer.encode("\n\n", add_special_tokens=False)]))
    finally:
        model.train(training)


def load_model(base):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    return processor, model


def action_inputs(messages, processor, model, *, thinking=True):
    inputs = inputs_for(messages, processor, model.device, thinking=thinking)
    if thinking:
        think(model, inputs, processor.tokenizer)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter")
    args = parser.parse_args()
    import torch

    processor, model = load_model(args.base)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    for line in sys.stdin:
        with torch.inference_mode():
            inputs = action_inputs(json.loads(line), processor, model)
            ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            reply = processor.tokenizer.decode(ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
