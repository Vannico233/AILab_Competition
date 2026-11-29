"""Score the two final C1 scale100 adapters on identical recorded observations."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys


TASKS = ('open', 'pick', 'close', 'place')
EXPECTED_MANIFEST = 'd18597dc3dce1b88bd5719e1705021993cb50cf70a34ab225d28b9227e987ccc'
MODEL_LABELS = ('h100', 'ascend')
EXPECTED_ADAPTERS = {
    'h100': 'acd2757105118d8132681dd6dc7f4294fb5ce7a35d971075496471db3d7055c9',
    'ascend': '7ee35d730e0fd8fbc7b7a5361f112919b80ce9c0c09d4eac1231b57060353fed',
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def load_rows(dataset, actions):
    source = (dataset/'manifest.json').read_bytes()
    if hashlib.sha256(source).hexdigest() != EXPECTED_MANIFEST:
        raise ValueError('Unexpected published test manifest')
    success = json.loads((dataset/'_SUCCESS.json').read_bytes())
    entries = json.loads(source)['episodes']
    counts = Counter(entry['task'] for entry in entries)
    if (counts != dict.fromkeys(TASKS, 20) or success['manifest_sha256'] != EXPECTED_MANIFEST
            or success['episodes'] != 80 or success['decisions'] != 779):
        raise ValueError('Expected the committed 80-episode test release')
    reader = load_module('c1_test_input', dataset/'read_messages.py').Dataset(dataset)
    rows, slots, seeds = [], set(), set()
    for entry in entries:
        task, slot, seed = entry['task'], entry['slot'], entry['requested']['seed']
        folder = dataset/task/f'test_{slot:03d}'
        if (entry['split'] != 'test' or (task, slot) in slots or not 0 <= slot < 20 or seed in seeds
                or entry['path'] != folder.relative_to(dataset).as_posix() or not entry['passed']):
            raise ValueError(f'Invalid test episode {entry["path"]}')
        slots.add((task, slot))
        seeds.add(seed)
        with (folder/'turns.jsonl').open(encoding='utf8') as stream:
            episode = [json.loads(line) for line in stream]
        if len(episode) != entry['steps'] or episode[-1]['action'] != {'op':'done','status':'success'}:
            raise ValueError(f'Incomplete trajectory {folder}')
        previous = None
        for step, turn in enumerate(episode):
            if turn['supervise'] is not True or turn['input']['last_action'] != previous:
                raise ValueError(f'Unexpected supervision at {folder}/{step}')
            target = actions.validate(turn['action'])
            rows.append(dict(task=task, slot=slot, seed=seed, step=step+1, target=target,
                             messages=reader.input(task, folder, turn)))
            previous = target
    if len(rows) != 779:
        raise ValueError('Test decision table changed')
    return rows


def preprocess(batch, processor):
    from PIL import Image

    tokenizer = processor.tokenizer
    text, images, answers = [], [], []
    for row in batch:
        text.append(tokenizer.apply_chat_template(row['messages'], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False))
        for block in row['messages'][-1]['content']:
            if block['type'] == 'image':
                with Image.open(block['image']) as image:
                    images.append(image.convert('RGB'))
        target = json.dumps(row['target'], ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        answers.append([*tokenizer.encode(target, add_special_tokens=False), tokenizer.eos_token_id])
    if len(images) != 3*len(batch):
        raise ValueError('The test input must contain the current three camera views per decision')
    return processor(text=text, images=images, padding=True, return_tensors='pt'), answers


def likelihood(model, inputs, answers, pad_id):
    import torch
    from torch.nn.functional import cross_entropy

    device = inputs['input_ids'].device
    width = max(map(len, answers))
    labels = torch.full((len(answers), width), -100, dtype=torch.long, device=device)
    for index, row in enumerate(answers):
        labels[index, :len(row)] = torch.tensor(row, device=device)
    mask = labels.ne(-100)
    payload = {**inputs, 'input_ids': torch.cat([inputs['input_ids'], labels.masked_fill(~mask, pad_id)], dim=1)}
    for key in ('attention_mask', 'token_type_ids', 'mm_token_type_ids'):
        if key in payload:
            suffix = mask if key == 'attention_mask' else torch.zeros_like(labels)
            payload[key] = torch.cat([payload[key], suffix.to(payload[key].dtype)], dim=1)
    scores = model(**payload, use_cache=False, logits_to_keep=width+1).logits
    losses = cross_entropy(scores[:, :-1].transpose(1, 2).float(), labels, reduction='none')
    return losses.sum(dim=1).tolist()


def quaternion(pose):
    axis = [pose[key] for key in ('rx','ry','rz')]
    angle = math.hypot(*axis)
    if not math.isfinite(angle):
        return None
    if not angle:
        return [1., 0., 0., 0.]
    scale = math.sin(.5*angle)
    return [math.cos(.5*angle), *(scale*x/angle for x in axis)]


def scored_action(text, target, actions):
    try:
        result = actions.validate(json.loads(text, object_pairs_hook=actions.unique_object))
    except (ValueError, TypeError, OverflowError) as error:
        return {'prediction': None, 'valid': False, 'op_match': False, 'interface_match': False,
                'exact_match': False, 'parse_error': str(error)}
    op = target['op']
    same_op = result['op'] == op
    interface = (('op','status') if op == 'done' else ('op','hand','frame') if op == 'move_eepose'
                 else ('op','hand'))
    matched = same_op and all(result.get(key) == target.get(key) for key in interface)
    data = dict(prediction=result, valid=True, op_match=same_op, interface_match=matched,
                exact_match=result == target)
    if matched and op == 'move_eepose':
        pose, original = result['pose'], target['pose']
        distance = math.dist([pose[k] for k in ('x','y','z')], [original[k] for k in ('x','y','z')])
        result_rotation, target_rotation = quaternion(pose), quaternion(original)
        if math.isfinite(distance) and result_rotation is not None and target_rotation is not None:
            chord = min(math.dist(target_rotation,result_rotation), math.dist(target_rotation,[-q for q in result_rotation]))
            data.update(translation_m=distance, rotation_deg=math.degrees(4*math.asin(min(1.,.5*chord))))
    elif matched and op == 'set_gripper':
        data['gripper_abs_error'] = abs(float(result['opening'])-float(target['opening']))
    return data


def score(rows, base, weights, batch_size, actions):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = 'left'
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
    model = PeftModel.from_pretrained(model, weights['h100'], adapter_name='h100')
    model.load_adapter(weights['ascend'], adapter_name='ascend')
    model.to('cuda').eval()
    print('READY', torch.__version__, torch.cuda.get_device_name(), 'batch', batch_size, flush=True)
    results = []
    with torch.inference_mode():
        for first in range(0, len(rows), batch_size):
            batch = rows[first:first+batch_size]
            inputs, answers = preprocess(batch, processor)
            inputs = inputs.to(model.device)
            prefix_len = inputs['input_ids'].shape[1]
            records = [{key:value for key,value in row.items() if key != 'messages'} for row in batch]
            for label in MODEL_LABELS:
                model.set_adapter(label)
                nll = likelihood(model, inputs, answers, pad_id)
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=256,
                                           eos_token_id=tokenizer.eos_token_id, pad_token_id=pad_id, use_cache=True)
                text = tokenizer.batch_decode(generated[:, prefix_len:], skip_special_tokens=True)
                for index, (record, answer) in enumerate(zip(records, text, strict=True)):
                    prediction = scored_action(answer.strip(), record['target'], actions)
                    if not math.isfinite(nll[index]):
                        raise ValueError(f'Non-finite token loss for {label} on {record}')
                    record[label] = {**prediction,'text':answer.strip(),'nll_sum':nll[index],
                                     'token_count':len(answers[index])}
            results.extend(records)
            print('SCORED', len(results), '/', len(rows), flush=True)
    return results


def summarize(rows, label):
    values = [row[label] for row in rows]
    targets = Counter(row['target']['op'] for row in rows)
    positive = [row for row in rows if row[label]['valid']
                and row[label]['prediction'] == {'op':'done','status':'success'}]
    correct = sum(row['target']['op'] == 'done' for row in positive)
    numbers = {}
    for key in ('translation_m','rotation_deg','gripper_abs_error'):
        samples = sorted(value[key] for value in values if key in value)
        if not samples:
            numbers[key] = dict(count=0, mean=None, median=None, p90=None)
            continue
        numbers[key] = dict(count=len(samples), mean=statistics.fmean(samples), median=statistics.median(samples),
                            p90=samples[math.ceil(.9*len(samples))-1])
    count = sum(value['token_count'] for value in values)
    return dict(decisions=len(rows), targets=dict(targets), valid=sum(v['valid'] for v in values),
                op_match=sum(v['op_match'] for v in values), interface_match=sum(v['interface_match'] for v in values),
                exact_match=sum(v['exact_match'] for v in values), token_count=count,
                nll_per_token=math.fsum(v['nll_sum'] for v in values)/count, done_success_expected=targets['done'],
                done_success_predicted=len(positive), done_success_correct=correct,
                premature_success=len(positive)-correct, errors=numbers)


def aggregate(folder, shards):
    parts = [json.loads((folder/f'shard_{n:02d}.json').read_bytes()) for n in range(shards)]
    expected_hashes = parts[0]['adapter_sha256']
    for number, item in enumerate(parts):
        if (item['manifest_sha256'] != EXPECTED_MANIFEST or item['index'] != number or item['shards'] != shards
                or item['limit'] is not None or item['adapter_sha256'] != expected_hashes):
            raise ValueError(f'Shard {number} mixes incompatible inputs')
    rows = sorted((row for item in parts for row in item['rows']),
                  key=lambda row:(TASKS.index(row['task']),row['slot'],row['step']))
    keys = {(row['task'],row['slot'],row['step']) for row in rows}
    episodes = {(row['task'],row['slot']):row['seed'] for row in rows}
    if len(keys) != len(rows) or len(rows) != 779 or len(episodes) != 80 or len(set(episodes.values())) != 80:
        raise ValueError('Offline results have missing or duplicate test decisions')
    for (task,slot), seed in episodes.items():
        episode = [row for row in rows if (row['task'],row['slot']) == (task,slot)]
        if (not 0 <= slot < 20 or [row['step'] for row in episode] != list(range(1,len(episode)+1))
                or any(row['seed'] != seed for row in episode) or episode[-1]['target']['op'] != 'done'):
            raise ValueError(f'Incomplete scored episode {task}/{slot}')
    summary = dict(manifest_sha256=EXPECTED_MANIFEST, adapter_sha256=expected_hashes, episodes=len(episodes),
                   decisions=len(rows),
                   models={label:{task:summarize(rows if task == 'total' else [r for r in rows if r['task']==task],
                                                 label) for task in ('total',*TASKS)} for label in MODEL_LABELS})
    atomic_json(folder/'summary.json', summary)
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)


def atomic_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
    pending.replace(path)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='aggregate':
        parser = argparse.ArgumentParser(description='Combine a complete set of offline decision shards.')
        parser.add_argument('folder', type=Path)
        parser.add_argument('--shards', type=int, required=True)
        args = parser.parse_args(sys.argv[2:])
        aggregate(args.folder,args.shards)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('base', type=Path)
    parser.add_argument('h100', type=Path)
    parser.add_argument('ascend', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--shards', type=int, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards <= 20 or args.batch < 1:
        parser.error('Invalid shard count, index or batch size')
    actions = load_module('c1_action_validation', args.root/'env/actions.py')
    dataset = args.root/'dataset/c1_scale100_test'
    rows = [row for row in load_rows(dataset, actions) if row['slot'] % args.shards == args.index]
    if args.limit is not None:
        rows = rows[:args.limit]
    weights = {label: getattr(args, label) for label in MODEL_LABELS}
    hashes = {label:digest(path/'adapter_model.safetensors') for label,path in weights.items()}
    if hashes != EXPECTED_ADAPTERS:
        raise ValueError(f'Unexpected evaluation checkpoint file hashes {hashes}')
    result = dict(manifest_sha256=EXPECTED_MANIFEST, index=args.index, shards=args.shards,
                  labels=MODEL_LABELS, batch=args.batch, limit=args.limit,
                  adapter_sha256=hashes,
                  rows=score(rows, args.base, weights, args.batch, actions))
    atomic_json(args.output,result)


if __name__ == '__main__':
    main()
