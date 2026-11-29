"""Build one independent C1 decision or one supervised example."""

import json
from pathlib import Path


MODEL_FIELDS = ('robot_state', 'last_action', 'last_feedback', 'grounding')
CAMERAS = ('head', 'left_wrist', 'right_wrist')


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def build_input(static_prompt, instruction, observation, episode):
    """Resolve dataset-relative RGB files and build only the current decision's messages."""
    if set(observation) != {*MODEL_FIELDS, 'rgb'}:
        raise ValueError('Unexpected C1 decision fields')
    rgb = [Path(path) for path in observation['rgb']]
    if len(rgb) != 3 or any(path.is_absolute() or len(path.parts) != 2 or path.parts[0] != camera
                            for path, camera in zip(rgb, CAMERAS)):
        raise ValueError('Expected three current RGB images in head/left/right order')
    state = observation['robot_state']
    if set(state) != {'proprio', 'base_xy_yaw'} or set(state['proprio']) != {'left', 'right'}:
        raise ValueError('Unexpected robot_state fields')
    if any(set(state['proprio'][hand]) != {'xyz', 'quat_xyzw', 'gripper_rad'} for hand in ('left', 'right')):
        raise ValueError('Unexpected proprioception fields')
    system = f'{static_prompt.strip()}\n\nAssigned task\n{instruction}'
    text_block = {'type': 'text', 'text': json_text({key: observation[key] for key in MODEL_FIELDS})}
    image_blocks = [{'type': 'image', 'image': str(Path(episode) / path)} for path in rgb]
    return [{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
            {'role': 'user', 'content': [text_block, *image_blocks]}]


class Dataset:
    """Use a dataset root and read its exported episodes without maintaining chat state."""

    def __init__(self, root):
        self.root = Path(root)
        self.static_prompt = (self.root / 'policy_prompt.txt').read_text(encoding='utf8')
        self.instructions = json.loads((self.root / 'task_instructions.json').read_bytes())

    def input(self, task, episode, turn):
        return build_input(self.static_prompt, self.instructions[task], turn['input'], episode)

    def examples(self, task, split='train'):
        if task not in self.instructions or split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown task or split')
        for path in sorted((self.root / task).glob(f'{split}_*/turns.jsonl')):
            with path.open(encoding='utf8') as stream:
                for line in stream:
                    turn = json.loads(line)
                    if turn['supervise']:
                        target = {'role': 'assistant', 'content': [{'type': 'text', 'text': json_text(turn['action'])}]}
                        yield self.input(task, path.parent, turn), target
