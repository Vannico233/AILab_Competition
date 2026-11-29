"""Build identical decision messages for teacher forcing and online control."""
import json

from agent_loop.history import EpisodeHistory
from env.env import ROLLOUT, SYSTEM, TASK_CONFIG
from env.tool import decode, validate


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Conversation:
    def __init__(self, task):
        self.task = task
        self.wrist = TASK_CONFIG[task]["initial_wrist"]
        self.memory = EpisodeHistory()
        self.previous = None
        self.messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]

    def observe(self, state, images):
        if self.messages[-1]["role"] == "user" or self.previous == {"op": "done"}:
            raise RuntimeError("Observation out of order or episode already finished")
        if len(images) != 3 or state["task"] != TASK_CONFIG[self.task]["instruction"]:
            raise ValueError("Expected the assigned task and three ordered RGB images")
        # The demonstrator's next active hand is unavailable on a model rollout.
        context = self.memory.observe(dict(state, wrist=self.wrist), self.previous)
        content = [{"type": "text", "text": encode(context)}]
        content.extend({"type": "image", "image": str(path)} for path in images)
        self.messages.append({"role": "user", "content": content})
        keep = ROLLOUT["prior_turns"]
        if keep is None:
            return list(self.messages)
        if type(keep) is not int or keep < 0:
            raise ValueError("prior_turns must be null or a nonnegative integer")
        window = self.messages[1:][-(2 * keep + 1):]
        # Do not leak older transitions through the nested history of a retained user turn.
        for pos in range(0, len(window), 2):
            content = window[pos]["content"]
            state = json.loads(content[0]["text"])
            available = pos // 2
            state["history"] = state["history"][-available:] if available else []
            window[pos] = {"role":"user", "content":[{"type":"text","text":encode(state)}, *content[1:]]}
        return [self.messages[0], *window]

    def reply(self, action):
        validate(action)
        if self.messages[-1]["role"] != "user":
            raise RuntimeError("A reply requires a current observation")
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": encode(action)}]})
        self.previous = action
        if "hand" in action:
            self.wrist = action["hand"]
        elif action["op"] == "joint_posture":
            sides = {joint.split("_")[0] for joint in action["targets"]}
            if len(sides) == 1:
                self.wrist = sides.pop()


def rollout(task, env, generate, log, max_steps):
    conversation = Conversation(task)
    for i in range(max_steps):
        state, images = env.observe(i, conversation.wrist)
        messages = conversation.observe(state, images)
        reply = generate(messages)
        record = dict(
            step=i,
            context=json.loads(messages[-1]["content"][0]["text"]),
            rgb=[str(path) for path in images],
            reply=reply,
        )
        log.write(encode(record) + "\n")
        log.flush()
        action = decode(reply)
        conversation.reply(action)
        if action["op"] == "done":
            return dict(reason="done", steps=i + 1, **env.outcome())
        env.execute(action)
    return dict(passed=False, reason="step_limit", steps=max_steps)
