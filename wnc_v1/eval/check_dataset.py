"""Check all RGB files, history feedback, expert labels and conversation turns offline."""
import argparse
import io
import json
from pathlib import Path

from PIL import Image
from agent_loop.history import EpisodeHistory
from agent_loop.loop import rollout
from env.env import ROOT, ROLLOUT, TASK_CONFIG
from env.tool import validate
from train.sft import examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset",
                        help="Pilot dataset containing one pilot_00 episode per task")
    args = parser.parse_args()
    teacher = iter(examples(args.dataset))
    total = 0
    for task, config in TASK_CONFIG.items():
        folder = args.dataset / task / "pilot_00"
        rows = list(map(json.loads, (folder / "turns.jsonl").read_text().splitlines()))
        assert json.loads((folder / "result.json").read_text())["passed"]
        assert sum(row["action"] == {"op": "done"} for row in rows) == 1
        assert rows[-1]["action"] == {"op": "done"}
        memory, prev = EpisodeHistory(), None
        for i, row in enumerate(rows):
            ctx = row["context"]
            assert memory.observe(ctx, prev) == ctx
            assert len(ctx["history"]) == min(i, ROLLOUT["history_length"])
            assert [Path(k).parts[0] for k in row["rgb"]] == ROLLOUT["cameras"]
            for k in row["rgb"]:
                with Image.open(folder / k) as im:
                    im.load()
                    assert im.size == tuple(ROLLOUT["image_size"]) and im.mode == "RGB"
            prev = validate(row["action"])
            assert ctx["task"] == config["instruction"]

        class RecordedTrajectory:
            def observe(self, i, wrist):
                self.current = rows[i]
                return self.current["context"], [folder / k for k in self.current["rgb"]]

            def execute(self, action):
                assert action == self.current["action"]

            def outcome(self):
                return {"passed": self.current["action"] == {"op": "done"}}

        def teacher_reply(messages):
            expected, label = next(teacher)
            assert expected == messages
            return label

        result = rollout(task, RecordedTrajectory(), teacher_reply, io.StringIO(), len(rows))
        assert result == dict(reason="done", steps=len(rows), passed=True)
        print(task, len(rows), "decisions")
        total += len(rows)
    assert next(teacher, None) is None
    print(f"{total} decisions, {total*3} RGB files; training and rollout messages match.")


if __name__ == "__main__":
    main()
