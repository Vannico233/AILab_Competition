"""Physical policy evaluation at one of the four independent stations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from agent_loop.loop import rollout
from env.env import ROOT, ROLLOUT, TASK_CONFIG, selected_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASK_CONFIG)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model-python", default=sys.executable)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=ROLLOUT["max_steps"])
    parser.add_argument("--slot", type=int, choices=range(110), metavar="0..109")
    parser.add_argument("--reserve", type=int, default=0, help="Reserve index from variation.json")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("max-steps must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    cmd = [args.model_python, "-u", "-m", "agent_loop.model", "--base", str(args.base.resolve())]
    if args.adapter:
        cmd += ["--adapter", str(args.adapter.resolve())]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False})
    try:
        with subprocess.Popen(
            cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8"
        ) as model:

            def generate(messages):
                model.stdin.write(json.dumps(messages) + "\n")
                model.stdin.flush()
                reply = model.stdout.readline()
                if not reply:
                    raise RuntimeError(f"Model worker exited, status {model.poll()}")
                return json.loads(reply)

            def run(e):
                from eval.physics import Evaluation

                scene = Evaluation(e, args.task, args.output)
                try:
                    with (args.output / "decisions.jsonl").open("w", encoding="utf8") as log:
                        return rollout(args.task, scene, generate, log, args.max_steps)
                finally:
                    scene.cameras.close()

            try:
                result = selected_episode(app, args.task, args.output, policy=run, slot=args.slot, reserve=args.reserve)
            finally:
                model.stdin.close()
        (args.output / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
    except Exception as exc:
        (args.output / "result.json").write_text(json.dumps(dict(passed=False, reason=str(exc)), indent=2))
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
