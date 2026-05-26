# src/train/wandb_entry.py

import sys
import subprocess


def main():
    # wandb agent가 넘겨준 override 인자들
    overrides = sys.argv[1:]

    # wandb는 "--key=value" 형태로 넘기는데
    # hydra는 "key=value" 형태를 받는다.
    cleaned = []
    for arg in overrides:
        if arg.startswith("--"):
            cleaned.append(arg[2:])
        else:
            cleaned.append(arg)

    cmd = [
        sys.executable,
        "-m",
        "src.train.train",
    ] + cleaned

    print("[wandb_entry] exec:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
