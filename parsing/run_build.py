"""Merge datasets/clean/*.jsonl into datasets/finetune/train.jsonl (+ val.jsonl).

Usage: poetry run python -m parsing.run_build
"""

from parsing.build_finetune import build


def main() -> None:
    build()


if __name__ == "__main__":
    main()
