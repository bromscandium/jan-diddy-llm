import argparse

from shared.configs import train_env

train_env.apply()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sft", "orpo", "kto"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", nargs="?", const="auto", default="")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--export-gguf", action="store_true")
    args = ap.parse_args()

    merge = not args.no_merge and not args.smoke

    if args.stage == "sft":
        from training.sft.train_qlora import train

        train(
            resume=args.resume,
            merge=merge,
            export_gguf=args.export_gguf,
            max_samples=3000 if args.smoke else None,
        )
    elif args.stage == "orpo":
        from training.preference.train_orpo import train

        train(resume=args.resume, merge=merge)
    else:
        from training.preference.train_kto import train

        train(resume=args.resume, merge=merge)


if __name__ == "__main__":
    main()
