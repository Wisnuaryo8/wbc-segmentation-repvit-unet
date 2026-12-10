"""Train, evaluate and run the U-Net + RepViT white blood cell segmentation model."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import NORMALIZATION, find_pairs, load_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wbcseg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/repvit_m1_5_320.yaml", help="YAML config (default: %(default)s)")
        p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set train.epochs=5 (repeatable)")

    p_train = sub.add_parser("train", help="train, keep the best model, score it on the test split")
    common(p_train)

    p_eval = sub.add_parser("evaluate", help="score a checkpoint on labelled images")
    common(p_eval)
    p_eval.add_argument("--checkpoint", required=True, help="weights file (.pth)")
    source = p_eval.add_mutually_exclusive_group(required=True)
    source.add_argument("--split-file", help="splits/test.txt written by `wbcseg train`")
    source.add_argument("--image-dir", help="folder of images; masks come from --mask-dir")
    p_eval.add_argument("--mask-dir", help="folder of masks named <image name><mask_suffix>")
    p_eval.add_argument("--output-dir", default="outputs/evaluation")
    p_eval.add_argument("--normalization", choices=list(NORMALIZATION),
                        help="default: data.normalization from the config")
    p_eval.add_argument("--batch-size", type=int)
    p_eval.add_argument("--samples", type=int, default=5, help="random examples in predictions.png")
    p_eval.add_argument("--indices", type=int, nargs="+", help="show these dataset indices instead")
    p_eval.add_argument("--seed", type=int, default=0)

    p_pred = sub.add_parser("predict", help="segment a folder of images without masks")
    common(p_pred)
    p_pred.add_argument("--checkpoint", required=True)
    p_pred.add_argument("--input-dir", required=True)
    p_pred.add_argument("--output-dir", default="outputs/predictions")
    p_pred.add_argument("--normalization", choices=list(NORMALIZATION))

    args = parser.parse_args(argv)
    try:
        run(args, parser)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"wbcseg: error: {error}\n")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    config = load_config(args.config, args.overrides)

    if args.command == "train":
        from .train import train

        train(config)
    elif args.command == "evaluate":
        from .evaluate import evaluate_pairs

        if args.split_file:
            pairs = load_split(args.split_file)
        else:
            if not args.mask_dir:
                parser.error("--image-dir needs --mask-dir")
            pairs, missing = find_pairs(args.image_dir, args.mask_dir, config["data"].get("mask_suffix", "_mask.png"))
            if missing:
                print(f"Warning: {len(missing)} images have no mask and are skipped")
        if not pairs:
            parser.error("no image/mask pairs found")
        evaluate_pairs(config, Path(args.checkpoint), pairs, args.output_dir, args.normalization,
                       args.batch_size, args.samples, args.indices, args.seed)
    elif args.command == "predict":
        from .predict import predict_folder

        predict_folder(config, args.checkpoint, args.input_dir, args.output_dir, args.normalization)


if __name__ == "__main__":
    main()
