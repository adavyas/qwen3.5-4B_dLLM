from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Sequence

from models.qwen3_5_dllm.conversion import convert_checkpoint


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="Qwen/Qwen3.5-4B-Base")
    parser.add_argument("--output", required=True)
    parser.add_argument("--block-size", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    metadata = convert_checkpoint(
        args.source,
        args.output,
        block_size=args.block_size,
    )
    print(json.dumps(asdict(metadata), indent=2))


if __name__ == "__main__":
    main()
