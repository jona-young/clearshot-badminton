"""Command-line entry point. Stages get wired in as they are built."""

import argparse

import clearshot


def main() -> None:
    parser = argparse.ArgumentParser(prog="clearshot")
    parser.add_argument("--version", action="version", version=clearshot.__version__)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("env", help="print torch / CUDA availability")
    args = parser.parse_args()

    if args.cmd == "env":
        try:
            import torch
        except ImportError:
            print("torch not installed: run `uv sync --extra cuda` (or --extra cpu)")
            return
        print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"device: {torch.cuda.get_device_name(0)}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
