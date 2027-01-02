"""Command-line interface: ``CLG-SAM <command>`` (or ``python -m clg_sam <command>``).

clg-sam init my_case.yaml [--type u-loop|coaxial]   annotated input template
clg-sam check my_case.yaml                          validate, print the case summary
clg-sam run my_case.yaml [--output DIR]             simulate, write output/my_case/my_case.h5
clg-sam plot output/my_case/my_case.h5 [--key]      figures from the saved results (no re-run)
clg-sam benchmark [options]                         Rust engine benchmark
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any, cast


def _init(args: argparse.Namespace) -> int:
    from .io import write_template

    try:
        template = write_template(args.file, args.type, overwrite=args.force)
    except (FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"wrote {template} ({args.type} template). Edit it, then run:\n"
        f"  clg-sam check {template}\n  clg-sam run {template}"
    )
    return 0


def _check(args: argparse.Namespace) -> int:
    from .io import InputError, load_case

    try:
        case = load_case(args.file)
    except (InputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(case.summary())
    from .geometry import build_network

    print("  network: " + build_network(case.config.well).summary())
    print("\ninput file is valid.")
    return 0


def _run(args: argparse.Namespace) -> int:
    from .io import InputError, load_case
    from .workflow import run_case

    try:
        case = load_case(args.file)
    except (InputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    from .fluid_dynamics import OperatingPointError

    try:
        res = run_case(case, output_dir=args.output, verbose=not args.quiet)
    except OperatingPointError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 2
    if res.report:
        print(f"report: {res.report}")
    return 0


def _stored_times(path: str) -> Any:
    """``output.times`` of the run that wrote the master file ("auto" if it holds none)."""
    import json

    import h5py

    with h5py.File(path, "r") as h5file:
        stored = h5file["input"].attrs.get("times") if "input" in h5file else None
    return json.loads(stored) if stored else "auto"


def _plot(args: argparse.Namespace) -> int:
    from .io import load_results
    from .viz import full_report

    try:
        results = load_results(args.file)
    except (OSError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = __import__("pathlib").Path(args.file).parent
    full_report(
        results,
        out,
        figures="key" if args.key else "all",
        times=_stored_times(args.file),
        figure_format=args.format,
        kernel_benchmark=False,
        write_data=False,
        report=False,
        verbose=not args.quiet,
    )
    print(f"figures: {out / 'figures'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run the chosen command.

    Args:
        argv: Arguments without the program name; by default ``sys.argv[1:]``.

    Returns:
        The exit code: 0 on success, 1 for invalid input, 2 for an infeasible operating point.
    """
    ap = argparse.ArgumentParser(
        prog="clg-sam", description="Closed-loop geothermal (AGS) wellbore simulator"
    )
    sub = ap.add_subparsers(dest="command", metavar="command")
    command = sub.add_parser("init", help="write an annotated input template")
    command.add_argument("file")
    command.add_argument("--type", choices=("u-loop", "coaxial"), default="u-loop")
    command.add_argument("--force", action="store_true", help="overwrite an existing file")
    command.set_defaults(fn=_init)
    command = sub.add_parser("check", help="validate an input file without running it")
    command.add_argument("file")
    command.set_defaults(fn=_check)
    command = sub.add_parser("run", help="run a case and write its outputs")
    command.add_argument("file")
    command.add_argument("--output", help="output directory (overrides [output] directory)")
    command.add_argument("-q", "--quiet", action="store_true")
    command.set_defaults(fn=_run)
    command = sub.add_parser("plot", help="draw figures from a saved .h5 result file")
    command.add_argument("file")
    choice = command.add_mutually_exclusive_group()
    choice.add_argument("--key", action="store_true", help="only the key figures (default: every figure)")
    # the default; still accepted, so that existing commands work
    choice.add_argument("--all", action="store_true", help=argparse.SUPPRESS)
    command.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    command.add_argument("-q", "--quiet", action="store_true")
    command.set_defaults(fn=_plot)
    sub.add_parser("benchmark", help="Rust engine benchmark (see --help)", add_help=False)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "benchmark":
        from .main import main as bench

        return bench(argv[1:])
    args = ap.parse_args(argv)
    if not getattr(args, "fn", None):
        ap.print_help()
        return 0
    fn = cast(Callable[[argparse.Namespace], int], args.fn)
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
