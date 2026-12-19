"""ClipForge CLI.

Usage:
    python -m clipforge doctor [--deep]
    python -m clipforge fetch [<vod_id>] [--full]
    python -m clipforge score|transcribe|select|render|verify|finalize <vod_id>
    python -m clipforge review <vod_id>
    python -m clipforge approve|reject <vod_id> <clip numbers...>
    python -m clipforge all [<vod_id>] [--full] [--open]
    python -m clipforge cleanup <vod_id> [--yes]
"""
from __future__ import annotations

import argparse
import sys

from .doctor import main as doctor_main
from .fetch import main as fetch_main
from .score import main as score_main
from .transcribe import main as transcribe_main
from .select import main as select_main
from .render import main as render_main
from .captions import main as captions_main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="clipforge", description="ClipForge pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    doc = sub.add_parser("doctor", help="environment and GPU check")
    doc.add_argument("--deep", action="store_true", help="also run the CUDA transcription smoke test")

    fetch_p = sub.add_parser("fetch", help="M1 fetch stage")
    fetch_p.add_argument("vod_id", nargs="?", help="VOD id (default: latest archive for streamer)")

    calibrate_p = sub.add_parser("calibrate", help="M1 calibration frames")
    calibrate_p.add_argument("vod_id", help="VOD id to calibrate")

    score_p = sub.add_parser("score", help="M2 score stage")
    score_p.add_argument("vod_id", help="VOD id to process")
    score_p.add_argument("--shift", type=float, default=8.0, help="chat time-shift seconds")
    score_p.add_argument("--plot", action="store_true", help="save signals.png plot")

    transcribe_p = sub.add_parser("transcribe", help="M3 transcribe stage")
    transcribe_p.add_argument("vod_id", help="VOD id to process")

    select_p = sub.add_parser("select", help="M4 select stage")
    select_p.add_argument("vod_id", help="VOD id to process")
    select_p.add_argument("--clips", type=int, nargs="+", help="redo only these clip numbers")

    render_p = sub.add_parser("render", help="M5 render stage")
    render_p.add_argument("vod_id", help="VOD id to process")

    captions_p = sub.add_parser("captions", help="M6 captions stage")
    captions_p.add_argument("vod_id", help="VOD id")
    captions_p.add_argument("clip_index", type=int, help="Clip index (1-based)")
    captions_p.add_argument("start", type=float, help="Clip start (vod-relative seconds)")
    captions_p.add_argument("end", type=float, help="Clip end (vod-relative seconds)")
    captions_p.add_argument("hook", help="Hook text")
    captions_p.add_argument("--hook-seconds", type=float, default=2.5, help="Hook duration")

    for name, hlp in (("verify", "check final clips"), ("finalize", "loudness/true-peak on final clips")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("vod_id", help="VOD id")

    fetch_p.add_argument("--full", action="store_true", help="download the whole VOD")

    review_p = sub.add_parser("review", help="M8 review page")
    review_p.add_argument("vod_id", help="VOD id")

    for name in ("approve", "reject"):
        sp = sub.add_parser(name, help=f"{name} clips")
        sp.add_argument("vod_id", help="VOD id")
        sp.add_argument("clips", type=int, nargs="+", help="clip numbers")

    clean_p = sub.add_parser("cleanup", help="list (or move to trash/) a VOD's large source files")
    clean_p.add_argument("vod_id", help="VOD id")
    clean_p.add_argument("--yes", action="store_true", help="actually move the files")

    all_p = sub.add_parser("all", help="run the whole pipeline")
    all_p.add_argument("vod_id", nargs="?", help="default: newest finished VOD")
    all_p.add_argument("--full", action="store_true", help="process the whole VOD")
    all_p.add_argument("--open", action="store_true", help="open review.html when done")
    all_p.add_argument("--redo", help="run this stage and everything after it again")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        if getattr(args, "deep", False):
            from .doctor import deep_check

            for line in deep_check():
                print(line)
            return 0
        return doctor_main()

    if args.command == "fetch":
        return fetch_main(([args.vod_id] if args.vod_id else [])
                          + (["--full"] if args.full else []))

    if args.command == "calibrate":
        from .calibrate import main as calibrate_main
        return calibrate_main([args.vod_id])

    if args.command == "score":
        return score_main(
            [args.vod_id, "--shift", str(args.shift)]
            + (["--plot"] if args.plot else [])
        )

    if args.command == "transcribe":
        return transcribe_main([args.vod_id])

    if args.command == "select":
        return select_main([args.vod_id] + (["--clips", *map(str, args.clips)] if args.clips else []))

    if args.command == "render":
        return render_main([args.vod_id])

    if args.command == "verify":
        from .verify import main as verify_main
        return verify_main([args.vod_id])

    if args.command == "finalize":
        from .finalize import main as finalize_main
        return finalize_main([args.vod_id])

    if args.command == "review":
        from .review import main as review_main
        return review_main([args.vod_id])

    if args.command in ("approve", "reject"):
        from .review import move
        return move(args.vod_id, args.clips,
                    {"approve": "approved", "reject": "rejected"}[args.command])

    if args.command == "cleanup":
        from .cleanup import cleanup
        return cleanup(args.vod_id, args.yes)

    from .pipeline import main as all_main
    return all_main(([args.vod_id] if args.vod_id else [])
                    + (["--full"] if args.full else [])
                    + (["--open"] if args.open else [])
                    + (["--redo", args.redo] if args.redo else []))


if __name__ == "__main__":
    sys.exit(main())
