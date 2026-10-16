"""Region entrypoint independent of the legacy single-flight CLI dependencies."""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Cold multi-flight region reconstruction')
    parser.add_argument('command', choices=['run', '_worker', 'status'])
    parser.add_argument('--mission', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--stop-after', choices=['preflight', 'selection', 'sparse', 'probe', 'refinement'])
    args = parser.parse_args()
    if args.command == 'status':
        path = args.run / 'status.json'
        print(path.read_text() if path.exists() else 'No status manifest yet')
        return
    if args.mission is None:
        parser.error('--mission is required for run')
    if args.command == 'run':
        from .runtime import launch
        root = Path(__file__).resolve().parents[3]
        launch(root, args.mission, args.run, resume=args.resume, smoke=args.smoke,
               stop_after=args.stop_after, detach=args.detach)
    else:
        from .runner import execute
        execute(args.mission, args.run, resume=args.resume, smoke=args.smoke, stop_after=args.stop_after)


if __name__ == '__main__':
    main()
