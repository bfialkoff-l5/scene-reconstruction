"""Region entrypoint independent of the legacy single-flight CLI dependencies."""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    import sys

    # Forward `odm-v2` directly to region-odm-v2 runner before legacy argparse sees `--stop-after` etc.
    if len(sys.argv) >= 2 and sys.argv[1] == 'odm-v2':
        from .odm_v2.runner import main as odm_v2_main
        sys.argv = [sys.argv[0], *sys.argv[2:]]
        odm_v2_main()
        return

    parser = argparse.ArgumentParser(description='Cold multi-flight region reconstruction')
    parser.add_argument('command', choices=['run', '_worker', 'status', 'odm-v2'])
    parser.add_argument('--mission', type=Path)
    parser.add_argument('--run', type=Path, required=False)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--match-cache-run', type=Path,
                        help='Validate and reuse raw features/matches from a prior attempt; geometry is rebuilt')
    parser.add_argument('--stop-after', choices=['preflight', 'selection', 'prepare', 'sparse', 'fast-ortho', 'depth', 'probe', 'refinement'])
    # Forward remaining args to region-odm-v2 when command=odm-v2
    args, forward = parser.parse_known_args()

    if args.command == 'odm-v2':
        from .odm_v2.runner import main as odm_v2_main
        # Rebuild argv for the v2 argparse (site/workspace/images/...)
        import sys
        sys.argv = [sys.argv[0], *forward]
        odm_v2_main()
        return

    if args.run is None:
        parser.error('--run is required for run/status/_worker')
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
               stop_after=args.stop_after, detach=args.detach, match_cache_run=args.match_cache_run)
    else:
        from .runner import execute
        execute(args.mission, args.run, resume=args.resume, smoke=args.smoke, stop_after=args.stop_after,
                match_cache_run=args.match_cache_run)


if __name__ == '__main__':
    main()
