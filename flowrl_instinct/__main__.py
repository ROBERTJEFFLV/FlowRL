"""Compile a demo plan from stdin. Other modes require a trusted local host."""

import argparse
import json
import sys

from .recipe import PRESETS, RecipeError, compile_recipe, seed_recipe
from .runtime import RunError, run_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("plan", "validate", "preview", "train"), default="plan"
    )
    parser.add_argument("--preset", choices=PRESETS, default="V0")
    parser.add_argument(
        "--stdin", action="store_true", help="Read at most 32768 YAML characters"
    )
    parser.add_argument("--yaml", action="store_true", help="Print resolved YAML only")
    args = parser.parse_args()
    try:
        result = compile_recipe(
            seed_recipe(args.preset, sys.stdin.read(32769) if args.stdin else "")
        )
        result = run_plan(result, args.mode)
    except RunError as error:
        print(json.dumps(error.report, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None
    except RecipeError as error:
        parser.error(str(error))
    print(
        result["yaml"]
        if args.yaml
        else json.dumps(result, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
