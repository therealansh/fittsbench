"""`make llm`: the only script that spends money.

Expands the run matrix from the frozen anchor splits and executes every cell
that does not already have a record in runs/. Existing records are skipped, so
an interrupted run resumes rather than duplicating work.

Model strings are routed by shape: a slug containing "/" goes to OpenRouter,
"claude*" to the Anthropic API, and anything else to OpenAI. Requested
OpenRouter slugs are checked against the live catalogue before the first paid
call.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request

from fittsbench._types import GateFailure
from fittsbench.bench import (
    RUNS_ROOT, REPEATS, check_credentials, execute, expand, expand_rq3, retry_failed,
)
from fittsbench.llm import OpenRouterProvider, credential_var, get_provider
from fittsbench.loaders import all_conditions, survey
from fittsbench.protocol import load_manifest
from fittsbench.splits import load_splits

CATALOGUE = f"{OpenRouterProvider.BASE_URL}/models"


def openrouter_catalogue() -> set[str]:
    """Every model slug OpenRouter currently serves. Empty set if unreachable."""
    try:
        with urllib.request.urlopen(CATALOGUE, timeout=30) as resp:
            payload = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return set()
    return {m["id"] for m in payload.get("data", []) if "id" in m}


def check_slugs(models: list[str]) -> list[str]:
    """Requested OpenRouter slugs that the catalogue does not list."""
    wanted = [m for m in models if "/" in m]
    if not wanted:
        return []
    known = openrouter_catalogue()
    if not known:
        print("could not reach the OpenRouter catalogue; skipping the slug check")
        return []
    return [m for m in wanted if m not in known]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["mackenzie"],
                        help="datasets to benchmark; each must have human times")
    parser.add_argument("--models", nargs="+", default=[],
                        help="model strings. OpenRouter slugs contain a '/', "
                             "e.g. anthropic/claude-sonnet-4.5")
    parser.add_argument("--tasks", nargs="+", default=["time"], choices=["time", "error"])
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--anchors", nargs="+", type=int, default=None,
                        help="which k levels to run; default is every level in "
                             "the frozen split plus zero-shot")
    parser.add_argument("--max-tokens", type=int, default=8192,
                        help="reasoning models spend output tokens before the "
                             "answer, so this is above the library default")
    parser.add_argument("--workers", type=int, default=8,
                        help="concurrent calls; cells are independent so this is "
                             "safe, but respect your rate limits")
    parser.add_argument("--pin-provider", nargs="+", default=None, metavar="PROVIDER",
                        help="restrict OpenRouter to these upstreams and disable "
                             "fallbacks, so repeated calls are comparable")
    parser.add_argument("--list-models", metavar="SUBSTRING", nargs="?", const="",
                        help="print matching OpenRouter slugs and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="expand the matrix and print it without calling anyone")
    parser.add_argument("--retry-failed", action="store_true",
                        help="append a new attempt only for unfinished current-protocol cells")
    parser.add_argument("--rq3", action="store_true",
                        help="run the three PDD representations; requires exactly one model")
    parser.add_argument("--offgrid", action="store_true",
                        help="run the optional fit-proxy stress set (never human MAE)")
    args = parser.parse_args()

    if args.list_models is not None:
        slugs = sorted(s for s in openrouter_catalogue() if args.list_models in s)
        if not slugs:
            print("no matching slugs (or the catalogue was unreachable)")
            return 1
        print("\n".join(slugs))
        return 0

    if not args.models:
        parser.error(
            "no --models given. Slugs are not guessed, because a wrong one would "
            "either fail mid-matrix or silently benchmark the wrong model. "
            "Run with --list-models to see what OpenRouter serves."
        )

    manifest = load_manifest(required=not args.dry_run)
    if manifest:
        if args.rq3 and args.models != [manifest["vision_model"]]:
            parser.error(f"RQ3 model is frozen as {manifest['vision_model']!r}")
        if not args.rq3 and "error" in args.tasks and args.models != [manifest["error_model"]]:
            parser.error(f"error-task model is frozen as {manifest['error_model']!r}")
        unknown_models = set(args.models) - set(manifest["core_models"])
        if unknown_models:
            parser.error(f"models are not in the frozen core protocol: {sorted(unknown_models)}")

    if args.rq3 and args.offgrid:
        parser.error("--rq3 and --offgrid are separate experiment modes")
    if args.offgrid and args.tasks != ["time"]:
        parser.error("--offgrid supports only the time task")

    with_times, reasons = survey()
    for reason in sorted(reasons.values()):
        print(f"unavailable: {reason}")
    missing_datasets = [] if args.offgrid else [d for d in args.datasets if d not in with_times]
    if missing_datasets:
        print(f"\n{missing_datasets} have no human times, so predictions cannot be scored.")
        return 1

    try:
        splits = load_splits()
    except GateFailure as exc:
        print(exc)
        return 1

    conds = all_conditions()
    specs = []
    if args.offgrid:
        from fittsbench.offgrid import all_conditions as load_offgrid, expand_specs

        conds = load_offgrid()
        missing = set(args.datasets) - set(conds)
        if missing:
            parser.error(f"no frozen off-grid set for {sorted(missing)}")
        conds = {name: conds[name] for name in args.datasets}
        specs = [s for s in expand_specs(args.models, args.repeats) if s.dataset in conds]
    elif args.rq3:
        if args.datasets != ["pdd"] or len(args.models) != 1 or args.tasks != ["time"]:
            parser.error("--rq3 requires --datasets pdd, exactly one --models value, and task time")
        from fittsbench.rendering import render_pdd_conditions

        images = render_pdd_conditions(with_times["pdd"])
        specs = expand_rq3(conditions=with_times["pdd"], model=args.models[0],
                           image_paths=images, repeats=args.repeats)
    else:
        for dataset in args.datasets:
            anchors = {int(k): v for k, v in splits["datasets"][dataset]["anchors"].items()}
            anchors[0] = []
            if args.anchors is not None:
                anchors = {k: v for k, v in anchors.items() if k in args.anchors}
            specs += expand(
                dataset=dataset,
                conditions=with_times[dataset],
                anchors_by_k=anchors,
                split_seed=splits["seed"],
                models=args.models,
                tasks=tuple(args.tasks),
                repeats=args.repeats,
            )

    if args.retry_failed:
        specs = retry_failed(specs)

    print(f"\n{len(specs)} run specs across {len(args.datasets)} dataset(s) "
          f"and {len(args.models)} model(s)")

    if args.dry_run:
        for s in specs:
            print(f"  {s.dataset:10} {s.model:34} {s.task:5} k={s.n_anchors} "
                  f"{s.prompt_version} {s.representation:18} r{s.repeat} "
                  f"scored={len(s.scored_cond_ids):2} {s.run_id}")
        print(f"\nCredentials each model needs: "
              f"{sorted({credential_var(m) for m in args.models})}")
        return 0

    unknown = check_slugs(args.models)
    if unknown:
        print(f"\nnot in the OpenRouter catalogue: {unknown}")
        print("Nothing was called. Fix the slugs, or use --list-models.")
        return 1

    missing = check_credentials(args.models)
    if missing:
        print(f"\nmissing credentials: {', '.join(missing)}")
        print("Set them and re-run. Nothing was called and nothing was charged.")
        return 1

    pin = None
    if args.pin_provider:
        pin = {"only": list(args.pin_provider), "allow_fallbacks": False}
        print(f"pinning OpenRouter to {args.pin_provider} with fallbacks disabled")
    elif any("/" in model for model in args.models):
        print(
            "note: OpenRouter routing is unpinned, so repeated calls to one slug "
            "may be served by different upstreams. The served model and the full "
            "response envelope are recorded, and `make figures` reports routing "
            "consistency per configuration. Use --pin-provider to constrain it."
        )

    def factory(model: str):
        # Pinning only means anything for an OpenRouter slug, and get_provider
        # rejects it for the direct APIs rather than ignoring it.
        return get_provider(model, pin=pin if "/" in model else None)

    written = execute(specs, conds, provider_factory=factory,
                      workers=args.workers, max_tokens=args.max_tokens)
    print(f"wrote {len(written)} new records to {RUNS_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
