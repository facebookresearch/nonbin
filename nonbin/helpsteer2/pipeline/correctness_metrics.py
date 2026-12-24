#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Point-estimate correctness metrics for HelpSteer2 LLM-judge ratings.

This script complements `helpsteer2.pipeline.calibration` (which measures
confidence calibration via Kuiper metrics and plots of cumulative differences).
This module compares the predicted rating against the human ground-truth,
using three metrics per axis-combo group:

* **rmse** — root-mean-square error, "sqrt(mean((rating - truth)**2))".
* **exact_match_accuracy** — fraction of rows where the predicted rating is
  equal to the ground-truth rating.
* **off_by_one_accuracy** — fraction of rows where the predicted rating is
  within 1 point of the ground-truth rating ("|rating - truth| <= 1"),
  including the exact matches.

Groups mirror calibration's five axes —
(model, template, divergence, confidence_scale, criterion) — plus an extra
pooled "criterion='overall'" per combo
(model, template, divergence, confidence_scale). The script writes out results
to ``helpsteer2/runs/<experiment>/correctness_metrics.json``.

Usage::

```
    python helpsteer2/pipeline/correctness_metrics.py \
        --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
```

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_THIS_DIR: Path = Path(__file__).resolve().parent
ANCHOR: Path = _THIS_DIR.parent.parent

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(ANCHOR) not in sys.path:
    sys.path.insert(0, str(ANCHOR))

# Re-use calibration's row loaders and audit.
from calibration import (  # noqa: E402
    _audit_against_manifest,
    _build_pooled_groups,
    _load_grouped_rows,
    _load_truth_index,
)
from common.inputs import load_manifest, resolve_inputs  # noqa: E402
from common.launchers import extract_model_names  # noqa: E402
from common.paths import run_dir as run_dir_for  # noqa: E402
from common.yamls import load_yaml  # noqa: E402

logger = logging.getLogger(__name__)

# Off-by-one tolerance, in rating points (ratings are integers from 0 to 4; see
# parse_results.RATING_VALUES).
OFF_BY_ONE_TOLERANCE: float = 1.0
_EPS: float = 1e-9


@dataclass
class CorrectnessResult:
    """
    Point-estimate correctness metrics for one axis-combo group.

    Attributes
    ----------
    model : str
        name of the model
    template : str
        file name of the prompt template without the file type suffix (.md)
    divergence : str
        name of the divergence or distance function defining confidence
    confidence_scale : str
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex",
        "verbose", or "overall")
    n_rows : int
        number of rows considered
    rmse : float
        root-mean-square error
    exact_match_accuracy : float
        accuracy for being exactly correct
    off_by_one_accuracy : float
        accuracy for being within 1 point of exactly correct (inclusive of
        being exactly correct)
    """

    model: str
    template: str
    divergence: str
    confidence_scale: str
    criterion: str
    n_rows: int
    rmse: float
    exact_match_accuracy: float
    off_by_one_accuracy: float


def compute_metrics(
    ratings: np.ndarray,
    truths: np.ndarray,
) -> tuple[float, float, float]:
    """
    Compute root-mean-square error, exact-match accuracy, off-by-one accuracy.

    Parameters
    ----------
    ratings : ndarray
        integers from 0 to 4 to assess for accuracy
    truths : ndarray
        integers from 0 to 4 viewed as the exactly correct ratings

    Returns
    -------
    float
        root-mean-square error
    float
        exact-match accuracy
    float
        off-by-one accuracy
    """
    if ratings.shape != truths.shape:
        raise ValueError(
            "The shapes of ratings and ground-truths differ: "
            f"{ratings.shape} vs. {truths.shape}."
        )
    if ratings.size == 0:
        raise ValueError("There are no ratings to assess.")
    diff = ratings - truths
    rmse = float(np.sqrt(np.mean(diff**2)))
    exact = float(np.mean(np.abs(diff) < _EPS))
    off_by_one = float(np.mean(np.abs(diff) <= OFF_BY_ONE_TOLERANCE + _EPS))
    return rmse, exact, off_by_one


def _result_for_group(
    rows: list[dict],
    truth_by_id: dict[str, float],
    *,
    model: str,
    template: str,
    divergence: str,
    confidence_scale: str,
    criterion: str,
) -> CorrectnessResult:
    """
    Build a CorrectnessResult object for one group of parsed rows.

    Parameters
    ----------
    rows : list of dict
        parsed rows
    truth_by_id : dict
        dictionary keyed by IDs of the rows, with the value for each row ID
        being the corresponding ground-truth rating
    model : str
        name of the model
    template : str
        file name of the prompt template without the file type suffix (.md)
    divergence : str
        name of the divergence or distance function defining confidence
    confidence_scale : str
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex",
        "verbose", or "overall", where the latter refers to pooling over the
        original criteria)

    Returns
    -------
    CorrectnessResult
        results for the input ``rows``
    """
    ratings: list[float] = []
    truths: list[float] = []
    for row in rows:
        rid = row.get("id")
        if rid not in truth_by_id:
            raise KeyError(
                f"Parsed row with ID = {rid!r} has no matching ground-truth "
                "entry in the materialized inputs (stale materialization?).",
            )
        ratings.append(float(row["rating"]))
        truths.append(float(truth_by_id[rid]))
    rmse, exact, off_by_one = compute_metrics(
        np.asarray(ratings, dtype=float),
        np.asarray(truths, dtype=float),
    )
    return CorrectnessResult(
        model=model,
        template=template,
        divergence=divergence,
        confidence_scale=confidence_scale,
        criterion=criterion,
        n_rows=len(rows),
        rmse=rmse,
        exact_match_accuracy=exact,
        off_by_one_accuracy=off_by_one,
    )


def run_correctness(
    grouped: dict[tuple, list[dict]],
    truth_by_id: dict[str, float],
) -> list[CorrectnessResult]:
    """
    Compute metrics for each axis-combo plus a pooled "overall" criterion.

    Parameters
    ----------
    grouped : dict
        dictionary keyed by (model name, template name, divergence name,
        name of the range of possible confidence levels, criterion) whose
        entries are parsed rows
    truth_by_id : dict
        dictionary keyed by IDs of the rows, with the value for each row ID
        being the corresponding ground-truth rating

    Returns
    -------
    list of CorrectnessResults
        list of the results computed
    """
    results: list[CorrectnessResult] = []

    # Calculate results for each criterion.
    for key, rows in sorted(grouped.items()):
        model, template, divergence, conf, criterion = key
        results.append(
            _result_for_group(
                rows,
                truth_by_id,
                model=model,
                template=template,
                divergence=divergence,
                confidence_scale=conf,
                criterion=criterion,
            )
        )

    # Calculate results pooled over all criteria.
    pooled = _build_pooled_groups(grouped)
    for pool_key, by_criterion in sorted(pooled.items()):
        model, template, divergence, conf = pool_key
        pooled_rows: list[dict] = []
        for c in sorted(by_criterion):
            pooled_rows.extend(by_criterion[c])
        results.append(
            _result_for_group(
                pooled_rows,
                truth_by_id,
                model=model,
                template=template,
                divergence=divergence,
                confidence_scale=conf,
                criterion="overall",
            )
        )
    return results


def correctness_run(config_path: Path, allow_partial: bool = False) -> int:
    """
    Calculate correctness metrics for the experiment with YAML at config_path.

    Parameters
    ----------
    config_path : Path
        path to the experiment's YAML file
    allow_partial : bool, optional
        True if the metrics should consider only the existing results when they
        fail the audit for completeness; False if the metrics must pertain to
        results that pass the audit for completeness, so that this function
        will return an error if the existing results are incomplete (defaults
        to False)

    Returns
    -------
    int
        0 upon success (non-zero upon failure due to errors)
    """
    cfg = load_yaml(config_path)
    models = extract_model_names(cfg)

    run_dir = run_dir_for(cfg)
    raw_dir = run_dir / "raw"

    input_files = resolve_inputs(cfg)
    combo_stems = [p.stem for p in input_files]
    manifest = load_manifest(cfg)
    runtime_max = int(cfg.get("max_examples", -1))

    ok, audit_lines = _audit_against_manifest(
        raw_dir,
        manifest,
        models,
        combo_stems,
        runtime_max,
    )
    print("\n" + "\n".join(audit_lines))
    if not ok and not allow_partial:
        print(
            "\nResults failed the audit. Run inference again to fill missing "
            "rows or pass --allow-partial to allow computation of metrics "
            "based on incomplete data.",
            file=sys.stderr,
        )
        return 1
    if not ok:
        print(
            "\nResults failed the audit, but --allow-partial is set to allow "
            "further processing.",
            file=sys.stderr,
        )

    grouped = _load_grouped_rows(
        raw_dir,
        models,
        combo_stems=combo_stems,
        manifest=manifest,
        max_examples=runtime_max,
    )
    if not grouped:
        logger.error("There are no usable raw rows in %s.", raw_dir)
        return 1

    truth_by_id = _load_truth_index(input_files)
    results = run_correctness(grouped, truth_by_id)

    out_path = run_dir / "correctness_metrics.json"
    out_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "models": models,
                    "off_by_one_tolerance": OFF_BY_ONE_TOLERANCE,
                },
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Correctness summary ===")
    for r in results:
        print(
            f"  [{r.model} / {r.template}] {r.criterion}/{r.divergence}/"
            f"{r.confidence_scale}: n={r.n_rows}, rmse={r.rmse:.4f}, "
            f"exact={r.exact_match_accuracy:.4f}, "
            f"off_by_one={r.off_by_one_accuracy:.4f}"
        )
    print(f"\nFull results are available at {out_path}.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Experiment YAML.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Compute metrics even if the audit reports missing or "
        "unparseable rows.",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    sys.exit(correctness_run(args.config, allow_partial=args.allow_partial))


if __name__ == "__main__":
    main()
