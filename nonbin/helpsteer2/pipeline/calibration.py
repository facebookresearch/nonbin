#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This script reads the rows from inference, as saved to raw JSONL files at
``helpsteer2/runs/<experiment>/raw/<safe_model_name>/<combo_stem>.jsonl``
(where each row includes the ``rating``, ``confidence``, and ``confidence_raw``
fields from parsing the results of inference), groups the rows by the five axes
(model, template, divergence, confidence_scale, criterion), calculates Kuiper
metrics for each combination, plots the cumulative differences from perfect
calibration for each combination, and writes out one summary file per
confidence scale to
``helpsteer2/runs/<experiment>/results_<confidence_scale>.json``. PDF files
with the plots of cumulative differences from perfect calibration get saved to
``helpsteer2/runs/<experiment>/figures/<confidence_scale>/<safe_model>/``.

In addition to the per-criterion results, the script calculates an extra
``criterion="overall"`` (criterion-pooled) ``CalibrationResult`` for each
(model, template, divergence, confidence_scale, weighting) whose input rows are
the concatenation of the per-criterion row lists for that tuple.

Ground-truth human ratings come from the materialized row's ``truth`` field
(which ``helpsteer2/pipeline/make_dataset.py`` has stored), so the measurement
of calibration runs fully offline, avoiding the need to download data again
from HuggingFace.

The script audits the results of inference and parsing for completeness
(similar to the audits of ``parse_results.py``) and refuses to analyze
calibration if anything is missing or unparseable, unless the command-line
option ``--allow-partial`` is set.

Usage::

```
    python helpsteer2/pipeline/calibration.py \
        --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
```

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_THIS_DIR: Path = Path(__file__).resolve().parent
ANCHOR: Path = _THIS_DIR.parent.parent
WORKSPACE_ROOT: Path = _THIS_DIR.parent
DIVERGENCES_DIR: Path = WORKSPACE_ROOT / "prompts" / "divergences"

# Make needed modules importable when run as a script.
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(ANCHOR / "third_party"))
if str(ANCHOR) not in sys.path:
    sys.path.insert(0, str(ANCHOR))

import dists  # noqa: E402
from common.inputs import load_manifest, resolve_inputs  # noqa: E402
from common.launchers import extract_model_names, safe_model_name  # noqa: E402
from common.paths import run_dir as run_dir_for  # noqa: E402
from common.yamls import load_yaml  # noqa: E402
from paired_weighted import cumulative  # noqa: E402

logger = logging.getLogger(__name__)

# HelpSteer2 ratings are integers in [0, 4]; normalizing by the following
# maximum value ensures that downstream divergences are in the range 0 to 1.
MAX_RATING: int = 4

_NORMALIZE_FUNCS: dict[str, callable] = {
    "absval": np.abs,
    "square": lambda x: x**2,
}

AFFINE_EPS: float = 0.000001

# prevalence_low and prevalence_high in the following weighting functions
# implement Section 2.3, "Re-weighting when prevalence is low", of the paper,
# "Measuring the calibration of non-binary ratings." Namely, defining P to be
# the prevalence of low similarities (P is 1 - the average of the similarity T)
#   * ``prevalence_low`` weights by ``(1 - T) + T * P`` — downweights
#     high similarities when low similarities are under-represented (the latter
#     under-representation occurs when P is close to 0).
#   * ``prevalence_high`` weights by ``T + (1 - T) * (1 - P)`` — downweights
#     low similarities when high similarities are under-represented (the latter
#     under-representation occurs when P is close to 1).
_WEIGHTING_FUNCS: dict[str, callable] = {
    "uniform": lambda conf, resp: np.ones_like(np.asarray(conf, dtype=float)),
    "linear": lambda conf, resp: np.asarray(conf, dtype=float),
    "affine": lambda conf, resp: np.asarray(conf, dtype=float) + AFFINE_EPS,
    "prevalence_low": (
        lambda conf, resp: (
            (1.0 - np.asarray(resp, dtype=float))
            + np.asarray(resp, dtype=float)
            * float(np.average(1.0 - np.asarray(resp, dtype=float)))
        )
    ),
    "prevalence_high": (
        lambda conf, resp: (
            np.asarray(resp, dtype=float)
            + (1.0 - np.asarray(resp, dtype=float))
            * (1.0 - float(np.average(1.0 - np.asarray(resp, dtype=float))))
        )
    ),
}

DEFAULT_WEIGHTINGS: tuple[str, ...] = (
    "uniform",
    "linear",
    "affine",
    "prevalence_low",
    "prevalence_high",
)


@dataclass
class CalibrationResult:
    """
    Stores stats from measuring calibration, for one setting across the axes.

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
    kuiper : float
        Kuiper metric
    kolmogorov_smirnov : float
        Kolmogorov-Smirnov metric
    scale : float
        normalization factor for the Kuiper and Kolmogorov-Smirnov metrics
    p_kuiper : float
        P-value associated with the Kuiper metric following normalization
    p_kolmogorov_smirnov : float
        P-value for the Kolmogorov-Smirnov metric following normalization
    pdf_filename : str
        path to the file containing plots of cumulative differences
    n_rows : int
        number of rows processed to obtain the metrics and plots
    weighting : str
        name of the scheme for weighting
    prevalence : float or None
        prevalence of low similarities when not None
    """

    model: str
    template: str
    divergence: str
    confidence_scale: str
    criterion: str
    kuiper: float
    kolmogorov_smirnov: float
    scale: float
    p_kuiper: float
    p_kolmogorov_smirnov: float
    pdf_filename: str
    n_rows: int
    weighting: str
    prevalence: float | None = None


def _resolve_divergence_func(divergence_name: str) -> callable:
    """
    Get from a YAML the normalization func for the divergence part of a prompt.

    Parameters
    ----------
    divergence_name : str
        stem of a YAML filename that specifies, inter alia, part of the prompt

    Returns
    -------
    callable
        function implementing the calculation of the normalization function for
        the associated divergence function
    """
    spec = load_yaml(DIVERGENCES_DIR / f"{divergence_name}.yaml")
    func_name = spec.get("normalize_func", "absval")
    if func_name not in _NORMALIZE_FUNCS:
        raise ValueError(
            f"normalize_func takes an unsupported value, {func_name!r}, in "
            f"helpsteer2/prompts/divergences/{divergence_name}.yaml; "
            f"the supported options are {list(_NORMALIZE_FUNCS)}."
        )
    return _NORMALIZE_FUNCS[func_name]


def _expected_ids_for(
    manifest: dict,
    combo_stem: str,
    max_examples: int,
) -> list[str]:
    """
    Truncate the list of IDs to process for a given combination of axis values.

    Parameters
    ----------
    manifest : dict
        dictionary with an entry for "combos" that has an entry for the input
        ``combo_stem`` that itself has an entry for "ids"
    combo_stem : str
        values for all axes converted into a string that is a key for the entry
        for "combos" in ``manifest``
    max_examples : int
        set to the maximum number of entries to process or to -1 if processing
        all entries is the plan

    Returns
    -------
    list of str
        list of IDs for the specified ``combo_stem``, truncated to the first
        ``max_examples`` examples (or not truncated if max_examples = -1)
    """
    ids = manifest["combos"][combo_stem]["ids"]
    if max_examples >= 1:
        return list(ids[:max_examples])
    return list(ids)


def _audit_against_manifest(
    raw_dir: Path,
    manifest: dict,
    models: list[str],
    combo_stems: list[str],
    max_examples: int,
) -> tuple[bool, list[str]]:
    """
    Audit raw JSONLs against the manifest for the listed combinations of axes.

    This function is similar to parse_results._audit.

    Parameters
    ----------
    raw_dir : Path
        path to a directory of JSONL files to audit
    manifest : dict
        dictionary with an entry for "combos" that has an entry for each string
        in the input list, ``combo_stems``, such that each entry is a dict that
        has an entry for "ids" of IDs for rows
    models : list of str
        names of models to consider
    combo_stems : list of str
        list of names of combinations of axes to consider
    max_examples : int
        set to the maximum number of entries to process or to -1 if processing
        all entries is the plan

    Returns
    -------
    bool
        True if every pair (model, combo_stem) has a complete raw JSONL file
        with rows that have entries for ``rating`` and ``confidence``; False
        otherwise
    list of str
        lines in a human-readable report on the audit
    """
    ok = True
    lines: list[str] = ["=== Calibration completeness audit ==="]

    # Report how many combinations are getting audited.
    all_combos = list(manifest["combos"].keys())
    if len(combo_stems) < len(all_combos):
        skipped = len(all_combos) - len(combo_stems)
        lines.append(
            f"Calibration: running subset ({len(combo_stems)} of "
            f"{len(all_combos)} combos), skipping the other {skipped}...",
        )

    # Consider all specified models.
    for model in models:
        safe = safe_model_name(model)
        for stem in combo_stems:
            if stem not in manifest["combos"]:
                ok = False
                lines.append(
                    f"[{model} / {stem}] is not in manifest.",
                )
                continue
            expected_ids: set[str] = set(
                _expected_ids_for(manifest, stem, max_examples),
            )
            n_expected = len(expected_ids)
            raw_path = raw_dir / safe / f"{stem}.jsonl"

            if not raw_path.exists():
                ok = False
                lines.append(
                    f"[{model} / {stem}] is missing a raw file: {raw_path} "
                    f"(expected {n_expected} IDs of rows in there)."
                )
                continue

            # A run resumed via ``submit.py --resume`` appends retried rows to
            # the raw file, leaving the earlier failed rows for the same ID in
            # place, so an ID is unparseable only if none of its rows parsed.
            present_ids: set[str] = set()
            parsed_ids: set[str] = set()
            # Iterate the file line-by-line rather than using splitlines()
            # so that embedded Unicode line separators (e.g. U+2028) inside
            # JSON string values do not falsely split a single JSON record
            # into multiple lines.
            with raw_path.open(encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rid = row.get("id")
                    if rid is not None and rid in expected_ids:
                        present_ids.add(rid)
                        if (
                            row.get("rating") is not None
                            and row.get("confidence") is not None
                        ):
                            parsed_ids.add(rid)
            unparseable = len(present_ids - parsed_ids)
            missing_ids = expected_ids - present_ids
            lines.append(
                f"[{model} / {stem}] {len(expected_ids)} expected, "
                f"{len(present_ids)} present, {unparseable} unparseable, "
                f"{len(missing_ids)} missing"
            )
            if missing_ids or unparseable:
                ok = False
    lines.append("=== End of the audit ===")
    return ok, lines


def _load_grouped_rows(
    raw_dir: Path,
    models: list[str],
    combo_stems: list[str],
    manifest: dict,
    max_examples: int,
) -> dict[tuple, list[dict]]:
    """
    Group rows by (model, template, divergence, confidence_scale, criterion).

    Parameters
    ----------
    raw_dir : Path
        path to the directory containing files ``<safe_model_name>/*.jsonl``
    models : list of str
        names of models to consider
    combo_stems : list of str
        list of filename stems for the combinations for each model separately
        of (template, divergence, confidence_scale, criterion)
    manifest : dict
        dictionary with an entry for "combos" that has an entry for each string
        in the input list, ``combo_stems``, such that each entry is a dict that
        has an entry for "ids" of IDs for rows
    max_examples : int
        set to the maximum number of entries to process or to -1 if processing
        all entries is the plan

    Returns
    -------
    dict
        dictionary keyed by the full combination (model_name, template_stem,
        divergence_name, confidence_scale, criterion) for which the values are
        rows (each row is a dict)
    """
    wanted_stems = set(combo_stems)
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    # expected_per_stem collects together the set of IDs for each combination,
    # when max_examples > 0.
    expected_per_stem: dict[str, set[str] | None] = {}
    for stem in wanted_stems:
        if max_examples >= 1 and stem in manifest["combos"]:
            expected_per_stem[stem] = set(
                _expected_ids_for(manifest, stem, max_examples),
            )
        else:
            expected_per_stem[stem] = None

    for model in models:
        safe_name = safe_model_name(model)
        model_dir = raw_dir / safe_name
        if not model_dir.exists():
            continue
        for raw_path in sorted(model_dir.glob("*.jsonl")):
            if raw_path.stem not in wanted_stems:
                continue
            allowed = expected_per_stem.get(raw_path.stem)
            with raw_path.open(encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    # Skip unparseable / failed rows; the audit reports them.
                    if (
                        row.get("rating") is None
                        or row.get("confidence") is None
                    ):
                        continue
                    if allowed is not None and row.get("id") not in allowed:
                        continue
                    key = (
                        model,
                        row["template"],
                        row["divergence"],
                        row["confidence_scale"],
                        row["criterion"],
                    )
                    grouped[key].append(row)
    return grouped


def _load_truth_index(input_files: list[Path]) -> dict[str, float]:
    """
    Map row IDs to ground-truth ratings from the materialized input files.

    Parameters
    ----------
    input_files : list of Path
        file paths to the materialized inputs

    Returns
    -------
    dict
        mapping from row IDs to ground-truth ratings
    """
    truth: dict[str, float] = {}
    for path in input_files:
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rid = row.get("id")
                if rid is None:
                    continue
                if "truth" not in row:
                    raise KeyError(
                        f"Materialized input {path} row ID={rid!r} lacks "
                        "a field, 'truth'. Delete the materialized directory "
                        "and re-run helpsteer2/pipeline/make_dataset.py.",
                    )
                truth[rid] = float(row["truth"])
    return truth


def analyze_calibration(
    rows: list[dict],
    truth_by_id: dict[str, float],
    model: str,
    template: str,
    divergence: str,
    confidence_scale: str,
    criterion: str,
    figures_dir: Path,
    weighting: str,
) -> CalibrationResult:
    """
    Measure calibration with cumulative stats for a single combination of axes.

    Parameters
    ----------
    rows : list of dict
        rows to process
    truth_by_id : dict
        mapping from row ID to ground-truth rating
    model : str
        name of the model to consider
    template : str
        file name of the prompt template without the file type suffix (.md)
    divergence : str
        name of the divergence or distance function defining confidence
    confidence_scale : str
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex",
        "verbose", or "overall")
    figures_dir : Path
        path to the directory for writing out plots of cumulative differences
        from perfect calibration
    weighting : str
        name of the weighting function — one of the keys in _WEIGHTING_FUNCS

    Returns
    -------
    CalibrationResult
        stats from measuring calibration, for one setting across all axes,
        (model, template, divergence, confidence_scale, criterion, weighting)
    """
    if weighting not in _WEIGHTING_FUNCS:
        raise ValueError(
            f"The specified weighting, {weighting!r}, "
            f"is not in the list of possibilities, {list(_WEIGHTING_FUNCS)}.",
        )
    div_func = _resolve_divergence_func(divergence)

    r_vals: list[float] = []
    s_vals: list[float] = []
    for row in rows:
        rid = row.get("id")
        if rid not in truth_by_id:
            raise KeyError(
                f"Parsed row ID={rid!r} has no matching ground-truth entry "
                "in the materialized inputs."
            )
        ground_truth = truth_by_id[rid]
        residual = (ground_truth - row["rating"]) / MAX_RATING
        r_vals.append(1.0 - float(div_func(residual)))
        # The row's ``confidence`` should have gotten normalized to [0, 1] by
        # ``parse_results.normalize_raw`` using the min and max from
        # ``helpsteer2/prompts/confidences/<confidence_scale>.yaml``.
        conf_value = float(row["confidence"])
        if not -1e-9 <= conf_value <= 1.0 + 1e-9:
            raise ValueError(
                f"Row ID={rid!r} has normalized confidence={conf_value!r}, "
                "which is outside [0, 1], where the normalization uses "
                f"confidence_scale={confidence_scale!r}."
            )
        s_vals.append(conf_value)

    if not r_vals:
        raise ValueError(
            f"There are no usable rows for ({model}, {template}, "
            f"{divergence}, {confidence_scale}, {criterion})."
        )

    perm = np.argsort(s_vals)
    r_sorted = np.array(r_vals)[perm]
    s_sorted = np.array(s_vals)[perm]

    w_sorted = _WEIGHTING_FUNCS[weighting](s_sorted, r_sorted)
    # Prevalence of low similarities is a property of the group's data;
    # we surface it on the result only for prevalence-based schemes
    # (where it directly parameterizes the weights).
    prevalence: float | None = (
        float(np.average(1.0 - r_sorted))
        if weighting in ("prevalence_low", "prevalence_high")
        else None
    )
    if weighting in ("prevalence_low", "prevalence_high") and np.any(
        w_sorted <= 0
    ):
        raise ValueError(
            f"{weighting} weighting produced {int(np.sum(w_sorted <= 0))} "
            f"non-positive weight(s) for ({model}, {template}, "
            f"{divergence}, {confidence_scale}, {criterion}); "
            f"the prevalence of low similarities P={prevalence:.4f}. "
            "Use --weighting uniform or affine for this group.",
        )
    if weighting == "linear" and np.any(w_sorted <= 0):
        raise ValueError(
            f"{weighting} weighting produced {int(np.sum(w_sorted <= 0))} "
            f"non-positive weight(s) for ({model}, {template}, "
            f"{divergence}, {confidence_scale}, {criterion}). "
            "Use --weighting uniform or affine for this group.",
        )

    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_name = (
        f"{template}__{criterion}__{divergence}__{confidence_scale}"
        f"__{weighting}.pdf"
    )
    pdf_path = figures_dir / pdf_name

    title = "deviation from perfect calibration is the slope as a function "
    title += "of $A_j$"
    # `cumulative` collapses rows with identical confidences, so the number
    # of points in the plot would be len(unique(s_vals)) + 1. `majorticks`
    # (labeled x-axis ticks) must not exceed that. Cap `majorticks` so that
    # small runs are less likely to crash.
    n_unique = int(np.unique(s_sorted).size)
    majorticks = max(2, min(5, n_unique))
    minorticks = max(2, min(10, n_unique * 2))
    kuiper, ks, scale = cumulative(
        r_sorted,
        s_sorted,
        s_sorted,
        majorticks=majorticks,
        minorticks=minorticks,
        title=title,
        filename=str(pdf_path),
        weights=w_sorted,
    )
    p_kuiper = 1 - dists.kuiper(kuiper / scale) if scale > 0 else float("nan")
    p_ks = (
        1 - dists.kolmogorov_smirnov(ks / scale) if scale > 0 else float("nan")
    )

    logger.info(
        "[%s / %s] criterion=%s/%s/%s/%s: n=%d, Kuiper=%.4f (p=%.4f), "
        "Kolmogorov-Smirnov=%.4f (p=%.4f)",
        model,
        template,
        criterion,
        divergence,
        confidence_scale,
        weighting,
        len(rows),
        kuiper,
        p_kuiper,
        ks,
        p_ks,
    )
    return CalibrationResult(
        model=model,
        template=template,
        divergence=divergence,
        confidence_scale=confidence_scale,
        criterion=criterion,
        kuiper=float(kuiper),
        kolmogorov_smirnov=float(ks),
        scale=float(scale),
        p_kuiper=float(p_kuiper),
        p_kolmogorov_smirnov=float(p_ks),
        pdf_filename=str(pdf_path),
        n_rows=len(rows),
        weighting=weighting,
        prevalence=prevalence,
    )


def _build_pooled_groups(
    grouped: dict[tuple, list[dict]],
) -> dict[tuple, dict[str, list[dict]]]:
    """
    Re-group rows for the criteria, for each combo of the other four axes.

    Parameters
    ----------
    grouped : dict
        mapping from (model, template, divergence, confidence_scale, criterion)
        to lists of rows

    Returns
    -------
    dict
        mapping from (model, template, divergence, confidence_scale) to dicts
        mapping each of the criteria to a list of rows
    """
    pooled: dict[tuple, dict[str, list[dict]]] = defaultdict(dict)
    for key, rows in grouped.items():
        model, template, divergence, confidence_scale, criterion = key
        pool_key = (model, template, divergence, confidence_scale)
        for row in rows:
            if (
                row.get("template") != template
                or row.get("divergence") != divergence
                or row.get("confidence_scale") != confidence_scale
            ):
                raise ValueError(
                    "Refusing to pool rows across different "
                    "template / divergence / confidence_scale "
                    f"(pool_key={pool_key}, row "
                    f"template={row.get('template')!r}, "
                    f"divergence={row.get('divergence')!r}, "
                    f"confidence_scale={row.get('confidence_scale')!r})....",
                )
        pooled[pool_key][criterion] = list(rows)
    return pooled


def run_calibration(
    grouped: dict[tuple, list[dict]],
    truth_by_id: dict[str, float],
    figures_root: Path,
    weightings: list[str],
) -> list[CalibrationResult]:
    """
    Run `analyze_calibration` for every combo of the axes and weightings.

    Parameters
    ----------
    grouped : dict
        mapping from (model, template, divergence, confidence_scale, criterion)
        to lists of rows
    truth_by_id : dict
        mapping from row ID to ground-truth rating
    figures_root : Path
        path to the directory where PDF files of plots should be saved
    weightings : list of str
        names of the weightings to consider

    Returns
    -------
    list of CalibrationResult
        results of calibration for every combination (model, template,
        divergence, confidence_scale, criterion, weighting), including
        ``criterion="overall"`` which pools the data for the criteria
    """
    results: list[CalibrationResult] = []
    for key, rows in sorted(grouped.items()):
        model, template, divergence, confidence_scale, criterion = key
        figures_dir = figures_root / confidence_scale / safe_model_name(model)
        for weighting in weightings:
            results.append(
                analyze_calibration(
                    rows=rows,
                    truth_by_id=truth_by_id,
                    model=model,
                    template=template,
                    divergence=divergence,
                    confidence_scale=confidence_scale,
                    criterion=criterion,
                    figures_dir=figures_dir,
                    weighting=weighting,
                )
            )

    pooled = _build_pooled_groups(grouped)
    for pool_key, by_criterion in sorted(pooled.items()):
        model, template, divergence, confidence_scale = pool_key
        # Validate per-criterion row-counts: every criterion present must
        # contribute the same number of rows, and the total must be equal to
        # the number of rows per criterion times the number of criteria.
        counts = {
            criterion: len(rows) for criterion, rows in by_criterion.items()
        }
        unique_counts = set(counts.values())
        total = sum(counts.values())
        logger.info(
            "[pooled %s/%s/%s/%s] numbers of rows: criteria=%s, total=%d",
            safe_model_name(model),
            template,
            divergence,
            confidence_scale,
            counts,
            total,
        )
        if len(unique_counts) != 1 or 0 in unique_counts:
            raise ValueError(
                "Pooling resulted in inconsistent per-criterion row-counts "
                f"for (model={model!r}, template={template!r}, "
                f"divergence={divergence!r}, "
                f"confidence_scale={confidence_scale!r}): "
                f"counts={counts}",
            )
        per_crit = next(iter(unique_counts))
        if total != per_crit * len(counts):
            raise ValueError(
                "Pooled total row-count "
                f"{total} != per-criterion count {per_crit} * "
                f"number of criteria present {len(counts)} for "
                f"(model={model!r}, template={template!r}, "
                f"divergence={divergence!r}, "
                f"confidence_scale={confidence_scale!r}): "
                f"counts={counts}",
            )

        pooled_rows: list[dict] = []
        for criterion in sorted(by_criterion):
            pooled_rows.extend(by_criterion[criterion])
        figures_dir = figures_root / confidence_scale / safe_model_name(model)
        for weighting in weightings:
            results.append(
                analyze_calibration(
                    rows=pooled_rows,
                    truth_by_id=truth_by_id,
                    model=model,
                    template=template,
                    divergence=divergence,
                    confidence_scale=confidence_scale,
                    criterion="overall",
                    figures_dir=figures_dir,
                    weighting=weighting,
                )
            )
    return results


def save_results(
    results: list[CalibrationResult],
    path: Path,
    models: list[str],
    weightings: list[str],
    confidence_scale: str,
) -> None:
    """
    Write results of measuring calibration for confidence_scale to a JSON file.

    Parameters
    ----------
    results : list of CalibrationResult
        results of measuring calibration for the specified models & weightings
    path : Path
        path to the JSON file to write
    models : list of str
        names of the models
    weightings : list of str
        names of the weighting schemes
    confidence_scale : str
        name of the confidence scale (such as "0_to_1000")

    Returns
    -------
    None

    _N.B._: The entries of the lists of results, models, and weightings should
    be consistent and should all correspond to the specified
    ``confidence_scale``.
    """
    output = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "models": models,
            "weightings": list(weightings),
            "confidence_scale": confidence_scale,
        },
        "results": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    logger.info("Results saved to %s (%d entries).", path, len(results))


def calibration_run(
    config_path: Path,
    allow_partial: bool = False,
    weightings: list[str] | None = None,
) -> int:
    """
    Measure calibration for the run specified by the YAML at ``config_path``.

    This function saves a JSON file of all results for each confidence_scale
    and PDF files of plots for every individual combination of the various axes
    (in the subdirectory ``figures`` accompanying the JSON files).

    Parameters
    ----------
    config_path : Path
        path to the YAML file specifying the earlier run of inference to use
    allow_partial : bool, optional
        True if the audit should allow incomplete runs to continue processing;
        False if the audit should report incomplete runs as failing (defaults
        to False)
    weightings : list of str, optional
        names of the weightings to consider; setting to None or an empty list
        results in consideration of all possible weightings from
        DEFAULT_WEIGHTINGS (defaults to None)

    Returns
    -------
    int
        0 upon success; 1 otherwise (aside from any exceptions raised)
    """
    schemes: list[str] = (
        list(DEFAULT_WEIGHTINGS) if not weightings else list(weightings)
    )
    for s in schemes:
        if s not in _WEIGHTING_FUNCS:
            raise ValueError(
                f"Weighting {s!r} is unknown; "
                f"the known possibilities are {list(_WEIGHTING_FUNCS)}.",
            )
    cfg = load_yaml(config_path)
    models = extract_model_names(cfg)

    run_dir = run_dir_for(cfg)
    raw_dir = run_dir / "raw"
    figures_root = run_dir / "figures"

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
            "rows or pass --allow-partial to continue with incomplete data.",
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
        logger.error("No usable raw rows found under %s", raw_dir)
        return 1

    logger.info(
        "Indexing ground-truth ratings from %d materialized input files…",
        len(input_files),
    )
    truth_by_id = _load_truth_index(input_files)

    results = run_calibration(
        grouped,
        truth_by_id,
        figures_root,
        weightings=schemes,
    )

    # Split results by confidence_scale and write one JSON per scale.
    by_scale: dict[str, list[CalibrationResult]] = defaultdict(list)
    for r in results:
        by_scale[r.confidence_scale].append(r)
    written_paths: list[Path] = []
    for scale, scale_results in sorted(by_scale.items()):
        scale_path = run_dir / f"results_{scale}.json"
        save_results(
            scale_results,
            scale_path,
            models,
            weightings=schemes,
            confidence_scale=scale,
        )
        written_paths.append(scale_path)

    print("\n=== Calibration summary ===")
    for r in results:
        print(
            f"  [{r.model} / {r.template}] {r.criterion}/{r.divergence}/"
            f"{r.confidence_scale}/{r.weighting}: n={r.n_rows}, "
            f"Kuiper={r.kuiper:.4f} (p={r.p_kuiper:.4f}), "
            f"Kolmogorov-Smirnov={r.kolmogorov_smirnov:.4f} "
            f"(p={r.p_kolmogorov_smirnov:.4f})"
        )
    print("\nResults are available at")
    for p in written_paths:
        print(f"  {p}")
    print(f"PDF figures are available at {figures_root}/.")
    return 0


def _parse_weightings(values: list[str] | None) -> list[str]:
    """
    Collect together ``--weighting`` args (repeated and/or comma-separated).

    This function preserves the order of first occurrences, de-duplicates, and
    validates against `_WEIGHTING_FUNCS`, returning the full list of all
    weightings in `DEFAULT_WEIGHTINGS` as a list when ``values`` is empty/None.

    Parameters
    ----------
    values : list of str, optional
        arguments for ``--weighting`` (defaults to None, in which case this
        function returns a list of all possible weightings)

    Returns
    -------
    list of str
        names of weightings
    """
    if not values:
        return list(DEFAULT_WEIGHTINGS)
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in values:
        for token in raw.split(","):
            name = token.strip()
            if not name:
                continue
            if name not in _WEIGHTING_FUNCS:
                raise SystemExit(
                    f"--weighting: invalid choice {name!r}; "
                    f"the known possibilities are {list(_WEIGHTING_FUNCS)}."
                )
            if name not in seen:
                seen.add(name)
                ordered.append(name)
    return ordered or list(DEFAULT_WEIGHTINGS)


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
        help="Measure calibration even if the audit reports missing or "
        "unparseable rows, unless different criteria have different numbers "
        "of rows to use.",
    )
    parser.add_argument(
        "--weighting",
        action="append",
        default=None,
        help=(
            "Per-row weighting scheme; repeatable or comma-separated. "
            f"Choices: {list(_WEIGHTING_FUNCS)}. "
            f"Default: all of {list(DEFAULT_WEIGHTINGS)}."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    weightings = _parse_weightings(args.weighting)
    sys.exit(
        calibration_run(
            args.config,
            allow_partial=args.allow_partial,
            weightings=weightings,
        )
    )


if __name__ == "__main__":
    main()
