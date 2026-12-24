#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Build CSV tables of Kuiper metrics of calibration, of prevalences, and of
accuracies and errors, from the per-model raw JSONLs under
``helpsteer2/runs/<experiment>/raw/<safe_model>/``.

This script reads the ``rating``, ``confidence``, and ``truth`` from the JSONL,
calculates the Kuiper metric for relevant combinations across the five axes
(model, divergence, confidence_scale, criterion, weighting), and prints to
stdout five tables per confidence scale.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ANCHOR: Path = Path(__file__).resolve().parent.parent.parent
RUNS_DIR: Path = ANCHOR / "helpsteer2" / "runs"

# Make third_party (including paired_weighted) importable when running this
# module as a script.
sys.path.insert(0, str(ANCHOR / "third_party"))
from paired_weighted import cumulative  # noqa: E402

# Each entry of COLUMNS is display_name: (run_dir, safe_model_name).
COLUMNS: dict[str, tuple[str, str]] = {
    "Claude 5.5 Haiku": (
        "helpsteer2_claude_5_5_haiku",
        "claude-5-5-haiku",
    ),
    "Claude 4.6 Sonnet": (
        "helpsteer2_claude_4_6_sonnet",
        "claude-4-6-sonnet",
    ),
    "Gemini 3.8 Flash": (
        "helpsteer2_gemini_3_8_flash",
        "gemini-3-8-flash",
    ),
    "GPT 6.0 Luna": (
        "helpsteer2_gpt_6_luna",
        "gpt-6-luna",
    ),
    "Gemma \\phantom{444}4\\phantom{444} 31B": (
        "helpsteer2_gemma4_31b_it",
        "google_gemma-4-31B-it",
    ),
    "GPT OSS 120B": (
        "helpsteer2_gpt_oss_120b",
        "openai_gpt-oss-120b",
    ),
}

CONFIDENCE_SCALES: list[str] = ["0_to_1000"]
TEMPLATE: str = "template"
CRITERIA: list[str] = ["helpful", "correct", "coherent", "complex", "verbose"]

# HelpSteer2 ratings are integers from 0 to 4; residuals are normalized by
# this max so divergences operate on a [0, 1] scale.
MAX_RATING: int = 4

_NORMALIZE_FUNCS: dict[str, callable] = {
    "absval": np.abs,
    "square": lambda x: x**2,
}

# Each row's contribution to the divergence depends on the divergence label.
# ``no-guidance-absval`` is scored under absval as a default; the synthetic
# ``no-guidance-square`` label scores the same examples (with a separate round
# of inference) under square instead.
_DIVERGENCE_TO_NORMALIZE: dict[str, str] = {
    "absval": "absval",
    "square": "square",
    "no-guidance-absval": "absval",
    "no-guidance-square": "square",
}

_DIVERGENCE_TO_RAW: dict[str, str] = {
    "absval": "absval",
    "square": "square",
    "no-guidance-absval": "no_guidance_absval",
    "no-guidance-square": "no_guidance_square",
}

_WEIGHTING_FUNCS: dict[str, callable] = {
    "uniform": lambda conf, resp: np.ones_like(np.asarray(conf, dtype=float)),
    "linear": lambda conf, resp: np.asarray(conf, dtype=float),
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
    "hinge_0.9": lambda conf, resp: (
        (np.asarray(conf, dtype=float) >= 0.9)
        * (np.asarray(conf, dtype=float) - 0.9)
        / (1 - 0.9)
    ).astype(float),
    "hinge_0.94": lambda conf, resp: (
        (np.asarray(conf, dtype=float) >= 0.94)
        * (np.asarray(conf, dtype=float) - 0.94)
        / (1 - 0.94)
    ).astype(float),
}


def _load_rows(
    run_dir: str,
    safe_model: str,
    raw_divergence: str,
    confidence_scale: str,
    criterion: str,
) -> list[dict]:
    """
    Read a JSONL file and return rows with valid rating, confidence, and truth.

    Parameters
    ----------
    run_dir : str
        name of the directory that should contain results
    safe_model : str
        sanitized name of the model with no possible ambiguity
    raw_divergence : str
        name of the divergence function used in filenames under directory "raw"
    confidence_scale : str
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex", or
        "verbose")

    Returns
    -------
    list of dict
        rows that contain entries for "rating", "confidence", and "truth"
    """
    stem = f"{TEMPLATE}__{raw_divergence}__{confidence_scale}__{criterion}"
    path = RUNS_DIR / run_dir / "raw" / safe_model / f"{stem}.jsonl"
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if (
                row.get("rating") is None
                or row.get("confidence") is None
                or row.get("truth") is None
            ):
                continue
            rows.append(row)
    return rows


def _kuiper_for_rows(
    rows: list[dict],
    divergence: str,
    weighting: str,
    run_dir: Optional[str] = None,
    scale: Optional[str] = None,
    criterion: Optional[str] = None,
    save_plot: bool = False,
) -> tuple[Optional[float], Optional[float]]:
    """
    Compute (Kuiper, prevalence) for ``rows`` under a divergence and weighting.

    This function saves a plot of cumulative differences from ideal calibration
    to ``helpsteer2/runs/<run_dir>/kuiper_plots/<scale>/
    <divergence>_<weighting>_<criterion>.pdf`` if save_plot is True and run_dir
    and scale are not None (and there are more than 1 unique confidences).

    Parameters
    ----------
    rows : list of dict
        rows to process
    divergence : str
        name of the divergence function
    weighting : str
        name of the weighting
    run_dir : str, optional
        name of the directory that should contain results
    scale : str, optional
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str, optional
        name of the criterion ("helpful", "correct", "coherent", "complex",
        "verbose", or "overall"); use "overall" if the input criterion is None
    save_plot : bool
        True if this function should save a plot of cumulative differences;
        False otherwise (defaults to False)

    Returns
    -------
    float or None
        Kuiper metric (or ``None``)
    float or None
        prevalence of low similarities (or ``None`` for weightings that do not
        involve the prevalence)
    """
    if not rows:
        return None, None
    norm = _NORMALIZE_FUNCS[_DIVERGENCE_TO_NORMALIZE[divergence]]
    r_vals: list[float] = []
    s_vals: list[float] = []
    for row in rows:
        residual = (float(row["truth"]) - float(row["rating"])) / MAX_RATING
        r_vals.append(1.0 - float(norm(residual)))
        s_vals.append(float(row["confidence"]))

    perm = np.argsort(s_vals)
    r_sorted = np.array(r_vals)[perm]
    s_sorted = np.array(s_vals)[perm]
    w_sorted = _WEIGHTING_FUNCS[weighting](s_sorted, r_sorted)

    # Guard linear weighting from zero confidences.
    if weighting == "linear" and np.any(w_sorted <= 0):
        return None, None
    # Guard prevalences from zero weights.
    weightings = ("prevalence_low", "prevalence_high")
    if weighting in weightings and np.any(w_sorted <= 0):
        return None, None
    # Guard hinge weighting from all-zero weights (no confidences above cutoff)
    # and filter out zero-weight entries before passing to cumulative.
    if weighting.startswith("hinge_"):
        # Keep only entries with positive weight
        mask = w_sorted > 0
        if not np.any(mask):
            return None, None
        r_sorted = r_sorted[mask]
        s_sorted = s_sorted[mask]
        w_sorted = w_sorted[mask]

    weightings = ("prevalence_low", "prevalence_high")
    if weighting in weightings:
        prevalence = float(np.average(1.0 - r_sorted))
    else:
        prevalence = None

    n_unique = int(np.unique(s_sorted).size)
    if n_unique == 1:
        kuiper = np.abs(np.sum(w_sorted * (r_sorted - s_sorted)))
        kuiper /= np.sum(w_sorted)
        return float(kuiper), prevalence

    majorticks = max(2, min(5, n_unique))
    minorticks = max(2, min(10, n_unique * 2))

    if save_plot and run_dir and scale:
        # Create helpsteer2/runs/<run_dir>/kuiper_plots/<scale>/.
        plot_dir = RUNS_DIR / run_dir / "kuiper_plots" / scale
        plot_dir.mkdir(parents=True, exist_ok=True)
        # For the pooled (overall) criterion, use "overall".
        crit_name = criterion if criterion else "overall"
        pdf_path = str(plot_dir / f"{divergence}_{weighting}_{crit_name}.pdf")
    else:
        pdf_path = "_make_tables_kuiper.pdf"

    kuiper, _ks, _scale = cumulative(
        r_sorted,
        s_sorted,
        s_sorted,
        majorticks=majorticks,
        minorticks=minorticks,
        title="",
        filename=pdf_path,
        weights=w_sorted,
    )

    if not (save_plot and run_dir and scale):
        os.remove(pdf_path)
    return float(kuiper), prevalence


def _gather_per_criterion(
    run_dir: str,
    safe_model: str,
    divergence: str,
    scale: str,
) -> dict[str, list[dict]]:
    """
    Build ``{criterion: rows}`` for one combo. (safe_model, divergence, scale).

    Parameters
    ----------
    run_dir : str
        name of the directory that should contain results
    safe_model : str
        sanitized name of the model with no possible ambiguity
    divergence : str
        name of the divergence function
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    dict
        mapping from criteria to lists of rows
    """
    raw_div = _DIVERGENCE_TO_RAW[divergence]
    out: dict[str, list[dict]] = {}
    for criterion in CRITERIA:
        rows = _load_rows(run_dir, safe_model, raw_div, scale, criterion)
        if rows:
            out[criterion] = rows
    return out


def _pooled_rows(per_criterion: dict[str, list[dict]]) -> list[dict]:
    """
    Concatenate the rows for each criterion into one aggregated, pooled list.

    Parameters
    ----------
    per_criterion : dict
        mapping from names of criteria to lists of rows

    Returns
    -------
    list of dicts
        full list of rows aggregated over all criteria
    """
    pooled: list[dict] = []
    for criterion in sorted(per_criterion):
        pooled.extend(per_criterion[criterion])
    return pooled


def _fmt(x: Optional[float], digits: int = 4) -> str:
    """
    Render the input float x as an appropriately formatted string.

    Parameters
    ----------
    x : float, optional
        floating-point number to format
    digits : int, optional
        number of digits after the decimal point to output in the formatted str
        (defaults to 4)

    Returns
    -------
    str
        formatted rendering of x if x is not None; "None" otherwise
    """
    if x is None:
        return "None"
    return f"{x:.{digits}f}"


def _print_table(
    title: str, row_labels: list[str], rows: list[list[str]]
) -> None:
    """
    Print out a table in CSV format given its title, row_labels, and rows.

    The headings for the columns start with row_labels and finish with the keys
    to COLUMNS (which are the names of the models).

    Parameters
    ----------
    title : str
        title of the table
    row_labels : list of str
        headings for the columns specifying the configurations of the rows;
        using an empty list omits printing any heading for configurations
    rows : list of lists of str
        entries in the rows below the headings

    Returns
    -------
    None
    """
    writer = csv.writer(sys.stdout)
    writer.writerow("")
    sys.stdout.write('"# ' + title + '"')
    writer.writerow("")
    writer.writerow(row_labels + list(COLUMNS.keys()))
    for vals in rows:
        writer.writerow(vals)


def table1(
    pooled_by_model: dict[str, dict[str, list[dict]]],
    scale: str,
) -> None:
    """
    Print out a table with headings for the divergence, guidance, and models.

    The table uses uniform weighting and pools together (that is, concatenates)
    the results for the five criteria. Thus, the "criterion" is "overall".

    Parameters
    ----------
    pooled_by_model : dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the divergence to a list of rows
        read into dicts from the raw JSONL, for the criterion being "overall"
        (which pools over the five criteria)
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    None
    """
    row_specs = [
        ("yes", r"$|R - Q|\phantom{^2}$", "absval"),
        ("no", r"$|R - Q|\phantom{^2}$", "no-guidance-absval"),
        ("yes", r"$|R - Q|^2$", "square"),
        ("no", r"$|R - Q|^2$", "no-guidance-square"),
    ]
    rows = []
    for guidance, dfunc, divergence in row_specs:
        cells: list[str] = []
        for col in COLUMNS:
            run_dir, _ = COLUMNS[col]
            pool = pooled_by_model[col].get(divergence, [])
            kuiper, _ = _kuiper_for_rows(
                pool,
                divergence,
                "uniform",
                run_dir=run_dir,
                scale=scale,
                criterion="overall",
            )
            cells.append(_fmt(kuiper))
        rows.append([dfunc] + [guidance] + cells)
    _print_table(
        "Kuiper metrics on the validation set of HelpSteer2"
        + " (merging the data sets for all five attributes"
        + " --- helpfulness, correctness, coherence,"
        + " complexity, and verbosity)",
        [r"$d(R,Q)$", r"Prompt specifies $d(R,Q)$?"],
        rows,
    )


def table2(
    per_criterion_by_model: dict[str, dict[str, list[dict]]],
    scale: str,
) -> None:
    """
    Print out a table with headings for the criterion and models, using absval.

    The table uses uniform weighting and the absolute-value divergence.

    Parameters
    ----------
    per_criterion_by_model : dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the criterion to a list of rows
        read into dicts from the raw JSONL
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    None
    """
    rows = []
    for criterion in CRITERIA:
        cells: list[str] = []
        for col in COLUMNS:
            run_dir, _ = COLUMNS[col]
            criterion_rows = per_criterion_by_model[col].get(criterion, [])
            kuiper, _ = _kuiper_for_rows(
                criterion_rows,
                "absval",
                "uniform",
                run_dir=run_dir,
                scale=scale,
                criterion=criterion,
            )
            cells.append(_fmt(kuiper))
        rows.append([criterion] + cells)
    _print_table(
        "Kuiper metrics on the validation set of HelpSteer2,"
        + r" with the distance function $d(R, Q) = |R - Q|$",
        ["Attribute"],
        rows,
    )


def table3(
    pooled_by_model: dict[str, dict[str, list[dict]]],
    scale: str,
) -> None:
    """
    Print out a table with headings for the weighting and models, using absval.

    The table uses the absolute-value divergence and pools together (that is,
    concatenates) the results for the five criteria. Thus, the "criterion" is
    "overall".

    Parameters
    ----------
    pooled_by_model : dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the divergence to a list of rows
        read into dicts from the raw JSONL, for the criterion being "overall"
        (which pools over the five criteria)
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    None
    """
    weighting_renaming: dict[str, str] = {
        "uniform": "uniform",
        "linear": "linear",
        "prevalence_low": "upweight large diffs.",
        "prevalence_high": "upweight small diffs.",
        "hinge_0.9": "hinge at 0.9",
        "hinge_0.94": "hinge at 0.94",
    }
    rows = []
    for weighting in weighting_renaming.keys():
        cells: list[str] = []
        for col in COLUMNS:
            run_dir, _ = COLUMNS[col]
            pool = pooled_by_model[col].get("absval", [])
            kuiper, _ = _kuiper_for_rows(
                pool,
                "absval",
                weighting,
                run_dir=run_dir,
                scale=scale,
                criterion="overall",
            )
            if kuiper is None:
                cells.append("None")
                continue
            cells.append(_fmt(kuiper))
        rows.append([weighting_renaming[weighting]] + cells)
    _print_table(
        "Kuiper metrics on the validation set of HelpSteer2"
        + " (merging the data sets for all five attributes"
        + " --- helpfulness, correctness, coherence,"
        + " complexity, and verbosity),"
        + " with the distance function $d(R, Q) = |R - Q|$",
        ["Weighting"],
        rows,
    )


def table4(
    pooled_by_model: dict[str, dict[str, list[dict]]],
    scale: str,
) -> None:
    """
    Print a table of prevalences with headings for the models, using absval.

    Parameters
    ----------
    pooled_by_model : dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the divergence to a list of rows
        read into dicts from the raw JSONL, for the criterion being "overall"
        (which pools over the five criteria)
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    None
    """
    rows = []
    cells: list[str] = []
    for col in COLUMNS:
        run_dir, _ = COLUMNS[col]
        pool = pooled_by_model[col].get("absval", [])
        kuiper, prevalence = _kuiper_for_rows(
            pool,
            "absval",
            "prevalence_low",
            run_dir=run_dir,
            scale=scale,
            criterion="overall",
        )
        if kuiper is None:
            cells.append("None")
            continue
        cells.append(_fmt(prevalence))
    rows.append((cells))
    _print_table(
        r"Prevalence from~(\ref{prevalence})"
        + " of low similarities (that is to say,"
        + " large differences) on the validation set"
        + " of HelpSteer2 (merging the data sets for all five"
        + " attributes), with the distance function"
        + r" $d(R, Q) = |R - Q|$",
        [],
        rows,
    )


# Off-by-one tolerance, in rating points (ground-truth ratings are integers
# from 0 to 4).
_OFF_BY_ONE_TOLERANCE: float = 1.0
_EPS: float = 1e-9


def _correctness_for_rows(
    rows: list[dict],
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Compute RMS errors, accuracy, and accuracy when ignoring errors of 1 point.

    Parameters
    ----------
    rows : list of dict
        list of rows read into dicts from the raw JSONL

    Returns
    -------
    float or None
        root-mean-square error without normalizing ratings to [0, 1]
    float or None
        root-mean-square error when normalizing ratings to [0, 1] (from 0 to 4)
    float or None
        exact-match accuracy
    float or None
        off-by-one accuracy (viewing exact matches as correct, too)
    """
    if not rows:
        return None, None, None, None
    ratings = np.array([float(r["rating"]) for r in rows])
    truths = np.array([float(r["truth"]) for r in rows])
    diff = ratings - truths
    rmse = float(np.sqrt(np.mean(diff**2)))
    ratings_norm = ratings / MAX_RATING
    truths_norm = truths / MAX_RATING
    diff_norm = ratings_norm - truths_norm
    rmse_normalized = float(np.sqrt(np.mean(diff_norm**2)))
    exact = float(np.mean(np.abs(diff) < _EPS))
    off_by_one = float(np.mean(np.abs(diff) <= _OFF_BY_ONE_TOLERANCE + _EPS))
    return rmse, rmse_normalized, exact, off_by_one


def table5(
    pooled_by_model: dict[str, dict[str, list[dict]]],
    scale: str,
) -> None:
    """
    Print out a table of accuracies and errors with headings for the models.

    Parameters
    ----------
    pooled_by_model : dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the divergence to a list of rows
        read into dicts from the raw JSONL, for the criterion being "overall"
        (which pools over the five criteria)
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    None
    """
    metric_labels = [
        r"\parbox{90pt}{\centering \vspace{10pt}root-mean-square error"
        + r"\vspace{10pt}}",
        r"\parbox{90pt}{\centering exact top-1 accuracy}",
    ]
    rows = []
    for metric in metric_labels:
        cells: list[str] = []
        for col in COLUMNS:
            # The choice of divergence has no effect on accuracies or errors
            # given the same ratings from the model; "absval" is as good here
            # as any other choice.
            pool = pooled_by_model[col].get("absval", [])
            _, rmse_normalized, exact, _ = _correctness_for_rows(pool)
            if "root-mean-square" in metric:
                cells.append(_fmt(rmse_normalized))
            elif "exact" in metric:
                cells.append(_fmt(exact))
        rows.append([metric] + cells)
    _print_table(
        "Accuracies and errors on the validation set"
        + " of HelpSteer2, merging the data sets"
        + " for all five attributes"
        + " (accuracy views nearby ratings"
        + " as completely different;"
        + " root-mean-square error is more meaningful)",
        ["Metric"],
        rows,
    )


def _build_caches_for_scale(scale: str) -> tuple[
    dict[str, dict[str, list[dict]]],
    dict[str, dict[str, list[dict]]],
]:
    """
    Load all rows needed to render the five tables for one scale.

    Parameters
    ----------
    scale : str
        name of the range of possible confidence levels (such as "0_to_1000")

    Returns
    -------
    dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the criterion to a list of rows
        read into dicts from the raw JSONL, for the divergence being "absval"
    dict
        dictionary with an entry for each model in COLUMNS for which the value
        is a dictionary mapping the name of the divergence to a list of rows
        read into dicts from the raw JSONL, for the criterion being "overall"
        (which pools over the five criteria)
    """
    per_criterion_by_model: dict[str, dict[str, list[dict]]] = {}
    pooled_by_model: dict[str, dict[str, list[dict]]] = {}
    for col, (run_dir, safe_model) in COLUMNS.items():
        absval_per_crit = _gather_per_criterion(
            run_dir,
            safe_model,
            "absval",
            scale,
        )
        per_criterion_by_model[col] = absval_per_crit

        pooled: dict[str, list[dict]] = {}
        divs = ("absval", "square", "no-guidance-absval", "no-guidance-square")
        for div in divs:
            pooled[div] = _pooled_rows(
                _gather_per_criterion(run_dir, safe_model, div, scale)
            )
        pooled_by_model[col] = pooled
    return per_criterion_by_model, pooled_by_model


if __name__ == "__main__":
    for scale in CONFIDENCE_SCALES:
        if len(CONFIDENCE_SCALES) > 1:
            print(
                "\n"
                + f"############# confidence_scale = {scale} ##############",
                file=sys.stderr,
            )
        per_criterion_by_model, pooled_by_model = _build_caches_for_scale(
            scale
        )
        # Print to stdout the five tables.
        table1(pooled_by_model, scale)
        table2(per_criterion_by_model, scale)
        table3(pooled_by_model, scale)
        table4(pooled_by_model, scale)
        table5(pooled_by_model, scale)
