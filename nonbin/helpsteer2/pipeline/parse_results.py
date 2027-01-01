#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

HelpSteer2 parser of LLM outputs plus manifest-aware audit for completeness.

This script serves two purposes, both used when running ``common/submit.py``:

1. **Parsing the outputs of LLMs to extract ratings and confidences**:
   :func:`parse_row_for_inference` is the parser hook registered via
   ``inference.parser`` in the experiment yaml. The inference scripts
   call it after each attempt at generation and store the parsed
   numerical fields (``confidence``, ``rating``, etc.) directly
   in each raw row via :class:`common.parsers.ParseResult.extras`.

2. **Audit for completeness based on the dataset's manifest schema**:
   :func:`audit_run` is the audit hook registered via
   ``inference.audit`` in the experiment yaml. ``submit.py`` invokes
   it at the end of successful inference. The present script audits
   for completeness based on the dataset manifest, prints a brief
   report, and returns 0 or 1.

Failures happen in the following order for each row (this list is incomplete):

  1. If ``output is None``, then ``parse_error = "output is null"``.
  2. If ``max_tokens_reached is True``, then
     ``parse_error = "max_tokens_reached"``.
  3. If one of the tags (``<rating>``, ``</rating>``, ``<confidence>``,
     or ``</confidence>``) has problems, then report a parse error for
     that specific tag.

Usage::

```
    # Inference (with parser hook):
    python common/submit.py \
        --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml

    # Re-audit only (no inference):
    python helpsteer2/pipeline/parse_results.py \
        --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
```

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import argparse
import functools
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

_THIS_DIR: Path = Path(__file__).resolve().parent
ANCHOR: Path = _THIS_DIR.parent.parent
WORKSPACE_ROOT: Path = _THIS_DIR.parent
CONFIDENCES_DIR: Path = WORKSPACE_ROOT / "prompts" / "confidences"

if str(ANCHOR) not in sys.path:
    sys.path.insert(0, str(ANCHOR))

from common.inputs import load_manifest, resolve_inputs  # noqa: E402
from common.launchers import extract_model_names, safe_model_name  # noqa: E402
from common.parsers import ParseResult  # noqa: E402
from common.paths import run_dir as run_dir_for  # noqa: E402
from common.yamls import load_yaml  # noqa: E402

logger = logging.getLogger(__name__)

RATING_VALUES: list[int] = [0, 1, 2, 3, 4]


class ParseError(Exception):
    """
    Raise this error when the response from an LLM fails to parse properly.
    """


# Reasoning models automatically wrap their chains-of-thought in tags,
# ``<think> ... </think>``, before outputting the final block of
# ``<rationale>``, ``<rating>``, and ``<confidence>``. Their chains-of-thought
# often include practice mentions like ``<rating>3</rating>`` which
# ``re.search`` would capture (as ``re.search`` returns the first match).
# To counter this, remove blocks tagged with ``<think>`` and ``</think>``
# before parsing.
_THINK_BLOCK_RE: re.Pattern[str] = re.compile(
    r"<think>.*?</think>",
    re.DOTALL | re.IGNORECASE,
)

# GPT-OSS and other Harmony-format models formulate their response as two
# channels concatenated: an ``analysis`` chain-of-thought followed by
# ``assistantfinal`` with the actual answer. The analysis channel frequently
# echoes the prompt's format template verbatim (for example,
# ``<rating> your rating </rating>``), which ``re.search`` would capture (as
# ``re.search`` returns the first match) ahead of the real answer that is in
# the ``assistantfinal`` channel. Drop everything up to and including the last
# ``assistantfinal`` marker so that only the final answer gets parsed.
_ASSISTANT_FINAL_MARKER: str = "assistantfinal"


def _strip_think_blocks(text: str) -> str:
    """
    Strip chains-of-thought ``<think>...</think>`` and ``... assistantfinal``.

    This function removes blocks ``<think> ... </think>`` and, for outputs
    which follow the Harmony format of GPT-OSS etc., drops everything up to and
    including the last ``assistantfinal`` marker so that rating and confidence
    get parsed from only the final response region.

    Parameters
    ----------
    text : str
        string to sanitize

    Returns
    -------
    str
        sanitized text
    """
    text = _THINK_BLOCK_RE.sub("", text)
    if _ASSISTANT_FINAL_MARKER in text:
        text = text.rsplit(_ASSISTANT_FINAL_MARKER, maxsplit=1)[1]
    return text


def _load_confidence_spec(name: str) -> dict:
    """
    Load a confidence YAML spec by name (e.g., ``0_to_1000``).

    Parameters
    ----------
    name : str
        range of the confidence levels

    Returns
    -------
    dict
        YAML file converted into a dictionary
    """
    return load_yaml(CONFIDENCES_DIR / f"{name}.yaml")


def parse_rating(text: str) -> int:
    """
    Extract the rating bookended by ``<rating>`` and ``</rating>``.

    This function accepts both integer (``3``) and float (``3.0``)
    representations, since some models write integer ratings as floats.

    Parameters
    ----------
    text : str
        string to search for the rating

    Returns
    -------
    int
        rating
    """
    m = re.search(r"<rating>\s*(.*?)\s*</rating>", text, re.DOTALL)
    if not m:
        raise ParseError(
            "Missing <rating> and/or </rating> tags in the response."
        )
    raw = m.group(1).strip()
    try:
        f = float(raw)
    except ValueError as e:
        raise ParseError(f"The rating is non-numerical: {raw!r}") from e
    if not f.is_integer():
        raise ParseError(f"The rating is not an integer: {raw!r}")
    rating = int(f)
    if rating not in RATING_VALUES:
        raise ParseError(f"The rating {rating} is not in {RATING_VALUES}.")
    return rating


def parse_confidence_raw(
    text: str,
    tag_name: str,
    value_type: str,
):
    """
    Extract the raw confidence value from ``<{tag_name}> ... </{tag_name}>``.

    Parameters
    ----------
    text : str
        string to search for the confidence
    tag_name : str
        tag for the block containing the confidence value
    value_type : str
        ``int`` or ``float``

    Returns
    -------
    int or float
        confidence value
    """
    pattern = rf"<{re.escape(tag_name)}>\s*(.*?)\s*</{re.escape(tag_name)}>"
    m = re.search(pattern, text, re.DOTALL)
    if not m:
        raise ParseError(
            f"The response is missing <{tag_name}> and/or </{tag_name}> tags."
        )
    raw = m.group(1).strip()
    try:
        return int(raw) if value_type == "int" else float(raw)
    except ValueError as e:
        raise ParseError(
            f"The value of {tag_name} is non-numerical: {raw!r}"
        ) from e


def normalize_raw(raw: float, lo: float, hi: float) -> float:
    """
    Apply an affine transform to ``raw`` going from ``[lo, hi]`` to ``[0, 1]``.

    Parameters
    ----------
    raw : float
        value to transform
    lo : float
        lower bound on the interval of values
    hi : float
        upper bound on the interval of values

    Returns
    -------
    float
        (raw - lo) / (hi - lo)
    """
    if hi <= lo:
        raise ValueError(
            "The upper bound must be greater than the lower bound: "
            f"lower={lo}, upper={hi}."
        )
    if not lo <= raw <= hi:
        raise ParseError(f"The value {raw} is not in [{lo}, {hi}].")
    return (raw - lo) / (hi - lo)


def parse_row(row: dict, conf_specs: dict[str, dict]) -> dict:
    """
    Parse an inference row, adding entries ``rating``, ``confidence``, etc.

    Failures happen in the following order for each row (this list is partial):

      1. If ``output is None``, then ``parse_error = "output is null"``.
      2. If ``max_tokens_reached is True``, then
         ``parse_error = "max_tokens_reached"``.
      3. If one of the tags (``<rating>``, ``</rating>``, ``<confidence>``,
         or ``</confidence>``) has problems, then report a parse error for
         that specific tag.

    This function returns a copy of the row with extra entries added.
    ``parse_error`` is ``None`` on success; otherwise it holds the error
    string and the rating/confidence fields are ``None``.
    ``max_tokens_reached`` is preserved as a boolean variable.
    ``is_parse_successful`` reports whether ``parse_error`` is None.

    Parameters
    ----------
    row : dict
        output of inference for a single example, stored in a dictionary
    conf_specs : dict
        dictionary keyed by the ranges of confidences, with each value being
        another dictionary with entries for "tag_name" (defaulting to
        "confidence"), "value_type" (typically "int" or "float"), "min"
        (lowest possible value for confidence), and "max" (greatest possible
        value for confidence)

    Returns
    -------
    dict
        input row with entries for "max_tokens_reached", "rating",
        "confidence", "confidence_raw", "parse_error", and
        "is_parse_successful" added
    """
    out = dict(row)
    out["max_tokens_reached"] = bool(row.get("max_tokens_reached"))
    text = row.get("output")
    if text is None:
        out["rating"] = None
        out["confidence_raw"] = None
        out["confidence"] = None
        out["parse_error"] = "output is null"
        out["is_parse_successful"] = False
        return out

    if out["max_tokens_reached"]:
        out["rating"] = None
        out["confidence_raw"] = None
        out["confidence"] = None
        out["parse_error"] = "max_tokens_reached"
        out["is_parse_successful"] = False
        return out

    scale = row.get("confidence_scale")
    if scale not in conf_specs:
        out["rating"] = None
        out["confidence_raw"] = None
        out["confidence"] = None
        out["parse_error"] = f"confidence_scale = {scale!r} is unsupported."
        out["is_parse_successful"] = False
        return out
    spec = conf_specs[scale]

    # Strip out chains-of-thought, so spurious ``<rating>`` or ``<confidence>``
    # mentions inside blocks of ``<think> ... </think>`` or
    # ``...assistantfinal`` get ignored.
    text = _strip_think_blocks(text)

    try:
        rating = parse_rating(text)
        raw = parse_confidence_raw(
            text,
            spec.get("tag_name", "confidence"),
            spec["value_type"],
        )
        confidence = normalize_raw(
            float(raw),
            float(spec["min"]),
            float(spec["max"]),
        )
    except ParseError as e:
        out["rating"] = None
        out["confidence_raw"] = None
        out["confidence"] = None
        out["parse_error"] = str(e)
        out["is_parse_successful"] = False
        return out

    out["rating"] = rating
    out["confidence_raw"] = raw
    out["confidence"] = confidence
    out["parse_error"] = None
    out["is_parse_successful"] = True
    return out


@functools.lru_cache(maxsize=1)
def _get_conf_specs() -> dict[str, dict]:
    """
    Load every confidence YAML just once.

    Parameters
    ----------
    None

    Returns
    -------
    dict
        dictionary keyed by the ranges of confidences, with each value being
        another dictionary with entries for "tag_name" if specified in the YAML
        (for example, "tag_name" could be "confidence"), "value_type"
        (typically "int" or "float"), "min" (lowest possible value for
        confidence), and "max" (greatest possible value for confidence), all as
        read from the YAML
    """
    specs: dict[str, dict] = {}
    for path in sorted(CONFIDENCES_DIR.glob("*.yaml")):
        specs[path.stem] = load_yaml(path)
    return specs


def parse_row_for_inference(row: dict) -> ParseResult:
    """
    Parse a row with `parse_row` and summarize the result in a ParseResult.

    Parameters
    ----------
    row : dict
        output of inference for a single example, stored in a dictionary

    Returns
    -------
    ParseResult
        object with attributes ``ok``, ``error``, and ``extras`` filled, where
        ``extras`` is a dict with entries for "rating", "confidence",
        "confidence_raw", and "max_tokens_reached"

    _N.B._: This function calls `_get_conf_specs` to load the specifications
    for confidence from disk only once, caching the loaded specs for the life
    of the process.
    """
    parsed = parse_row(row, _get_conf_specs())
    extras = {
        "rating": parsed["rating"],
        "confidence_raw": parsed["confidence_raw"],
        "confidence": parsed["confidence"],
        "max_tokens_reached": parsed["max_tokens_reached"],
    }
    return ParseResult(
        ok=bool(parsed["is_parse_successful"]),
        error=parsed["parse_error"],
        extras=extras,
    )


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


def _audit(
    raw_dir: Path,
    manifest: dict,
    models: list[str],
    combo_stems: list[str],
    max_examples: int,
) -> tuple[bool, list[str]]:
    """
    Audit raw JSONLs against the manifest for the listed combinations of axes.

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
        set to the maximum number of examples to process or to -1 if processing
        all examples is the plan

    Returns
    -------
    bool
        True if every pair (model, combo_stem) has a complete raw JSONL file
        with fully processed rows, meaning that every ID has at least one
        output row that is not null and parsed without any error (failed rows
        superseded by a successful retry from ``--resume`` are fine); False
        otherwise
    list of str
        lines in a human-readable report on the audit
    """
    # Set the default values to return.
    ok = True
    lines: list[str] = ["=== Completeness audit ==="]

    # Report how many combinations are getting audited.
    all_combos = list(manifest["combos"].keys())
    if len(combo_stems) < len(all_combos):
        skipped = len(all_combos) - len(combo_stems)
        lines.append(
            f"Audit: running the subset ({len(combo_stems)} of "
            f"{len(all_combos)} combos), skipping the other {skipped}...",
        )

    # Consider all specified models.
    for model in models:
        name = safe_model_name(model)
        for stem in combo_stems:
            if stem not in manifest["combos"]:
                ok = False
                lines.append(
                    f"[{model} / {stem}] is not in the manifest.",
                )
                continue
            expected_ids: set[str] = set(
                _expected_ids_for(manifest, stem, max_examples),
            )
            n_expected = len(expected_ids)
            raw_path = raw_dir / name / f"{stem}.jsonl"

            if not raw_path.exists():
                ok = False
                lines.append(
                    f"[{model} / {stem}] is missing a raw file: {raw_path} "
                    f"(expected {n_expected} IDs of rows in there)."
                )
                continue

            # A run resumed via ``submit.py --resume`` appends retried rows to
            # the raw file, leaving the earlier failed rows for the same ID in
            # place. Mirroring ``common/resume.py``, an ID counts as done if
            # any of its rows succeeded; the failure tallies below count only
            # the IDs lacking any successful row, classified by the last
            # failed row for each such ID.
            present_ids: set[str] = set()
            succeeded_ids: set[str] = set()
            last_failure: dict[str, tuple[str, tuple]] = {}
            with raw_path.open("r", encoding="utf-8") as pf:
                raw_lines = list(pf)
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rid = row.get("id")
                if rid is None:
                    continue
                present_ids.add(rid)
                combo = (
                    row.get("divergence"),
                    row.get("confidence_scale"),
                    row.get("criterion"),
                )
                if row.get("output") is None:
                    last_failure[rid] = ("null_output", combo)
                elif row.get("max_tokens_reached"):
                    last_failure[rid] = ("truncated", combo)
                elif row.get("parse_error") is not None:
                    last_failure[rid] = ("parse_failed", combo)
                else:
                    succeeded_ids.add(rid)

            failure_kinds: Counter = Counter()
            failures_by_combo: Counter = Counter()
            superseded = 0
            for rid, (kind, combo) in last_failure.items():
                if rid in succeeded_ids:
                    superseded += 1
                    continue
                failure_kinds[kind] += 1
                failures_by_combo[combo] += 1
            null_output = failure_kinds["null_output"]
            truncated = failure_kinds["truncated"]
            parse_failed = failure_kinds["parse_failed"]

            # Restrict present_ids to the expected set — the raw file may
            # legitimately contain more rows from an earlier run; count only
            # those present_ids which overlap with the current expectation when
            # max_examples >= 1.
            relevant_present = (
                present_ids & expected_ids
                if max_examples >= 1
                else present_ids
            )
            missing_ids = expected_ids - relevant_present
            extras = present_ids - expected_ids
            n_present = len(relevant_present)
            lines.append(
                f"[{model} / {stem}] "
                f"{n_expected} expected, "
                f"{n_present} present, "
                f"{null_output} null outputs, "
                f"{truncated} exceeded max_tokens, "
                f"{parse_failed} failed to parse, "
                f"{len(missing_ids)} missing"
            )
            if superseded:
                lines.append(
                    f"  NOTE: {superseded} IDs failed earlier but succeeded "
                    "on a later (resumed) attempt."
                )
            if truncated:
                lines.append(
                    f"  HINT: {truncated} rows hit max_tokens. Bump up "
                    "max_tokens in the experiment YAML file and re-run "
                    "inference for this combo before trusting parse stats."
                )
            if missing_ids:
                ok = False
                sample = sorted(missing_ids)[:5]
                lines.append(
                    f"  Missing IDs (first 5 of {len(missing_ids)}): {sample}."
                )
            if extras and max_examples < 1:
                lines.append(
                    f"  WARNING: There are {len(extras)} unexpected IDs "
                    "in the raw file."
                )
            if failures_by_combo:
                ok = False
                lines.append(
                    "  Failures per (divergence, confidence, criterion):"
                )
                for combo, n in failures_by_combo.most_common():
                    lines.append(f"    {combo}: {n}")

    lines.append("=== End of the audit ===")
    return ok, lines


def audit_run(
    cfg: dict,
    allow_partial: bool = False,
) -> int:
    """
    Audit raw outputs for the run named in ``cfg`` against the manifest.

    This function reads from the raw directory,
    ``<workspace>/runs/<cfg.name>/raw/``.

    Parameters
    ----------
    cfg : dict
        dictionary with an entry containing a path for the workspace directory
        (while defaulting to the nonbin subdirectory if cfg has no such entry)
        as well as an entry containing the name of the experiment, an entry for
        "max_examples", an entry for "inputs" whose value is either a glob
        string or a list of nonbin-relative path strings, an entry for "models"
        whose associated value must be either a list of strings of names of
        models or a list of dicts, each of which must include an entry, "name",
        specifying the name of the model as a string, and perhaps other entries
    allow_partial : bool, optional
        True if warning about failing the audit yet still returning 0 is fine;
        False if failing the audit should trigger returning a non-zero value

    Returns
    -------
    int
        0 when allow_partial is True or upon passing the audit successfully;
        1 upon failing the audit
    """
    run_dir = run_dir_for(cfg)
    raw_dir = run_dir / "raw"
    max_examples = int(cfg.get("max_examples", -1))

    input_files = resolve_inputs(cfg)
    combo_stems = [p.stem for p in input_files]
    manifest = load_manifest(cfg)
    models = extract_model_names(cfg)

    # Conduct the audit.
    ok, audit_lines = _audit(
        raw_dir,
        manifest,
        models,
        combo_stems,
        max_examples,
    )
    # Print the results of the audit.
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
    return 0


def main() -> int:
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
        help="Do not exit with a non-zero return code when failing the audit.",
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

    cfg = load_yaml(args.config)
    rc = audit_run(cfg, allow_partial=args.allow_partial)
    return rc


if __name__ == "__main__":
    sys.exit(main())
