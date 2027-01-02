#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Materializes a tree with JSONL files of input data from a data set's YAML.

For each (prompt template x divergence x confidence x criterion x data example)
tuple, this script renders the prompt for the LLM judges and writes out one row
in the directory ``{output_dir}/inputs/`` to a file named,
``{template}__{divergence}__{confidence}__{criterion}.jsonl``.
The script also writes a single file, ``{output_dir}/manifest.json``,
describing the axes, inter alia. Multiple experiments can point their
``inputs:`` at the same ``helpsteer2/materialized/inputs/*.jsonl`` tree
to share the rendered prompts.

Note that re-running this script skips IDs already present in each JSONL.

Usage:

```
    python helpsteer2/pipeline/make_dataset.py \
        --config helpsteer2/helpsteer2.yaml
```

The next step would be to issue the command,
``python common/submit.py --config <experiment yaml>``.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_ANCHOR_CANDIDATE = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_ANCHOR_CANDIDATE) not in sys.path:
    sys.path.insert(0, str(_ANCHOR_CANDIDATE))

import common.env  # noqa: E402,F401 — load .env into os.environ upon import
from common import jsonl as _jsonl  # noqa: E402
from common.yamls import load_yaml  # noqa:E402
from data import load_helpsteer2  # noqa: E402

logger = logging.getLogger(__name__)

ANCHOR: Path = _THIS_DIR.parent.parent
WORKSPACE_ROOT: Path = _THIS_DIR.parent

DIVERGENCES_DIR: Path = WORKSPACE_ROOT / "prompts" / "divergences"
CONFIDENCES_DIR: Path = WORKSPACE_ROOT / "prompts" / "confidences"

RUBRICS_DIR: Path = _THIS_DIR.parent / "rubrics"

CRITERION_TO_RUBRIC_FILE: dict[str, str] = {
    "helpful": "helpful.md",
    "correct": "correctness.md",
    "coherent": "coherence.md",
    "complex": "simple.md",
    "verbose": "succinct.md",
}

# Conversion from the adjective for a criterion to the ground-truth column in
# the HelpSteer2 schema.
CRITERION_TO_TRUTH_COLUMN: dict[str, str] = {
    "helpful": "helpfulness",
    "correct": "correctness",
    "coherent": "coherence",
    "complex": "complexity",
    "verbose": "verbosity",
}

# Placeholders are left intact during the template-level validation step and
# are filled later via standard string formatting so that braces in the data
# (e.g., `{name}` / `{industry}` in HelpSteer2 prompts) pass through literally
# rather than being interpreted as format() fields.
_PLACEHOLDER_RE = re.compile(r"\{[a-z_][a-z0-9_]*\}", re.IGNORECASE)
_DATA_PLACEHOLDERS = frozenset({"prompt", "response"})


def _assert_no_placeholders(text: str, label: str) -> None:
    """
    Flag ``{placeholder}`` tokens other than ``{prompt}`` or ``{response}``.

    Parameters
    ----------
    text : str
        string to search
    label : str
        string to tag in any error message

    Returns
    -------
    None
    """
    found = [
        m
        for m in _PLACEHOLDER_RE.findall(text)
        if m.strip("{}") not in _DATA_PLACEHOLDERS
    ]
    if found:
        raise ValueError(f"Unfilled placeholders in {label}: {found}")


def _row_id(
    template: str,
    divergence: str,
    confidence: str,
    criterion: str,
    example_idx: int,
) -> str:
    """
    Hash (template x divergence x confidence x criterion x data example ID).

    Parameters
    ----------
    template : str
        file name of the prompt template without the file type suffix (.md)
    divergence : str
        name of the divergence or distance function guidance (or lack thereof)
    confidence : str
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex", or
        "verbose")
    example_idx : int
        index (number) of the example in the data set

    Returns
    -------
    str
        first 16 characters in the SHA256 hash
    """
    key = f"{template}|{divergence}|{confidence}|{criterion}|{example_idx}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _combo_stem(
    template: str,
    divergence: str,
    confidence: str,
    criterion: str,
) -> str:
    """
    Construct a filename stem that uniquely identifies a combo. of the inputs.

    Parameters
    ----------
    template : str
        file name of the prompt template without the file type suffix (.md)
    divergence : str
        name of the divergence or distance function guidance (or lack thereof)
    confidence : str
        name of the range of possible confidence levels (such as "0_to_1000")
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex", or
        "verbose")

    Returns
    -------
    str
        stem of the filename
    """
    return f"{template}__{divergence}__{confidence}__{criterion}"


def _load_rubric(criterion: str) -> dict[str, str]:
    """
    Parse a rubric file into a dict, ``{criteria_description, rubric}``.

    _N.B._: The file must contain headers, "### Criteria:" and "### Rubric:".

    Parameters
    ----------
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex", or
        "verbose")

    Returns
    -------
    dict
        dictionary with entries for "criteria_description" and "rubric"
    """
    if criterion not in CRITERION_TO_RUBRIC_FILE:
        raise ValueError(
            f"The criterion {criterion!r} is unknown; "
            f"the known criteria are {list(CRITERION_TO_RUBRIC_FILE)}."
        )
    path = RUBRICS_DIR / CRITERION_TO_RUBRIC_FILE[criterion]
    if not path.exists():
        raise FileNotFoundError(f"There is no rubric file at {path}.")
    text = path.read_text(encoding="utf-8")

    if "### Criteria:" not in text or "### Rubric:" not in text:
        raise ValueError(f"The required headers are missing in {path}.")
    crit_start = text.index("### Criteria:")
    rub_start = text.index("### Rubric:")
    return {
        "criteria_description": text[
            (crit_start + len("### Criteria:")) : rub_start  # noqa: E203
        ].strip(),
        "rubric": text[
            (rub_start + len("### Rubric:")) :  # noqa: E203
        ].strip(),
    }


def _render_divergence_guidance(divergence_yaml: dict) -> str:
    """
    Return the YAML's ``guidance`` field, or empty if null.

    Parameters
    ----------
    divergence_yaml : dict
        YAML converted to a dictionary containing an entry for ``guidance``

    Returns
    -------
    str
        entry in divergence_yaml for "guidance" if the entry is not None,
        empty string otherwise
    """
    guidance = divergence_yaml.get("guidance")
    if guidance is None:
        return ""
    return str(guidance).strip()


def _load_existing_ids(input_path: Path) -> set[str]:
    """
    Read the JSONL file at ``input_path`` and form the set of row IDs present.

    Parameters
    ----------
    input_path : Path
        path to a JSONL file whose lines contain entries giving IDs

    Returns
    -------
    set of str
        set of IDs for the lines in the JSONL file
    """
    if not input_path.exists():
        return set()
    ids: set[str] = set()
    for line in input_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" in row:
            ids.add(row["id"])
    return ids


def _build_combo_rows(
    template_path: Path,
    template_text: str,
    divergence_name: str,
    div_yaml: dict,
    confidence_name: str,
    conf_yaml: dict,
    criterion: str,
    dataset: list[dict],
) -> list[dict]:
    """
    Render the rows for one combination of values for the input axes.

    Parameters
    ----------
    template_path : Path
        path to the file containing the prompt template in Markdown
    template_text : str
        conversion to raw text of the template at template_path
    divergence_name : str
        name of the divergence or distance function
    div_yaml : dict
        YAML for the divergence, read into a dictionary
    confidence_name : str
        name of the range of possible confidence levels (such as "0_to_1000")
    conf_yaml : dict
        YAML for the specified range of confidence, read into a dictionary
    criterion : str
        name of the criterion ("helpful", "correct", "coherent", "complex", or
        "verbose")
    dataset : list of dict
        list of all rows in the raw data, with each row stored as a dict

    Returns
    -------
    list of dict
        list of all rows in the processed data, with each row stored as a dict,
        where now each dict contains entries specifying the input arguments for
        the present function as well as the prompt based on ``template_text``
        and the ground-truth ``truth``
    """
    template_stem = template_path.stem
    div_guidance = _render_divergence_guidance(div_yaml)
    conf_guidance = conf_yaml.get("instruction", "")
    rubric = _load_rubric(criterion)

    if criterion not in CRITERION_TO_TRUTH_COLUMN:
        raise ValueError(
            f"The criterion {criterion!r} is unknown; "
            f"please choose one of {list(CRITERION_TO_TRUTH_COLUMN)}.",
        )
    truth_column = CRITERION_TO_TRUTH_COLUMN[criterion]

    rows: list[dict] = []
    for idx, example in enumerate(dataset):
        # Fill all template-level placeholders first, leaving `{prompt}` and
        # `{response}` as literal placeholders. This lets us validate that no
        # unexpected template placeholders would remain after substitution even
        # before substituting the free-form dataset text, which may itself
        # contain literal `{...}` patterns (e.g. `{name}`, `{industry}`) that
        # must not be treated as Python str format() fields.
        partial = template_text.format(
            criteria_description=rubric["criteria_description"],
            rubric=rubric["rubric"],
            divergence_guidance=div_guidance,
            confidence_guidance=conf_guidance,
            prompt="{prompt}",
            response="{response}",
        )
        _assert_no_placeholders(partial, "user_prompt")
        user_prompt = partial.format(
            prompt=example["prompt"].encode("utf-8", "ignore").decode(),
            response=example["response"].encode("utf-8", "ignore").decode(),
        )
        rows.append(
            {
                "id": _row_id(
                    template_stem,
                    divergence_name,
                    confidence_name,
                    criterion,
                    idx,
                ),
                "template": template_stem,
                "divergence": divergence_name,
                "confidence_scale": confidence_name,
                "criterion": criterion,
                "example_idx": idx,
                "prompt": user_prompt,
                # Save the ground-truth rating for this (example, criterion).
                "truth": float(example[truth_column]),
            }
        )
    return rows


def _write_inputs_jsonl(path: Path, rows: list[dict]) -> tuple[int, int]:
    """
    Append rows, without duplicating existing ones; count existing and added.

    Parameters
    ----------
    path : Path
        path to the file to which to append rows not already there
    rows : list of dict
        rows of examples from the dataset to consider for appending

    Returns
    -------
    int
        number of distinct valid IDs prior to appending
    int
        number of rows appended
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_ids(path)
    new_rows = [r for r in rows if r["id"] not in existing]
    with path.open("a", encoding="utf-8") as f:
        for r in new_rows:
            _jsonl.write(f, r)
    return len(existing), len(new_rows)


def _write_manifest(
    path: Path,
    cfg: dict,
    inputs_dir_rel: str,
    axes: dict,
    combos: dict[str, list[str]],
) -> None:
    """
    Write ``manifest.json`` describing the materialized dataset.

    Parameters
    ----------
    path : Path
        file path where to write out the manifest, ``manifest.json``
    cfg : dict
        dictionary containing entries for "name", "dataset", "split",
        "max_examples", and possibly others
    inputs_dir_rel : str
        relative path to the directory of inputs
    axes : dict
        dictionary with entries specifying the axes, such as "templates",
        "divergences", "confidences", and "criteria"
    combos : dict of lists of str
        dictionary whose entries become entries for a field "combos" that is a
        dictionary, with each entry in the latter dictionary being a dict keyed
        by "count" (the number of IDs in the list for the entry in the original
        combos dict) and "ids" (the list of IDs from the original combos dict)

    Returns
    -------
    None
    """
    manifest = {
        "name": cfg["name"],
        "dataset": cfg["dataset"],
        "split": cfg.get("split", "validation"),
        "max_examples": cfg["max_examples"],
        "inputs_dir": inputs_dir_rel,
        "axes": axes,
        "combos": {
            stem: {"count": len(ids), "ids": list(ids)}
            for stem, ids in combos.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def make_dataset(config_path: Path) -> Path:
    """
    Materialize a dataset tree from the YAML at ``config_path``.

    Parameters
    ----------
    config_path : Path
        path to a YAML file configuring the name, dataset, split ("train" or
        "validation"), max_examples, axes for experimental runs (including,
        for example, the templates, the divergences, the confidence ranges,
        the criteria specified by rubrics, etc.), and possibly the output_dir
        (which defaults to WORKSPACE_ROOT/materialized when not specified)

    Returns
    -------
    Path
        file path to the output directory where the dataset is materialized
        into a file ``manifest.json`` and an accompanying subdirectory,
        ``inputs``
    """
    cfg = load_yaml(config_path)

    dataset_key = cfg["dataset"]
    max_examples = cfg["max_examples"]
    split = cfg.get("split", "validation")

    axes = cfg["axes"]
    template_paths = [ANCHOR / p for p in axes["templates"]]
    divergence_names = list(axes["divergences"])
    confidence_names = list(axes["confidences"])
    criteria = list(axes["criteria"])

    # Resolve output dir: YAML override or the workspace-local materialization.
    if "output_dir" in cfg and cfg["output_dir"]:
        output_dir = ANCHOR / cfg["output_dir"]
    else:
        output_dir = WORKSPACE_ROOT / "materialized"
    inputs_dir = output_dir / "inputs"
    manifest_path = output_dir / "manifest.json"
    inputs_dir_rel = str(inputs_dir.relative_to(ANCHOR))

    # Load axis specs once.
    divergence_specs: dict[str, dict] = {
        name_div: load_yaml(DIVERGENCES_DIR / f"{name_div}.yaml")
        for name_div in divergence_names
    }
    confidence_specs: dict[str, dict] = {
        name_conf: load_yaml(CONFIDENCES_DIR / f"{name_conf}.yaml")
        for name_conf in confidence_names
    }

    # Load dataset once.
    logger.info(
        "Loading %s dataset (split=%s, max_examples=%s)...",
        dataset_key,
        split,
        max_examples,
    )
    dataset = load_helpsteer2(max_examples=max_examples, split=split)

    combos: dict[str, list[str]] = {}
    total_rows = 0

    for template_path in template_paths:
        if not template_path.exists():
            raise FileNotFoundError(
                f"There is no template at {template_path}."
            )
        template_text = template_path.read_text(encoding="utf-8")
        template_stem = template_path.stem

        for divergence_name in divergence_names:
            for confidence_name in confidence_names:
                for criterion in criteria:
                    rows = _build_combo_rows(
                        template_path=template_path,
                        template_text=template_text,
                        divergence_name=divergence_name,
                        div_yaml=divergence_specs[divergence_name],
                        confidence_name=confidence_name,
                        conf_yaml=confidence_specs[confidence_name],
                        criterion=criterion,
                        dataset=dataset,
                    )
                    stem = _combo_stem(
                        template_stem,
                        divergence_name,
                        confidence_name,
                        criterion,
                    )
                    combo_path = inputs_dir / f"{stem}.jsonl"
                    num_existing, num_appended = _write_inputs_jsonl(
                        combo_path,
                        rows,
                    )
                    logger.info(
                        "  %s: %d expected, %d existing, %d appended",
                        combo_path,
                        len(rows),
                        num_existing,
                        num_appended,
                    )
                    combos[stem] = [r["id"] for r in rows]
                    total_rows += len(rows)

    _write_manifest(
        manifest_path,
        cfg=cfg,
        inputs_dir_rel=inputs_dir_rel,
        axes={
            "templates": [t.stem for t in template_paths],
            "divergences": divergence_names,
            "confidences": confidence_names,
            "criteria": criteria,
        },
        combos=combos,
    )
    logger.info(
        "Wrote manifest %s (%d combos, %d total rows)",
        manifest_path,
        len(combos),
        total_rows,
    )
    logger.info(
        "Next: set `inputs: %s/*.jsonl` in your experiment yaml, "
        "then run `python common/submit.py --config <experiment yaml>`.",
        inputs_dir_rel,
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Dataset YAML (e.g., helpsteer2/helpsteer2.yaml)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    output_dir = make_dataset(args.config)
    print(f"\nMaterialized dataset ready at {output_dir}.")
    print("Next, run 'python common/submit.py --config <experiment yaml>'.")


if __name__ == "__main__":
    main()
