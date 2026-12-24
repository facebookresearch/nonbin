#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This module provides helpers for resolving the ``inputs:`` entries in YAMLs
that define experiments, as well as for loading the associated manifests for
materialized datasets.

Experiment YAMLs are dataset-agnostic and reference pre-materialized input
JSONL files produced by ``<dataset>/pipeline/make_dataset.py`` against the YAML
for a dataset. The ``inputs:`` field accepts two shapes:

- str: a nonbin-relative glob
  (e.g., ``<dataset>/materialized/inputs/*.jsonl``)
- list: explicit nonbin-relative filepaths (this is useful for running subsets)

``common/submit.py``, ``<dataset>/pipeline/parse_results.py``,
``<dataset>/pipeline/calibration.py``, and
``<dataset>/pipeline/correctness_metrics.py`` use these helpers.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import json
from pathlib import Path

_ANCHOR: Path = Path(__file__).resolve().parent.parent


def resolve_inputs(cfg: dict) -> list[Path]:
    """
    Resolve ``cfg["inputs"]`` into a sorted list of nonbin-absolute file paths.

    Parameters
    ----------
    cfg : dict
        dictionary containing an entry for ``inputs`` whose value is either a
        glob string or a list of nonbin-relative path strings

    Returns
    -------
    list of Paths
        sorted list of nonbin-absolute paths, with 1 path per input JSONL file
    """
    if "inputs" not in cfg:
        raise KeyError(
            "The experiment YAML has no 'inputs:' field "
            "(expected a glob string or a list of nonbin-relative paths).",
        )
    raw = cfg["inputs"]

    paths: list[Path]
    if isinstance(raw, str):
        matched = sorted(_ANCHOR.glob(raw))
        if not matched:
            raise ValueError(
                f"The glob for inputs matched zero files: {raw!r} "
                f"(relative to {_ANCHOR}). "
                "Run <dataset>/pipeline/make_dataset.py "
                "--config <dataset yaml> first.",
            )
        paths = sorted([p.resolve() for p in matched])
    elif isinstance(raw, list):
        if not raw:
            raise ValueError("'inputs:' is empty; there is nothing to run.")
        resolved: list[Path] = []
        for entry in raw:
            if not isinstance(entry, str):
                raise ValueError(
                    "The entries for the list 'inputs' must be strings, "
                    f"not {type(entry)!r}.",
                )
            p = (_ANCHOR / entry).resolve()
            resolved.append(p)
        paths = sorted(resolved)
    else:
        raise ValueError(
            f"'inputs' must be a glob string or a list, not {type(raw)!r}.",
        )

    # Validate each resolved path.
    for p in paths:
        if not p.exists():
            raise ValueError(
                f"There is no input file, {p}; "
                "run <dataset>/pipeline/make_dataset.py to materialize it.",
            )
        if p.suffix != ".jsonl":
            raise ValueError(
                f"Input files must end in .jsonl, unlike {p}.",
            )

    # All paths must share the same parent directory so that the manifest will
    # be well-defined (its location is derived from that parent).
    parents = {p.parent for p in paths}
    if len(parents) != 1:
        raise ValueError(
            "All inputs must share the same parent directory, whereas "
            f"the parents given are {sorted(str(x) for x in parents)}.",
        )

    # Ensure that basenames are unique so that there are no collisions among
    # the names for output files (which are per-model).
    seen: set[str] = set()
    for p in paths:
        if p.name in seen:
            raise ValueError(
                f"Basenames must be unique; {p.name} occurs more than once.",
            )
        seen.add(p.name)

    return paths


def manifest_path_for(inputs: list[Path]) -> Path:
    """
    Return the proper manifest path given a list of resolved input files.

    The proper manifest path is ``{materialized_dir}/manifest.json``, where
    ``materialized_dir`` is the parent of the parent of inputs[0], that is,
    two levels above the files themselves.

    Parameters
    ----------
    inputs : list of Path
        list of file paths to the input files

    Returns
    -------
    Path
        file path to the manifest
    """
    if not inputs:
        raise ValueError("The inputs list is empty.")
    return inputs[0].parent.parent / "manifest.json"


def load_manifest(cfg: dict) -> dict:
    """
    Resolve inputs from ``cfg`` and load the corresponding manifest.

    Parameters
    ----------
    cfg : dict
        dictionary containing an entry for ``inputs`` whose value is either a
        glob string or a list of nonbin-relative path strings

    Returns
    -------
    dict
        the manifest as a dictionary loaded from the corresponding JSON file
    """
    inputs = resolve_inputs(cfg)
    path = manifest_path_for(inputs)
    if not path.exists():
        raise FileNotFoundError(
            f"There is no manifest at {path}. "
            "Run <dataset>/pipeline/make_dataset.py "
            "--config <dataset yaml> first.",
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return manifest
