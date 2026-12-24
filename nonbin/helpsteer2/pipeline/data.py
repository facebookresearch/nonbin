#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Module for loading data for HelpSteer2 using HuggingFace.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import logging

from datasets import load_dataset as hf_load_dataset

logger = logging.getLogger(__name__)

DATASET_NAME: str = "nvidia/HelpSteer2"
REQUIRED_FIELDS: list[str] = [
    "prompt",
    "response",
    "helpfulness",
    "correctness",
    "coherence",
    "complexity",
    "verbosity",
]
VALID_SPLITS: frozenset[str] = frozenset({"train", "validation"})


def load_helpsteer2(
    max_examples: int | None = None,
    split: str = "validation",
) -> list[dict]:
    """
    Load the HelpSteer2 dataset from HuggingFace.

    Parameters
    ----------
    max_examples : int, optional
        maximum number of examples to return (setting ``None`` or ``-1``
        returns all examples; 0 does too, though setting 0 can be confusing and
        may be good to avoid)
    split : str, optional
        "train" or "validation", defaulting to the latter

    Returns
    -------
    list of dict
        list of dictionaries each with keys ``prompt``, ``response``,
        ``helpfulness``, ``correctness``, ``coherence``, ``complexity``, and
        ``verbosity``
    """
    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split!r}'; choose one of {sorted(VALID_SPLITS)}."
        )
    logger.info("Loading HelpSteer2 %s split from HuggingFace...", split)
    ds = hf_load_dataset(DATASET_NAME, split=split)

    # Validate schema.
    for field in REQUIRED_FIELDS:
        if field not in ds.column_names:
            raise ValueError(
                f"The dictionary key '{field}' is not in the data set; "
                f"these are all available columns: {ds.column_names}."
            )

    # Convert to a list of dicts and optionally truncate.
    data = [{field: row[field] for field in REQUIRED_FIELDS} for row in ds]
    if max_examples is not None and max_examples > 0:
        data = data[:max_examples]
    logger.info(
        "Loaded %d examples (max_examples=%s).",
        len(data),
        max_examples,
    )
    return data
