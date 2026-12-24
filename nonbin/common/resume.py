#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This module resumes inference from checkpoints rather than starting anew.

Every LiteLLM route uses the same scheme, so JSONLs output from a hosted API or
from a local vLLM server can be resumed by the other without re-processing or
skipping rows.

Resume key:
  - ``id::<id>`` if the row has a non-null ``id`` field
  - ``sha256::<hex>`` fallback, hashing the ``prompt`` text

A row counts as "complete" if and only if it has a non-null ``output`` and it
did not get marked `is_parse_successful: false`. Rows with ``output is None``
(prior failures) are excluded — they get retried on the next pass. Rows where
``common/inference.py`` later sets `is_parse_successful: false` (truncated,
missing tags, rating out of range, etc.) are also excluded so that the next run
of ``submit.py`` (with ``--resume``) queries them again. Any non-null output is
"done" for rows that have no field ``is_parse_successful`` (which can happen
when there is no parser in the experiment).

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def row_key(row: dict) -> str:
    """
    Return a stable key for resuming inference on ``row``.

    Parameters
    ----------
    row : dict
        dictionary containing the example to be processed, including entries
        for ``prompt`` and possibly ``id`` (defaulting to a hash of the prompt
        when there is no entry for ``id`` or the value for ``id`` is None)

    Returns
    -------
    str
        a (hopefully) unique ID for the input row
    """
    if "id" in row and row["id"] is not None:
        return f"id::{row['id']}"
    prompt = row.get("prompt", "")
    digest = hashlib.sha256(prompt.encode("utf-8", "ignore")).hexdigest()
    return f"sha256::{digest}"


def load_completed_keys(output_path: Path) -> set[str]:
    """
    Return keys of the rows from output_path that have been processed already.

    A row counts as done iff:

    1. it has a non-null ``output`` (that is, inference produced text), and
    2. no parser tagged the row, ``is_parse_successful: false``.

    Rows where ``output is None`` and rows that the parser tagged,
    ``is_parse_successful: false`` (truncation, missing tags, out-of-range
    values, etc.), are not considered done, so that the next inference pass
    queries them again. Any non-null output is "done" if there is no field for
    ``is_parse_successful``. Skip malformed lines of text, but issue a warning.

    Parameters
    ----------
    output_path : Path
        file path to the file containing output rows

    Returns
    -------
    set of str
        strings for the rows' IDs (which must be unique)
    """
    completed: set[str] = set()
    if not output_path.exists():
        return completed
    # Use file iteration rather than ``str.splitlines``: generated outputs can
    # contain U+2028 / U+2029, which ``splitlines`` treats as line breaks and
    # which would shatter a single JSONL record into multiple un-parseable
    # fragments.
    with output_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    "Skipping malformed line number %d in %s",
                    line_num,
                    output_path,
                )
                continue
            if row.get("output") is None:
                continue
            # Test against "is False" explicitly so that if the field for
            # "is_parse_successful" is missing, then the conditional statement
            # never executes the continue statement.
            if row.get("is_parse_successful") is False:
                continue
            completed.add(row_key(row))
    return completed
