#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Functions to clean up line separators for JSONL.

A JSONL record is supposed to occupy exactly one physical line so downstream
tools can parse it by splitting on ``\\n``. JSON itself, however, permits the
Unicode code points U+2028 (LINE SEPARATOR) and U+2029 (PARAGRAPH SEPARATOR)
to appear unescaped inside string values; Python's :meth:`str.splitlines` and
many text editors and some JavaScript JSON parsers treat those code points as
line terminators.

:func:`dumps_clean` serializes one object to a single line that is safe against
this hazard. :func:`write` appends one object + ``\\n`` to an open text
file. Always use these instead of calling :func:`json.dumps` directly when
producing JSONL.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import json
from typing import Any, TextIO

# U+2028 and U+2029 are valid inside JSON strings but act as line terminators
# in Python (str.splitlines), editors, and JavaScript. Escape them so that
# one logical JSON record is always one physical ``\n``-terminated line.
_LINE_SEP_ESCAPES: dict[int, str] = {
    0x2028: "\\u2028",
    0x2029: "\\u2029",
}


def dumps_clean(obj: Any) -> str:
    """
    Serialize ``obj`` to a single JSONL line (with no trailing newline).

    Parameters
    ----------
    obj : JSON object
        object to serialize into a single, properly formatted JSONL line

    Returns
    -------
    str
        single JSONL line with no trailing newline
    """
    # Use ``ensure_ascii=False`` to keep human-readable Unicode, but escape
    # U+2028/U+2029 so the result does not embed any of these line-terminator
    # characters unescaped.
    return json.dumps(obj, ensure_ascii=False).translate(_LINE_SEP_ESCAPES)


def write(fp: TextIO, obj: Any) -> None:
    """
    Append ``obj`` as one JSONL record (a single line + ``\\n``) to ``fp``.

    Parameters
    ----------
    fp : TextIO
        file handle to which obj gets appended
    obj : JSON object
        object to append to fp

    Returns
    -------
    None
    """
    fp.write(dumps_clean(obj))
    fp.write("\n")
