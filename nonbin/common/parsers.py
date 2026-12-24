#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This module provides structures for determining whether a row is parseable or
(on the contrary) should trigger a retry at generating something parseable.

A parser is any Callable that takes a candidate output row dict and returns
a :class:`ParseResult` describing whether the row is usable. The shared LiteLLM
inference client, ``common/inference.py``, calls the parser after each attempt
at generating a parseable output; a return with ``ok=False`` triggers retrying
from a modified seed for the random sampling (and optionally raising
``max_output_tokens`` if the previous attempt got truncated).

Each experiment's YAML key ``inference.parser`` should specify the parser as
``<module.path>:<func_name>``. The present module can then load the parser as
a Callable via :func:`load_parser`.

Beware of the following requirements: the parser should strive to avoid
performing input/output, spawning threads, or mutating global state. The input
is the candidate row dict, which must include entries ``output: str | None``,
``model: str``, ``max_tokens_reached: bool``, plus arbitrary input fields that
the inference script preserved from the input row. The parser is responsible
for handling ``output is None``, returning ``ok=False, error="output is null"``
in such cases, without relying on the inference backend to handle null outputs.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import importlib
from typing import Callable, NamedTuple, Optional


class ParseResult(NamedTuple):
    """
    Stores the results of running a parser on an input row.

    Attributes
    ----------
    ok : bool
        flag for whether the input row parsed cleanly and is safe to keep;
        set to False to signal to the inference backend to retry the row
        (up to ``--max-parse-retries``)
    error : str, optional
        short, human-readable explanation when ``ok=False``; ``None`` otherwise
        (also stored as ``parse_error`` on the stored parsed row)
    extras : dict, optional
        additional parsed fields that the inference backend should merge onto
        the stored parsed row (an example of such a dict of extras could be
        ``{"rating": 3, "confidence": 0.7, "confidence_raw": 700}``)
    """

    ok: bool
    error: Optional[str]
    extras: Optional[dict] = None


# Type alias for the parser converted into a Callable.
ParserFn = Callable[[dict], ParseResult]


def load_parser(spec: str) -> ParserFn:
    """
    Makes a Callable from a string spec specifying ``"module.path:func_name"``.

    Parameters
    ----------
    spec : str
        ``module.path:func_name`` (for example, for HelpSteer2 this could be
        ``helpsteer2.pipeline.parse_results:parse_row_for_inference``)

    Returns
    -------
    ParserFn
        the Callable which takes a dict as input and outputs a ParseResult
    """
    if ":" not in spec:
        raise ValueError(
            f"Parser spec must be 'module.path:func_name', not {spec!r}",
        )
    module_path, func_name = spec.split(":", 1)
    module_path = module_path.strip()
    func_name = func_name.strip()
    if not module_path or not func_name:
        raise ValueError(
            f"Parser spec must be 'module.path:func_name', not {spec!r}",
        )
    module = importlib.import_module(module_path)
    fn = getattr(module, func_name)
    if not callable(fn):
        raise TypeError(
            f"Parser {spec!r} resolved to a non-callable, typed {type(fn)!r}",
        )
    return fn
