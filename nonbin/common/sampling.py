"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This module normalizes the parameters in sampling for inference backends.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from collections.abc import Mapping
from typing import Any


def canonicalize_sampling(sampling: Mapping[str, Any]) -> dict[str, Any]:
    """
    Set max_output_tokens via either ``max_output_tokens`` or ``max_tokens``.

    Parameters
    ----------
    sampling : Mapping keyed by strings
        a dictionary or other mapping containing either ``max_output_tokens``
        or ``max_tokens`` (or neither) as one of the keys

    Returns
    -------
    dict
        sampling with its entry for "max_tokens" moved to "max_output_tokens"
        if the former entry exists
    """
    normalized = dict(sampling)
    if "max_output_tokens" in normalized and "max_tokens" in normalized:
        raise ValueError(
            "sampling cannot contain both 'max_output_tokens' and "
            "'max_tokens'.",
        )
    if "max_tokens" in normalized:
        normalized["max_output_tokens"] = normalized.pop("max_tokens")
    return normalized


def sampling_for_api(
    sampling: Mapping[str, Any],
    *,
    responses: bool,
) -> dict[str, Any]:
    """
    Translate canonical sampling parameters to the selected API schema.

    Parameters
    ----------
    sampling : Mapping keyed by strings
        a dictionary or other mapping containing either ``max_output_tokens``
        or ``max_tokens`` (or neither) as one of the keys
    responses : bool
        flag for whether to use OpenAI's Responses API (False for using instead
        OpenAI's Chat Completions API)

    Returns
    -------
    dict
        sampling with its entry for "max_output_tokens" moved to "max_tokens"
        if the former entry exists and responses is False or with "max_tokens"
        moved to "max_output_tokens" if the former entry exists and responses
        is True
    """
    requests_sampling = canonicalize_sampling(sampling)
    if not responses and "max_output_tokens" in requests_sampling:
        requests_sampling["max_tokens"] = requests_sampling.pop(
            "max_output_tokens",
        )
    return requests_sampling


def max_output_tokens_from_config(
    inference_cfg: Mapping[str, Any],
    *,
    default: Any = None,
) -> Any:
    """
    Get a max num of output tokens, either "max_output_tokens" or "max_tokens".

    Parameters
    ----------
    inference_cfg : Mapping keyed by strings
        dictionary or other mapping containing either ``max_output_tokens`` or
        ``max_tokens`` (or neither) as one of the keys
    default : Any
        value returned when inference_cfg has no entry for either
        ``max_output_tokens`` or ``max_tokens``

    Returns
    -------
    type of inference_cfg["max_output_tokens"] or inference_cfg["max_tokens"]
        value of either inference_cfg["max_output_tokens"]
        or inference_cfg["max_tokens"]
    """
    if "max_output_tokens" in inference_cfg and "max_tokens" in inference_cfg:
        raise ValueError(
            "inference config cannot contain both 'max_output_tokens' and "
            "'max_tokens'.",
        )
    if "max_output_tokens" in inference_cfg:
        return inference_cfg["max_output_tokens"]
    if "max_tokens" in inference_cfg:
        return inference_cfg["max_tokens"]
    return default
