#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This script reads prompts from a JSONL file (each row must contain a field,
``prompt``), runs them concurrently through LiteLLM with rate-limiting,
exponential backoff retries (via tenacity), and writes results to another JSONL
file.

Each output row preserves all input fields and adds at least the following:
  - ``output``: the model's text response (or ``null`` if all retries failed)
  - ``model``: the model name used for inference

Resume by default: if the output file already exists, completed rows are loaded
(keyed by ``id`` if present, otherwise by SHA-256 of ``prompt``). Inputs that
are already complete are skipped; rows with ``output: null`` or
``is_parse_successful: false`` (failed last time) are retried. The output is
opened in append mode so in-progress runs are never silently truncated.

Pass ``--overwrite`` to force running from scratch.

Sampling specifications (``--temperature``, ``--top-p``, ``--seed``, and
``--max-output-tokens``) are optional and forwarded only when set explicitly
(or with defaults for the vLLM backend), except for seed, which defaults to the
number of retries for any parse-driven retries when not set explicitly.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from litellm import acompletion, aresponses
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)
from tqdm.asyncio import tqdm_asyncio

_THIS_DIR = Path(__file__).resolve().parent
_ANCHOR = _THIS_DIR.parent
if str(_ANCHOR) not in sys.path:
    sys.path.insert(0, str(_ANCHOR))

import common.env  # noqa: E402,F401  — load .env into os.environ on import
from common import jsonl as _jsonl  # noqa: E402
from common.parsers import ParserFn, load_parser  # noqa: E402
from common.resume import load_completed_keys, row_key  # noqa: E402
from common.sampling import (  # noqa: E402
    canonicalize_sampling,
    sampling_for_api,
)

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Rate limiter for max queries-per-second (QPS), excepting tenacity retries.

    Methods
    -------
    __init__
        initializes an instance of RateLimiter with a given maximum QPS
    acquire
        acquires a lock that enforces the rate limit for a single iteration
    """

    def __init__(self, qps: float) -> None:
        """
        Initialize an instance of RateLimiter with a given maximum QPS.

        Parameters
        ----------
        qps : float
            maximum queries per second to enforce in the rate limiting

        Returns
        -------
        None
        """
        self._interval = 1.0 / qps
        self._lock = asyncio.Lock()
        self._last: float = 0.0

    async def acquire(self) -> None:
        """
        Acquire a lock that enforces the rate limit for a single iteration.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        async with self._lock:
            now = time.monotonic()
            wait = self._last + self._interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()


@retry(
    reraise=True,
    stop=stop_after_attempt(10),
    wait=wait_random_exponential(min=1, max=60),
    retry=retry_if_exception_type(Exception),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _call_completion(
    litellm_model: str,
    prompt: str,
    sampling: dict,
    api_key: str | None,
    base_url: str | None,
    responses: bool | None,
):
    """
    Query a model once, with retries and exponential backoff.

    Parameters
    ----------
    litellm_model : str
        name of the model for LiteLLM
    prompt : str
        query to the model
    sampling : dict
        dictionary specifying parameters for sampling in the LLM, such as
        ``temperature``, ``top_p``, ``max_output_tokens`` (or the legacy name,
        ``max_tokens``), and ``seed`` (the seed for the pseudorandom number
        generator)
    api_key : str, optional
        secret key used for accessing the model via an API (if None, then use
        the provider's default)
    base_url : str, optional
        URL for accessing the model
    responses : bool, optional
        set to True to use OpenAI's Responses API rather than OpenAI's Chat
        Completions API

    Returns
    -------
    LiteLLM object for completion or responses
        the return from LiteLLM's acompletion or aresponses
    """
    provider_kwargs = {}
    if api_key:
        provider_kwargs["api_key"] = api_key
    if base_url:
        provider_kwargs["base_url"] = base_url
    # Note that bool(None) is False in the following.
    request_sampling = sampling_for_api(sampling, responses=bool(responses))

    if responses:
        return await aresponses(
            model=litellm_model,
            input=prompt,
            # Tenacity owns transport retries so behavior remains consistent
            # across LiteLLM providers.
            num_retries=0,
            **provider_kwargs,
            **request_sampling,
        )
    else:
        return await acompletion(
            model=litellm_model,
            messages=[{"role": "user", "content": prompt}],
            # Tenacity owns transport retries so behavior remains consistent
            # across LiteLLM providers.
            num_retries=0,
            **provider_kwargs,
            **request_sampling,
        )


async def _attempt_one_inference(
    model: str,
    litellm_model: str,
    row: dict,
    sampling: dict,
    api_key: str | None,
    base_url: str | None,
    responses: bool | None,
) -> dict:
    """
    Run one inference attempt and return the candidate row dict.

    This function catches errors from the API backend. This function does not
    catch outputs that fail to parse properly, which is independent of network
    transport errors. Tenacity already retries when there are transport errors,
    inside :func:`_call_completion`; if tenacity still raises an exception
    after exhausting backoff, the present function returns the row as
    ``output=None`` and ``max_tokens_reached=False``.

    Parameters
    ----------
    model : str
        name of the model
    litellm_model : str
        name of the model for LiteLLM
    row : dict
        example from the data to be processed, with an entry for the prompt
    sampling : dict
        dictionary specifying parameters for sampling in the LLM, such as
        ``temperature``, ``top_p``, ``max_output_tokens`` (or the legacy name,
        ``max_tokens``), and ``seed`` (the seed for the pseudorandom number
        generator)
    api_key : str, optional
        secret key used for accessing the model via an API (if None, then use
        the provider's default)
    base_url : str, optional
        URL for accessing the model
    responses : bool, optional
        set to True to use OpenAI's Responses API rather than OpenAI's Chat
        Completions API

    Returns
    -------
    dict
        updated row, containing all the entries for the original row, with
        entries appended for the (possibly updated) ``output``, ``model``, and
        ``max_tokens_reached``
    """
    max_tokens_reached = False
    try:
        completion = await _call_completion(
            litellm_model,
            row["prompt"],
            sampling,
            api_key,
            base_url,
            responses=responses,
        )
        if responses:
            # Skip past any reasoning reported.
            output = None
            for first in completion.output:
                if first.type != "reasoning":
                    output = first.content[0].text
                    break
            if completion.status == "incomplete":
                # OpenAI API incomplete_details.reason == "max_output_tokens"
                # means generation exhausted max_output_tokens — the response
                # is truncated.
                details = completion.incomplete_details
                max_tokens_reached = details.reason == "max_output_tokens"
        else:
            choice = completion.choices[0]
            output = choice.message.content
            # OpenAI-compatible finish_reason == "length" means generation was
            # cut off because we hit max_tokens — the response is truncated.
            max_tokens_reached = choice.finish_reason == "length"
    except Exception as e:
        logger.error("Inference failed for a row, with the error: %s", e)
        output = None
        max_tokens_reached = False
    return {
        **row,
        "output": output,
        "model": model,
        "max_tokens_reached": max_tokens_reached,
    }


async def _process_row(
    model: str,
    litellm_model: str,
    row: dict,
    limiter: RateLimiter,
    sampling: dict,
    api_key: str | None,
    base_url: str | None,
    responses: bool | None,
    parser: ParserFn | None = None,
    max_parse_retries: int = 0,
) -> dict:
    """
    Run inference for a single row, possibly retrying upon failure to parse.

    When ``parser`` is ``None`` this function generates the row's output only
    once. When ``parser`` is not ``None``, this function calls the parser after
    each generation of the row's output. If the parser returns ``ok=False``,
    this function changes the ``seed`` for the random number generator in
    sampling and, if the previous attempt hit ``max_tokens_reached``, raises
    any given ``max_output_tokens`` by 1.5x. Such a retry can happen at most
    ``max_parse_retries`` times. The result of the final attempt — success or
    failure — gets stored in the output row dict under the entries,
    ``is_parse_successful``, ``parse_error``, and ``attempts``. Any value for
    an entry, ``extras``, gets merged key-by-key into the returned dict, too.

    Parameters
    ----------
    model : str
        name of the model
    litellm_model : str
        name of the model for LiteLLM
    row : dict
        example from the data to be processed, with an entry for the prompt
    limiter : RateLimiter
        rate limiter enforcing a max queries-per-second
    sampling : dict
        dictionary specifying parameters for sampling in the LLM, such as
        ``temperature``, ``top_p``, ``max_output_tokens`` (or the legacy name,
        ``max_tokens``), and ``seed`` (the seed for the pseudorandom number
        generator)
    api_key : str, optional
        secret key used for accessing the model via an API (if None, then use
        the provider's default)
    base_url : str, optional
        URL for accessing the model
    responses : bool, optional
        set to True to use OpenAI's Responses API rather than OpenAI's Chat
        Completions API
    parser : ParserFn, optional
        callable loaded by ``common/parsers.py``
    max_parse_retries : int, optional
        maximum number of times to retry in attempt to generate an output of
        inference that parses properly (defaults to 0)

    Returns
    -------
    dict
        result of inference on ``row``
    """
    await limiter.acquire()
    candidate = await _attempt_one_inference(
        model,
        litellm_model,
        row,
        sampling,
        api_key,
        base_url,
        responses=responses,
    )

    if parser is None:
        return candidate

    result = parser(candidate)
    attempts = 1
    # ``per_row_sampling`` starts as a shallow copy so we can bump seed
    # and max_output_tokens per row without disturbing the shared dict.
    per_row_sampling = canonicalize_sampling(sampling)
    base_seed = per_row_sampling.get("seed", 0)

    while not result.ok and attempts <= max_parse_retries:
        # Bump seed deterministically so each attempt yields a different sample
        # while keeping the run fully reproducible.
        per_row_sampling["seed"] = base_seed + attempts
        # Only raise max_output_tokens when the previous attempt got truncated.
        if (
            candidate.get("max_tokens_reached")
            and "max_output_tokens" in per_row_sampling
        ):
            current = int(per_row_sampling["max_output_tokens"])
            per_row_sampling["max_output_tokens"] = -(
                -current * 3 // 2
            )  # ceil(1.5 * current)
        await limiter.acquire()
        candidate = await _attempt_one_inference(
            model,
            litellm_model,
            row,
            per_row_sampling,
            api_key,
            base_url,
            responses=responses,
        )
        result = parser(candidate)
        attempts += 1

    candidate["is_parse_successful"] = bool(result.ok)
    candidate["parse_error"] = result.error
    candidate["attempts"] = attempts
    if result.extras:
        candidate.update(result.extras)
    return candidate


async def run(
    input_path: Path,
    output_path: Path,
    model: str,
    qps: float,
    api_key: str | None,
    base_url: str | None,
    responses: bool | None,
    sampling: dict,
    litellm_model: str | None = None,
    overwrite: bool = False,
    max_examples: int = -1,
    parser: ParserFn | None = None,
    max_parse_retries: int = 0,
) -> None:
    """
    Run inference over all prompts in ``input_path``.

    The inference defaults to resuming from the results of prior runs. Setting
    ``overwrite=True`` overrides this default to run from scratch.

    Parameters
    ----------
    input_path : Path
        path to the file containing the prompts to process
    output_path : Path
        path to the file for writing out the outputs
    model : str
        name of the model
    qps : float
        maximum number of queries per second
    api_key : str, optional
        key for processing with an API
    base_url : str, optional
        URL for accessing the host which can conduct inference
    responses : bool, optional
        set to True to use OpenAI's Responses API rather than OpenAI's Chat
        Completions API
    sampling : dict
        dictionary specifying parameters for sampling in the LLM, such as
        ``temperature``, ``top_p``, ``max_output_tokens`` (or the legacy name,
        ``max_tokens``), and ``seed`` (the seed for the pseudorandom number
        generator)
    litellm_model : str, optional
        name of the model for LiteLLM (when omitted, the present function
        prefixes the bare model name with 'openai/' to obtain ``litellm_model``
        whenever ``base_url`` is not None; if ``base_url`` is None, the present
        function uses the bare model name for ``litellm_model``)
    overwrite : bool, optional
        set to True to replace the results of previous runs, conducting
        inference on all prompts in the input file, whether or not earlier runs
        already processed any; the default setting of False resumes from
        whatever is stored on disk rather than overwriting
    max_examples : int, optional
        maximum number of examples from the input file to consider, independent
        of whether the processing will be resuming or overwriting; when set to
        0 or -1 (the default) the maximum is taken to be however many examples
        there are in the full file
    parser : ParserFn, optional
        callable loaded by ``common/parsers.py``
    max_parse_retries : int, optional
        maximum number of times to retry in attempt to generate an output of
        inference that parses properly (defaults to 0)

    Returns
    -------
    None
    """
    # Use file iteration rather than ``str.splitlines``: prompts can contain
    # U+2028 / U+2029, which ``splitlines`` treats as line breaks and which
    # would shatter a single JSONL record into multiple un-parseable fragments.
    with input_path.open("r", encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]
    if max_examples >= 1:
        if len(all_rows) > max_examples:
            logger.info(
                "Truncating %s to its first %d rows (from %d).",
                input_path,
                max_examples,
                len(all_rows),
            )
            all_rows = all_rows[:max_examples]
    logger.info("Loaded %d prompts from %s.", len(all_rows), input_path)

    if overwrite and output_path.exists():
        logger.info("--overwrite is set; replacing %s.", output_path)
        output_path.unlink()

    completed_keys = load_completed_keys(output_path)
    pending_rows = [r for r in all_rows if row_key(r) not in completed_keys]

    logger.info(
        "Resume: %d/%d already complete in %s; processing %d new.",
        len(all_rows) - len(pending_rows),
        len(all_rows),
        output_path,
        len(pending_rows),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not pending_rows:
        logger.info("There is nothing to do.")
        return

    route_model = litellm_model or (f"openai/{model}" if base_url else model)
    limiter = RateLimiter(qps)

    tasks = [
        _process_row(
            model,
            route_model,
            row,
            limiter,
            sampling,
            api_key,
            base_url,
            responses=responses,
            parser=parser,
            max_parse_retries=max_parse_retries,
        )
        for row in pending_rows
    ]
    results = await tqdm_asyncio.gather(*tasks, desc="Inference", unit="req")

    with output_path.open("a", encoding="utf-8") as f:
        for r in results:
            _jsonl.write(f, r)
    logger.info("Appended %d results to %s.", len(results), output_path)


def _build_sampling(args: argparse.Namespace) -> dict:
    """
    Collect into a single dict the command-line options that were specified.

    Parameters
    ----------
    args : Namespace
        command-line options and their settings

    Returns
    -------
    dict
        dictionary mapping command-line options to their corresponding values

    _N.B._: This function preserves the default by omitting any dict key when
    there is no corresponding command-line option specified explicitly.
    """
    sampling: dict = {}
    if args.temperature is not None:
        sampling["temperature"] = args.temperature
    if args.top_p is not None:
        sampling["top_p"] = args.top_p
    max_output_tokens = getattr(args, "max_output_tokens", None)
    legacy_max_tokens = getattr(args, "max_tokens", None)
    if max_output_tokens is not None and legacy_max_tokens is not None:
        raise ValueError(
            "Arguments should not contain both 'max_output_tokens' and "
            "the legacy 'max_tokens'.",
        )
    if max_output_tokens is None:
        max_output_tokens = legacy_max_tokens
    if max_output_tokens is not None:
        sampling["max_output_tokens"] = max_output_tokens
    if args.seed is not None:
        sampling["seed"] = args.seed
    return sampling


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Input JSONL."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output JSONL."
    )
    parser.add_argument(
        "--model",
        default="claude-5-5-haiku",
        help="Bare model name written to output rows.",
    )
    parser.add_argument(
        "--litellm-model",
        default=None,
        help=(
            "LiteLLM provider/model route, such as openai/model-name, "
            "meta/model-name, or hosted_vllm/model-name. Defaults to --model "
            "(with 'openai/' prepended if --base-url is set)."
        ),
    )
    parser.add_argument(
        "--qps",
        type=float,
        default=3.0,
        help="Maximum number of queries per second.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional provider API base URL.",
    )
    parser.add_argument("--responses", dest="responses", action="store_true")
    parser.set_defaults(responses=False)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("LLAMA_API_KEY", ""),
        help="API key (defaults to $LLAMA_API_KEY).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (forwarded only if set explicitly).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top-p (forwarded only if set explicitly).",
    )
    parser.add_argument(
        "--max-output-tokens",
        "--max-tokens",
        dest="max_output_tokens",
        type=int,
        default=None,
        help=(
            "Maximum number of generated tokens, including reasoning tokens. "
            "--max-tokens is a legacy alias."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=("Seed for generating random numbers in the LLM's sampling."),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete the output file and run from scratch. "
            "Without this flag, runs resume by default."
        ),
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=-1,
        help=(
            "Truncate the input to its first max-examples rows. "
            "-1 (the default) disables truncation."
        ),
    )
    parser.add_argument(
        "--parser",
        default=None,
        help=(
            "Optional 'module.path:func_name' parser used to drive "
            "in-process retries on parse failure. When omitted, "
            "inference runs once per row with no parse-driven retry."
        ),
    )
    parser.add_argument(
        "--max-parse-retries",
        type=int,
        default=5,
        help=(
            "Maximum number of additional attempts at inference "
            "when the parser reports failure. 0 disables in-process retries. "
            "This option is ignored when --parser is not set."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser_fn = load_parser(args.parser) if args.parser else None

    asyncio.run(
        run(
            input_path=args.input,
            output_path=args.output,
            model=args.model,
            qps=args.qps,
            api_key=args.api_key,
            base_url=args.base_url,
            responses=args.responses,
            sampling=_build_sampling(args),
            litellm_model=args.litellm_model,
            overwrite=args.overwrite,
            max_examples=args.max_examples,
            parser=parser_fn,
            max_parse_retries=args.max_parse_retries,
        )
    )


if __name__ == "__main__":
    main()
