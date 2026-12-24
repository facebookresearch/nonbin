#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This module can write out scripts for launching API calls and includes helpers.

``common/submit.py`` calls :func:`emit_launchers` after resolving the
experiment yaml's ``inputs:`` and before dispatching inference with APIs,
writing out to a file, ``<workspace>/runs/<experiment>/run.sh``. This latter
bash script conducts inference for every pair of model and input file of
prompts and responses.

Local vLLM models are managed directly by :mod:`common.local_vllm`, with no
need for generating a launcher.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import logging
import stat
from pathlib import Path

from common.paths import nonbin_relative
from common.sampling import max_output_tokens_from_config

logger = logging.getLogger(__name__)

_ANCHOR: Path = Path(__file__).resolve().parent.parent


def safe_model_name(model: str) -> str:
    """
    Clean up the name of the model (convert slashes and spaces to underscores).

    Parameters
    ----------
    model : str
        name of the model

    Returns
    -------
    str
        cleaned name of the model
    """
    return model.replace("/", "_").replace(" ", "_")


def extract_model_names(cfg: dict) -> list[str]:
    """
    Normalize entries in ``cfg["models"]`` to strings.

    Entries for ``models`` in config dicts are either lists of strings or lists
    of dictionaries for the API backend and are lists of dicts for the vLLM
    backend. This function returns a list of str-valued names of the models,
    discarding any entries from the dicts that specify parameters for inference
    (such as settings for resource usage).

    Parameters
    ----------
    cfg : dict
        dictionary containing an entry for "models", whose associated value
        must be either a list of strings of names of models or a list of dicts,
        each of which must include an entry, "name", specifying the name of the
        model as a string

    Returns
    -------
    list of str
        list of names of models
    """
    names: list[str] = []
    for entry in cfg["models"]:
        if isinstance(entry, str):
            names.append(entry)
        elif isinstance(entry, dict):
            if "name" in entry:
                names.append(str(entry["name"]))
            else:
                raise ValueError(
                    f"Model entry is missing an entry 'name': {entry!r}",
                )
        else:
            raise TypeError(
                "Entries for 'models' must be str or dict,"
                + f" not {type(entry)!r}",
            )
    return names


def normalize_models(cfg: dict) -> list[dict]:
    """
    Normalize entries in ``cfg["models"]`` entries to dictionaries.

    Entries for ``models`` in config dicts are either lists of strings or lists
    of dictionaries for the API backend and are lists of dicts for the vLLM
    backend. This function returns a list of dicts, each with an entry, "name",
    specifying the name of a model. Existing entries in the dictionaries stay
    unchanged, except possibly for "gpu_ids", for which any provided value gets
    converted to a list of ints (and defaults get inserted as appropriate).
    This function also checks that the entry, "gpu_ids", for vLLM is
    appropriate and commensurate with the entry, "tensor_parallel_size".

    Parameters
    ----------
    cfg : dict
        dictionary containing an entry for "models", whose associated value
        must be either a list of strings of names of models or a list of dicts,
        each of which must include an entry, "name", specifying the name of the
        model as a string; for vLLM, the associated value must be a list of
        dicts containing not only an entry, "name", but also an entry,
        "tensor_parallel_size"

    Returns
    -------
    list of dicts
        list of configurations
    """
    # Read out which is the backend.
    backend = cfg.get("backend", "api")
    # Set which entries are required for the vLLM backend.
    required_vllm = ("name", "tensor_parallel_size")

    normalized: list[dict] = []
    for entry in cfg["models"]:
        if isinstance(entry, str):
            entry_dict: dict = {"name": entry}
        elif isinstance(entry, dict):
            entry_dict = dict(entry)
        else:
            raise TypeError(
                "Entries for 'models' must be str or dict,"
                + f" not {type(entry)!r}",
            )

        if backend == "vllm":
            missing = [k for k in required_vllm if k not in entry_dict]
            if missing:
                raise ValueError(
                    f"vLLM model {entry_dict.get('name', entry_dict)!r} is "
                    f"missing required field(s): {missing}",
                )
            tp = int(entry_dict["tensor_parallel_size"])
            if tp < 1:
                raise ValueError(
                    f"vLLM model {entry_dict['name']!r}: "
                    f"tensor_parallel_size must be positive, not {tp}",
                )
            gpu_ids = entry_dict.get("gpu_ids", list(range(tp)))
            if not isinstance(gpu_ids, list):
                raise TypeError(
                    f"vLLM model {entry_dict['name']!r}: "
                    "gpu_ids must be a list",
                )
            gpu_ids = [int(gpu_id) for gpu_id in gpu_ids]
            if len(gpu_ids) != tp or len(set(gpu_ids)) != len(gpu_ids):
                raise ValueError(
                    f"vLLM model {entry_dict['name']!r}: gpu_ids must contain "
                    f"exactly {tp} unique entries",
                )
            if any(gpu_id < 0 for gpu_id in gpu_ids):
                raise ValueError(
                    f"vLLM model {entry_dict['name']!r}: "
                    "gpu_ids cannot be negative",
                )
            entry_dict["gpu_ids"] = gpu_ids

        normalized.append(entry_dict)
    return normalized


def _sampling_flags(inference_cfg: dict) -> list[str]:
    """
    Return CLI flags for parameters of sampling set in ``inference_cfg``.

    Parameters
    ----------
    inference_cfg : dict
        dictionary that can set parameters for LLMs' sampling

    Returns
    -------
    list of str
        flags for parameters and the values for their settings
    """
    flags: list[str] = []
    if "temperature" in inference_cfg:
        flags += ["--temperature", str(inference_cfg["temperature"])]
    if "top_p" in inference_cfg:
        flags += ["--top-p", str(inference_cfg["top_p"])]
    max_output_tokens = max_output_tokens_from_config(inference_cfg)
    if max_output_tokens is not None:
        flags += ["--max-output-tokens", str(max_output_tokens)]
    if "seed" in inference_cfg:
        flags += ["--seed", str(inference_cfg["seed"])]
    return flags


def _retry_flags(inference_cfg: dict) -> list[str]:
    """
    Return CLI flags for parameters of retrying in ``inference_cfg``.

    Parameters
    ----------
    inference_cfg : dict
        dictionary that can set parameters for retrying inference

    Returns
    -------
    list of str
        flags for parameters and the values for their settings
    """
    flags: list[str] = []
    parser_spec = inference_cfg.get("parser")
    if not parser_spec:
        return flags
    flags += ["--parser", str(parser_spec)]
    if "max_parse_retries" in inference_cfg:
        flags += [
            "--max-parse-retries",
            str(inference_cfg["max_parse_retries"]),
        ]
    return flags


def _rel_to_nonbin(p: Path) -> str:
    """
    Render a path as nonbin-relative when inside nonbin and absolute otherwise.

    Parameters
    ----------
    p : Path
        file path

    Returns
    -------
    str
        Path p converted to a string
    """
    try:
        return str(p.resolve().relative_to(_ANCHOR))
    except ValueError:
        return str(p.resolve())


def _write_api_run_sh(
    path: Path,
    run_dir: Path,
    input_files: list[Path],
    outputs_dir_rel: str,
    max_examples: int,
    models: list[dict],
    inference_cfg: dict,
    overwrite: bool = False,
) -> None:
    """
    Make a bash script for the API backend: 1 code block per model x inputfile.

    Parameters
    ----------
    path : Path
        file path to the script being written
    run_dir : Path
        file path to the directory that should contain logs
    input_files : list of Path
        file paths to the files containing inputs for inference
    outputs_dir_rel : str
        name of the directory to contain the output files
    max_examples : int
        maximum number of examples on which to conduct inference
    models : list of dicts
        dictionaries, each of which specifies the name of the associated model
        and optionally its LiteLLM counterpart
    inference_cfg : dict
        dictionary that can set parameters for inference
    overwrite : bool, optional
        set to True to overwrite existing output files or to False to append
        instead

    Returns
    -------
    None
    """
    rel_run = run_dir.relative_to(_ANCHOR)
    qps = float(inference_cfg.get("qps", 3.0))
    api_key_env = inference_cfg.get("api_key_env")
    base_url = inference_cfg.get("base_url")
    sampling = _sampling_flags(inference_cfg)
    retry_flags = _retry_flags(inference_cfg)

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# Generated by common/launchers.py — "
        "do not hand-edit unless you mean it.",
        "set -euo pipefail",
        "",
        f"mkdir -p {rel_run}/logs",
    ]
    if api_key_env:
        lines[4:4] = [f': "${{{api_key_env}:?{api_key_env} must be set}}"', ""]
    for model in models:
        name = str(model["name"])
        lines.append(f"mkdir -p {outputs_dir_rel}/{safe_model_name(name)}")
    lines.append("")

    for model in models:
        name = str(model["name"])
        litellm_model = str(model.get("litellm_model", f"meta/{name}"))
        safe_name = safe_model_name(name)
        for input_file in input_files:
            rel_input = _rel_to_nonbin(input_file)
            stem = Path(input_file).stem
            basename = Path(input_file).name
            log_file = f"{rel_run}/logs/{safe_name}__{stem}.log"
            cmd_lines = [
                f'echo "==> {name} / {stem}"',
                "python common/inference.py \\",
                f"  --input {rel_input} \\",
                f"  --output {outputs_dir_rel}/{safe_name}/{basename} \\",
                f"  --model {name} \\",
                f"  --litellm-model {litellm_model} \\",
                f"  --qps {qps} \\",
                f"  --max-examples {max_examples} \\",
            ]
            if base_url:
                cmd_lines.append(f"  --base-url {base_url} \\")
            cmd_lines.append("  --responses \\")
            if api_key_env:
                cmd_lines.append(f'  --api-key "${{{api_key_env}}}" \\')
            if overwrite:
                cmd_lines.append("  --overwrite \\")
            # Insert sampling flags before the final tee line.
            for i in range(0, len(sampling), 2):
                cmd_lines.append(f"  {sampling[i]} {sampling[i + 1]} \\")
            # Same for the parser-retry flags (no-ops when omitted).
            for i in range(0, len(retry_flags), 2):
                cmd_lines.append(
                    f"  {retry_flags[i]} {retry_flags[i + 1]} \\",
                )
            cmd_lines.append(f"  2>&1 | tee {log_file}")
            cmd_lines.append("")
            lines.extend(cmd_lines)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(
        path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )


def emit_launchers(
    run_dir: Path,
    cfg: dict,
    input_files: list[Path],
    overwrite: bool = False,
) -> None:
    """
    Make a bash script for the API backend: 1 code block per model x inputfile.

    Parameters
    ----------
    run_dir : Path
        file path to the directory that should contain logs, outputs in "raw",
        and the script written by the present function
    cfg : dict
        dictionary that must contain an entry, "name", specifying the name of
        the experiment dir (such as the name of a model the experiment uses)
        and "models", specifying the models to consider; the present function
        will also use entries for "backend", "inference", and "max_examples"
        rather than defaults if the dictionary provides values for such entries
    input_files : list of Path
        file paths to the files containing inputs for inference
    overwrite : bool, optional
        set to True to overwrite existing output files or to False to append
        instead

    Returns
    -------
    None

    _N.B._: This function supports only the ``api`` backend. For executing
    vLLM locally, use :func:`common.local_vllm.run_local_vllm`.
    """
    backend = cfg.get("backend", "api")
    models = normalize_models(cfg)
    inference_cfg = cfg.get("inference", {}) or {}

    if "outputs_dir" in cfg:
        raise ValueError(
            "The experiment YAML sets 'outputs_dir:'; but this field "
            "gets determined by 'workspace:' and 'name:'. Remove the "
            "outputs_dir line from the YAML file.",
        )
    if "name" not in cfg:
        raise ValueError("The experiment YAML contains no entry for 'name:'.")
    outputs_dir_rel = str(nonbin_relative(run_dir / "raw"))
    # For max_examples, `-1` refers to the full file; any positive integer
    # specifies the maximum possible number of rows to consider.
    max_examples = int(cfg.get("max_examples", -1))

    if backend != "api":
        raise ValueError(
            f"Launcher generation is for backend 'api' only, not {backend!r}.",
        )
    else:
        _write_api_run_sh(
            path=run_dir / "run.sh",
            run_dir=run_dir,
            input_files=input_files,
            outputs_dir_rel=outputs_dir_rel,
            max_examples=max_examples,
            models=models,
            inference_cfg=inference_cfg,
            overwrite=overwrite,
        )
        logger.info("Wrote %s", run_dir / "run.sh")
