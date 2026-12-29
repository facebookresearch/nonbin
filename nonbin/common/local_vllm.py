#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Runs experiments entirely on the current host via vLLM.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import fcntl
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.launchers import normalize_models, safe_model_name
from common.sampling import max_output_tokens_from_config

logger = logging.getLogger(__name__)

_ANCHOR = Path(__file__).resolve().parent.parent


def _server_command(model: dict, port: int | str) -> list[str]:
    """
    Construct the command for launching a vLLM server on the localhost.

    Parameters
    ----------
    model : dict
        dictionary with entries for the ``name``, ``tensor_parallel_size``,
        and (optionally) ``max_model_len``, ``gpu_memory_utilization``, and the
        ``enforce_eager`` flag of the LLM
    port : int or str
        number of the port to which the vLLM server listens (or "<RANDOM>")

    Returns
    -------
    list of str
        words in the command
    """
    vllm_executable = shutil.which("vllm")
    if vllm_executable is None:
        raise RuntimeError(
            "The executable for 'vllm' could not be found.",
        )
    # Collect together the words in the command.
    command = [
        vllm_executable,
        "serve",
        str(model["name"]),
        "--tensor-parallel-size",
        str(model["tensor_parallel_size"]),
        "--max-model-len",
        str(model.get("max_model_len", 8192)),
        "--gpu-memory-utilization",
        str(model.get("gpu_memory_utilization", 0.92)),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
    ]
    if model.get("enforce_eager", False):
        command.append("--enforce-eager")
    return command


def _inference_command(
    run_dir: Path,
    cfg: dict,
    model: dict,
    input_file: Path,
    base_url: str,
    overwrite: bool,
) -> list[str]:
    """
    Construct the command for conducting inference with a local vLLM server.

    Parameters
    ----------
    run_dir : Path
        file path to the directory for saving results of running an experiment
    cfg : dict
        dictionary containing entries for ``max_examples`` and ``inference``,
        where the latter stores the configuration dict for inference, including
        entries for ``qps`` (queries per second), ``temperature``, ``top_p``,
        ``seed`` (the seed for the random sampling), ``parser`` (the name of
        the parser in the form, "module.path:func_name"), and
        ``max_parse_retries``
    model : dict
        dictionary containing entries ``name`` for the name of the LLM and
        (optionally) ``litellm_model`` for the name of the LLM for litellm
    input_file : Path
        file path to the JSONL file containing the inputs for inference
    base_url : str
        URL for the vLLM server (usually "http://127.0.0.1:{port_number}/v1")
    overwrite : bool
        set to True to overwrite all outputs; set to False to append instead

    Returns
    -------
    list of str
        words in the command
    """
    name = str(model["name"])
    safe = safe_model_name(name)
    # Use the configuration for inference if present; set to an empty dict that
    # will result in a reasonable default config otherwise.
    inference_cfg = cfg.get("inference", {}) or {}
    # Set the path to the file containing the output of inference.
    output = run_dir / "raw" / safe / input_file.name
    # Collect together the words in the command.
    command = [
        sys.executable,
        str(_ANCHOR / "common" / "inference.py"),
        "--input",
        str(input_file),
        "--output",
        str(output),
        "--model",
        name,
        "--litellm-model",
        str(model.get("litellm_model", f"hosted_vllm/{name}")),
        "--qps",
        str(inference_cfg.get("qps", 100.0)),
        "--base-url",
        base_url,
        "--api-key",
        "local-vllm",
        "--temperature",
        str(inference_cfg.get("temperature", 0.0)),
        "--top-p",
        str(inference_cfg.get("top_p", 1.0)),
        "--max-output-tokens",
        str(max_output_tokens_from_config(inference_cfg, default=1024)),
        "--seed",
        str(inference_cfg.get("seed", 0)),
        "--max-examples",
        str(cfg.get("max_examples", -1)),
    ]
    if overwrite:
        command.append("--overwrite")
    parser_spec = inference_cfg.get("parser")
    if parser_spec:
        command.extend(["--parser", str(parser_spec)])
        if "max_parse_retries" in inference_cfg:
            command.extend(
                [
                    "--max-parse-retries",
                    str(inference_cfg["max_parse_retries"]),
                ]
            )
    return command


def _wait_until_healthy(
    process: subprocess.Popen,
    health_url: str,
    timeout_seconds: float,
    poll_seconds: float,
) -> bool:
    """
    Waits for an HTTP server process to be ready.

    Parameters
    ----------
    process : subprocess.Popen
        server process from the module subprocess
    health_url : str
        URL to try
    timeout_seconds : float
        how many seconds to wait before giving up
    poll_seconds : float
        how long to wait between retries

    Returns
    -------
    bool
        True when ready (more precisely, upon getting a response status in the
        200s from the HTTP server); False upon timeout or failure of the server
        to start completely and stay available (never returning an HTTP status
        in the 200s prior to timing out)
    """
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            logger.error(
                "vLLM exited before becoming healthy (returned %d upon exit).",
                return_code,
            )
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if 200 <= response.status < 300:
                    return True
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(poll_seconds)
    logger.error(
        "Timed out after %.0f seconds waiting for %s",
        timeout_seconds,
        health_url,
    )
    return False


def _stop_process_group(
    process: subprocess.Popen, timeout_seconds: float
) -> None:
    """
    Kills the process group of the specified process if the leader is running.

    Parameters
    ----------
    process : subprocess.Popen
        server process from the module subprocess
    timeout_seconds : float
        how many seconds to wait before giving up on sending SIGTERM and
        escalating to sending SIGKILL

    Returns
    -------
    None
    """
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=timeout_seconds)
    except ProcessLookupError:
        # The process is gone.
        return
    except subprocess.TimeoutExpired:
        logger.warning("vLLM did not stop gracefully; sending SIGKILL.")
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            # The process is gone.
            pass
        process.wait()


def _child_environment(model: dict, local_cfg: dict) -> dict[str, str]:
    """
    Set parameters for spawning a new operating-system environment.

    Parameters
    ----------
    model : dict
        dictionary with an entry for ``gpu_ids`` giving the IDs of the GPUs
    local_cfg : dict
        dictionary with entries for ``hf_cache_dir`` and ``hf_token_env``,
        where the first specifies the path to a cache for calls to HuggingFace
        and the second specifies the name of an environment variable that gives
        the token for use on HuggingFace

    Returns
    -------
    dict
        keys are from a copy of os.environ, as well as "CUDA_VISIBLE_DEVICES"
        and "VLLM_WORKER_MULTIPROC_METHOD", and (if local_cfg includes an entry
        "hf_cache_dir") "HF_HOME", "HF_HUB_CACHE", and "TRANSFORMERS_CACHE"
        (with the latter three sharing the same root), and (when appropriate)
        "HUGGING_FACE_HUB_TOKEN"
    """
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in model["gpu_ids"])
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    cache_dir = local_cfg.get("hf_cache_dir")
    if cache_dir:
        expanded = os.path.expanduser(os.path.expandvars(str(cache_dir)))
        env["HF_HOME"] = expanded
        env["HF_HUB_CACHE"] = os.path.join(expanded, "hub")
        env["TRANSFORMERS_CACHE"] = os.path.join(expanded, "hub")

    token_env = str(local_cfg.get("hf_token_env", "HF_TOKEN"))
    # Avoid overwriting an existing entry for the HuggingFace token.
    if env.get(token_env) and not env.get("HUGGING_FACE_HUB_TOKEN"):
        env["HUGGING_FACE_HUB_TOKEN"] = env[token_env]
    return env


def run_local_vllm(
    run_dir: Path,
    cfg: dict,
    input_files: list[Path],
    target_names: list[str],
    dry_run: bool = False,
    overwrite: bool = False,
) -> int:
    """
    Run the specified vLLM models serially and return a process exit code.

    Parameters
    ----------
    run_dir : Path
        file path to the directory for saving results of running an experiment
    cfg : dict
        dictionary containing an entry, ``local``, whose associated value gives
        the local config dict, including its own entries for anything that
        should not follow the defaults, such as ``startup_timeout_seconds``,
        ``health_poll_seconds``, and ``shutdown_timeout_seconds``, as well as
        entries, ``port``, ``hf_cache_dir``, and ``hf_token_env``; in addition
        to ``local``, inter alia, cfg can have entries for ``max_examples`` and
        ``inference``, where the latter stores the configuration dict for
        inference, including entries for ``qps`` (queries per second),
        ``temperature``, ``top_p``, ``seed`` (a seed for the random sampling),
        ``parser`` (the name of the parser in the form,
        "module.path:func_name"), and ``max_parse_retries``
    input_files : list of Path
        list of file paths to the files containing the input prompts
    target_names : list of str
        list of names of models with which to run inference on the input files
    dry_run : bool
        set to True to print out strings specifying much of what inference
        would run if dry_run were False
    overwrite : bool
        set to True to overwrite all outputs; set to False to append instead

    Returns
    -------
    int
        0 upon success; non-zero otherwise, unless exceptions prevent returning
    """
    models = [
        model
        for model in normalize_models(cfg)
        if str(model["name"]) in target_names
    ]
    local_cfg = cfg.get("local", {}) or {}
    if not isinstance(local_cfg, dict):
        raise TypeError("The 'local' config value must be a dictionary.")
    startup_timeout = float(local_cfg.get("startup_timeout_seconds", 900))
    poll_seconds = float(local_cfg.get("health_poll_seconds", 5))
    shutdown_timeout = float(local_cfg.get("shutdown_timeout_seconds", 30))
    configured_port = local_cfg.get("port")
    if startup_timeout <= 0 or poll_seconds <= 0 or shutdown_timeout <= 0:
        raise ValueError("Local timeout and polling values must be positive.")
    if configured_port is not None and not 1 <= int(configured_port) <= 65535:
        raise ValueError("local.port must be between 1 and 65535.")

    logs_dir = run_dir / "logs"
    raw_dir = run_dir / "raw"
    # One workspace-wide lock prevents separate experiments in that workspace
    # from accidentally claiming overlapping GPUs at the same time.
    lock_path = run_dir.parent / ".local-vllm.lock"

    if dry_run:
        # Print out the commands which would run if dry_run were False.
        for model in models:
            port = (
                int(configured_port)
                if configured_port is not None
                else "<RANDOM>"
            )
            env_prefix = "CUDA_VISIBLE_DEVICES=" + ",".join(
                str(i) for i in model["gpu_ids"]
            )
            print(f"{env_prefix} {shlex.join(_server_command(model, port))}")
            base_url = f"http://127.0.0.1:{port}/v1"
            for input_file in input_files:
                print(
                    shlex.join(
                        _inference_command(
                            run_dir,
                            cfg,
                            model,
                            input_file,
                            base_url,
                            overwrite,
                        )
                    )
                )
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.error(
                "Another local vLLM run is active (lock file: %s).",
                lock_path,
            )
            return 1

        for model in models:
            name = str(model["name"])
            safe = safe_model_name(name)
            if configured_port is not None:
                port = int(configured_port)
            else:
                # Obtain an unused TCP port on the localhost.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = int(sock.getsockname()[1])
            base_url = f"http://127.0.0.1:{port}/v1"
            server_log_path = logs_dir / f"{safe}__server.log"
            env = _child_environment(model, local_cfg)
            server_command = _server_command(model, port)

            logger.info(
                "Starting %s on GPUs %s; server log: %s",
                name,
                model["gpu_ids"],
                server_log_path,
            )
            with server_log_path.open("a", encoding="utf-8") as server_log:
                process = subprocess.Popen(
                    server_command,
                    cwd=_ANCHOR,
                    env=env,
                    stdout=server_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    if not _wait_until_healthy(
                        process,
                        f"http://127.0.0.1:{port}/health",
                        startup_timeout,
                        poll_seconds,
                    ):
                        return 1
                    for input_file in input_files:
                        output_dir = raw_dir / safe
                        output_dir.mkdir(parents=True, exist_ok=True)
                        inference_log_path = (
                            logs_dir / f"{safe}__{input_file.stem}.log"
                        )
                        command = _inference_command(
                            run_dir,
                            cfg,
                            model,
                            input_file,
                            base_url,
                            overwrite,
                        )
                        logger.info("Running %s / %s", name, input_file.stem)
                        with inference_log_path.open(
                            "a", encoding="utf-8"
                        ) as log_file:
                            completed = subprocess.run(
                                command,
                                cwd=_ANCHOR,
                                env=env,
                                stdout=log_file,
                                stderr=subprocess.STDOUT,
                                check=False,
                            )
                        if completed.returncode != 0:
                            logger.error(
                                "Inference failed for %s / %s (exit %d); "
                                "see %s",
                                name,
                                input_file.stem,
                                completed.returncode,
                                inference_log_path,
                            )
                            return completed.returncode
                finally:
                    logger.info("Stopping local vLLM server for %s", name)
                    _stop_process_group(process, shutdown_timeout)

    return 0
