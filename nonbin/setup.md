# nonbin — setup and operating guide

nonbin sends every request through LiteLLM, with two deployment modes:

- **API backend** — calls hosted endpoints through `common/inference.py`.
- **vLLM backend** — starts an OpenAI-compatible vLLM server on the current
  host, runs inference with it, and stops it when the experiment finishes.

Both modes use the same YAML schema, the same entry points in
`common/submit.py`, the same parsing hooks, and the same method for resuming
from a checkpoint. The yaml for each experiment should select its associated
mode of deployment by specifying `backend: api` or `backend: vllm`.

## 0. Automatically running formatters and linters

To run black, isort, flake8, and pycodestyle automatically on parts of the repo
prior to every git commit, issue the following command on the command-line:

```
git config core.hooksPath .githooks
```

## 1. Prerequisites

- Installation of Python 3.12, `uv`, and `litellm`.
- The provider API key if calling the API backend.
- NVIDIA GPUs visible to the current process, installation of `vllm`, and
  `HF_TOKEN` for models obtained from HuggingFace if calling vLLM.

The machine used to host vLLM must have sufficiently many CPUs and GPUs,
with access granted to the shell being used. For example, a Slurm cluster
would require an interactive shell be invoked via a command that sets
--cpus-per-task=16 and --gpus=8 using a command such as:

```
srun -C gpu --gpus=4 --cpus-per-task=16 \
  --account=srai --qos=g3_srai_high \
  --time=04:00:00 --pty bash -i
```

In the current working directory, `nonbin/`, create a local `uv`-environment
on a machine with GPUs via:

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -r requirements-vllm.txt
```

Then verify local serving:

```bash
python -c "import litellm, vllm; print(litellm.__name__, vllm.__name__)"
nvidia-smi
```

Credentials can be exported or placed in `common/.env`. Existing environment
variables take precedence over that file.

## 2. Running an experiment from HelpSteer2 with the vLLM backend

Run these commands from `nonbin/` (the current working directory):

```bash
python helpsteer2/pipeline/make_dataset.py --config helpsteer2/helpsteer2.yaml
python common/submit.py --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
python helpsteer2/pipeline/calibration.py --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
python helpsteer2/pipeline/correctness_metrics.py --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
```

The submit command stays in the foreground until local inference and the
completeness audit finish. Use a terminal multiplexer if the run must survive
an SSH disconnect. `--dry-run` prints commands without starting vLLM, and
`--models <name> [...]` restricts local execution to selected models
(defaulting to all models in the config yaml when omitting any explicit
specification via `--models`).

## 3. Local vLLM configuration

Each model specifies its tensor-parallel width and the physical GPUs to make
visible to that server:

```yaml
backend: vllm

models:
  - name: google/gemma-4-31B-it
    tensor_parallel_size: 8
    gpu_ids: [0, 1, 2, 3, 4, 5, 6, 7]
    max_model_len: 32000
    gpu_memory_utilization: 0.92

local:
  startup_timeout_seconds: 900
  # hf_cache_dir: ~/.cache/huggingface
  # hf_token_env: HF_TOKEN
  # port: 8000
```

`gpu_ids` must contain exactly `tensor_parallel_size` unique, non-negative
entries. If omitted it defaults to `[0, ..., tensor_parallel_size - 1]`.
Models in one experiment run serially, so their GPU sets may overlap.

The optional `local` settings are:

- `startup_timeout_seconds` and `health_poll_seconds` for server readiness;
- `shutdown_timeout_seconds` for graceful server cleanup;
- `port` to use a fixed port instead of choosing any available one;
- `hf_cache_dir` and `hf_token_env` for HuggingFace configuration.

## 4. Adding a dataset

1. Add the dataset loader under `<dataset>/pipeline/data.py` and its template
   and rubrics under `<dataset>/` and `<dataset>/rubrics/`.
2. Add or adapt the dataset's materialization, parsing, and calibration code.
   Keep inference orchestration in `common/`.
3. Add `<dataset>/<name>.yaml` for materialization of the dataset and
   `<dataset>/experiments/<name>.yaml` for inference with LLMs.
4. Run the materialization, submit, calibration, and correctness-evaluation
   commands from section 2.

## 5. Resume and concurrency

The backends share the code for resuming in `common/resume.py`. This code
appends to the output JSONLs; `--resume` keeps completed rows and retries rows
that are missing or failed. `--overwrite` starts the selected output files from
scratch instead.

A local vLLM run holds `helpsteer2/runs/.local-vllm.lock` for its lifetime.
Concurrent local invocation from the same workspace would exit rather than
contending for GPUs or creating concurrent writers. The lock gets released
automatically when the process exits.

## 6. Logs

- Inference by API: `helpsteer2/runs/<experiment>/logs/<model>__<input>.log`
- Inference by vLLM: `helpsteer2/runs/<experiment>/logs/<model>__<input>.log`
- Local vLLM server: `helpsteer2/runs/<experiment>/logs/<model>__server.log`

## 7. Troubleshooting

- **CUDA OOM** — lower `gpu_memory_utilization`, reduce `max_model_len`, or
  increase `tensor_parallel_size` and provide the corresponding `gpu_ids`.
- **Gated model access** — set `HF_TOKEN` (or the variable named by
  `local.hf_token_env`) and retry.
- **Server startup failure** — inspect the model's `__server.log` file.
- **Interrupted run** — re-run the submit command with `--resume`.
- **Active-run lock** — wait for the existing local process to finish.
