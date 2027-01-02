# nonbin

Measuring the calibration of non-binary ratings

## Pipeline

```mermaid
flowchart TD
    A[markdown prompts + loader] --> B[pipeline/make_dataset.py]
    B --> C["helpsteer2/materialized/inputs/*.jsonl<br/>(prompts)"]
    C --> D["common/submit.py<br/>(LiteLLM: hosted or local server)<br/>parse + audit hooks"]
    D --> E["helpsteer2/runs/&lt;experiment&gt;/raw/<safe_model_name>/*.jsonl<br/>(raw outputs + confidence)"]
    E --> F["helpsteer2/pipeline/calibration.py<br/>(Kuiper/Kolmogorov-Smirnov + PDFs)"]
    E --> G["helpsteer2/pipeline/correctness_metrics.py<br/>(accuracy and RMS errors)"]
```

## Quickstart

```bash
python helpsteer2/pipeline/make_dataset.py --config helpsteer2/helpsteer2.yaml
python common/submit.py --config helpsteer2/experiments/helpsteer2_claude_5_5_haiku.yaml
python helpsteer2/pipeline/calibration.py --config helpsteer2/experiments/helpsteer2_claude_5_5_haiku.yaml
python helpsteer2/pipeline/correctness_metrics.py --config helpsteer2/experiments/helpsteer2_claude_5_5_haiku.yaml
```

`submit.py` parses and audits inline, so there is no separate
`parse_results.py` step. Multiple experiment yamls can share the same
materialized tree. See `setup.md` for details on LiteLLM, local serving, and
the option to resume prior partial runs.

## `common/`

`common/` is the shared layer that bookends every dataset pipeline.

`common/submit.py` reads a jsonl of prompts, sends each prompt to a model
through LiteLLM, and writes a jsonl of raw model outputs. Hosted providers and
local vLLM servers use the same LiteLLM client. Both are driven by the same
experiment yaml and the same `submit` command. The experiment's nonbin-relative
`workspace:` scopes its `runs/` directory.

The codes can resume from earlier checkpoints. A row is considered done when
its output jsonl line has a non-null `output`, keyed by the row's `id`, and
parses successfully. Re-running an experiment that completed successfully
leaves the results alone. If a job crashes or gets preempted, the next submit
(with --resume) continues from where it stopped, and any rows that previously
failed (for example, their output is null) get retried.

`submit.py` is the single entry point for inference. It reads the experiment
yaml and either runs the hosted-provider launcher or runs a local vLLM server.
Local vLLM runs hold a workspace-wide lock to prevent GPU contention and
conflicting concurrent writes.

## Adding a new dataset

Processing a dataset requires markdown prompts plus the code to convert them
into jsonl and the code to parse raw LLM outputs into ratings and associated
levels of confidence. Everything downstream of that — inference and calibration
— is shared.

1. Drop markdown `.md` prompts under `<dataset>/` (judge prompts) and
   `<dataset>/rubrics/` (per-criterion rubrics).
2. Add `<dataset>/pipeline/data.py` — a loader that pulls the source dataset
   (e.g. from HuggingFace) and normalizes it.
3. Add `<dataset>/pipeline/make_dataset.py` — a script that combines the data
   with the markdown prompts to write `<dataset>/materialized/inputs/*.jsonl`
   plus a `manifest.json`.
4. Add `<dataset>/pipeline/parse_results.py` — the parser and auditing hooks
   that `common/submit.py` triggers during inference, populating `rating` and
   `confidence` on each row in `<dataset>/runs/<experiment>/raw/`. Wire them
   via the `parser:` and `audit:` strings in the experiment yaml.
5. Add `<dataset>/pipeline/calibration.py` — calculates Kuiper and
   Kolmogorov-Smirnov statistics for each group of rows, grouped over five axes
   — model x template x divergence x confidence_scale x criterion, plus pooling
   over all five axes, and writes out PDF files containing graphs of cumulative
   differences; each scale (<scale>) for the confidences yields a file,
   `results_<scale>.json`. The model refers to the LLM, while the template
   refers to the markdown prompt from step 1 and divergences refer to measures
   of calibration in the non-binary setting (such as the absolute value or the
   square); confidence_scale refers to which range of values the confidences
   can take prior to getting normalized to range from 0 to 1, and criterion
   refers to what the LLM evaluates when calculating its rating (with a rubric
   detailing the criterion).
6. Add `<dataset>/<name>.yaml` (specifying the possible values for each axis
   + `max_examples`) and `<dataset>/experiments/<name>.yaml` (specifying
   workspace + backend + models + `inputs:`).
7. Run the commands in the Quickstart.
