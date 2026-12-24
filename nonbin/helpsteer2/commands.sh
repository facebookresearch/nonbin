#!/usr/bin/env bash
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Run inference and assess calibration and accuracy for HelpSteer2 experiments.
#
# Before running this script, the workspace-local dataset must be materialized:
#
#   python helpsteer2/pipeline/make_dataset.py \
#       --config helpsteer2/helpsteer2.yaml
#
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.
#

set -euo pipefail

# This script lives in helpsteer2/, but all paths below are relative to nonbin
# (one level up). cd there so that submit.py, calibration.py, and
# correctness_metrics.py see the repo layout they expect.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NONBIN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$NONBIN_ROOT"

EXPERIMENTS=(
    helpsteer2/experiments/helpsteer2_claude_5_5_haiku.yaml
    helpsteer2/experiments/helpsteer2_claude_4_6_sonnet.yaml
    helpsteer2/experiments/helpsteer2_gemini_3_8_flash.yaml
    helpsteer2/experiments/helpsteer2_gpt_6_luna.yaml
    helpsteer2/experiments/helpsteer2_gemma4_31b_it.yaml
    helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
)

for cfg in "${EXPERIMENTS[@]}"; do
    echo
    echo "=============================================================="
    echo "Experiment: $cfg"
    echo "=============================================================="

    echo "-- [1/3] inference: common/submit.py --"
    python common/submit.py --config "$cfg"

    echo "-- [2/3] calibration: helpsteer2/pipeline/calibration.py --"
    python helpsteer2/pipeline/calibration.py --config "$cfg"

    echo "-- [3/3] correctness: helpsteer2/pipeline/correctness_metrics.py --"
    python helpsteer2/pipeline/correctness_metrics.py --config "$cfg"
done

echo
echo "All experiments are done."
