#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

A function to load YAML files.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from pathlib import Path

import yaml


def load_yaml(path: Path) -> dict:
    """
    Load a YAML file into a dict.

    Parameters
    ----------
    path : Path
        file path to a YAML file

    Returns
    -------
    dict
        dictionary filled from the YAML file
    """
    if not path.exists():
        raise FileNotFoundError(f"There is no YAML file at {path}.")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} should specify a dictionary when loaded.")
    return loaded
