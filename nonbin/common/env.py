#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Shared ``.env`` loader for nonbin.

Importing this module loads environment variables from
``<nonbin_root>/common/.env`` into ``os.environ`` via ``python-dotenv``.
Any module that reads credentials such as ``LLAMA_API_KEY`` or ``HF_TOKEN``
should ``import common.env`` (or ``from common.env import ENV_PATH``) once
near the top of its imports so that there is no longer need to set (export)
the variables in their shell.

Values already present in the process environment take precedence over the file
``<nonbin_root>/common/.env`` (``override=False`` is the default); an explicit
``export`` from the caller takes precedence and gets inherited by subprocesses.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from pathlib import Path

from dotenv import load_dotenv

# ENV_PATH is the path to the shared ``.env`` file and gets resolved relative
# to the present module so that it works regardless of the caller's current
# working directory.
ENV_PATH: Path = Path(__file__).resolve().parent / ".env"

# Load the ``.env`` file at import time. ``override=False`` keeps existing
# environment variables intact. If the ``.env`` file is missing, then
# load_dotenv returns False but otherwise does nothing.
load_dotenv(ENV_PATH, override=False)
