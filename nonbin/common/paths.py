"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This module constructs and validates repository/workspace filepaths.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from pathlib import Path

ANCHOR: Path = Path(__file__).resolve().parent.parent


def workspace_dir(cfg: dict) -> Path:
    """
    Configure the path for the nonbin-local workspace directory.

    Parameters
    ----------
    cfg : dict
        dictionary with an entry containing a path for the workspace directory
        (defaulting to the nonbin subdirectory if cfg has no such entry)

    Returns
    -------
    Path
        properly processed and configured path to the workspace directory

    """
    # Set the path to what cfg specifies, defaulting to the nonbin subdirectory
    # when cfg does not specify anything.
    raw = Path(str(cfg.get("workspace", ".")))
    # Reject absolute paths.
    if raw.is_absolute():
        raise ValueError("The workspace must be a nonbin-relative path.")
    # Resolve the path.
    resolved = (ANCHOR / raw).resolve()
    # Reject paths that go outside nonbin.
    try:
        resolved.relative_to(ANCHOR.resolve())
    except ValueError as error:
        raise ValueError("The workspace must stay within nonbin.") from error
    return resolved


def runs_dir(cfg: dict) -> Path:
    """
    Set the workspace-local root directory for outputs of experiments.

    Parameters
    ----------
    cfg : dict
        dictionary with an entry containing a path for the workspace directory
        (defaulting to the nonbin subdirectory if cfg has no such entry)

    Returns
    -------
    Path
        properly processed path to the directory for experimental runs' results
    """
    return workspace_dir(cfg) / "runs"


def run_dir(cfg: dict) -> Path:
    """
    Set the workspace-local root directory for outputs of an experiment.

    Parameters
    ----------
    cfg : dict
        dictionary with an entry containing a path for the workspace directory
        (while defaulting to the nonbin subdirectory if cfg has no such entry)
        as well as an entry containing the name of the experiment

    Returns
    -------
    Path
        properly processed path to the directory for the experiment's results
    """
    if "name" not in cfg:
        raise ValueError("The experiment yaml is missing a field, 'name:'.")
    name = Path(str(cfg["name"]))
    if (
        name.is_absolute()
        or len(name.parts) != 1
        or name.name in {"", ".", ".."}
    ):
        raise ValueError(
            "The experiment name must be a single directory name."
        )
    return runs_dir(cfg) / name


def nonbin_relative(path: Path) -> Path:
    """
    Determine ``path`` relative to the nonbin root, rejecting outside paths.

    Parameters
    ----------
    path : Path
        path to resolve relative to the nonbin root

    Returns
    -------
    Path
        path resolved relative to the nonbin root
    """
    try:
        return path.resolve().relative_to(ANCHOR.resolve())
    except ValueError as error:
        raise ValueError(
            f"The path must stay within nonbin, unlike {path}."
        ) from error
