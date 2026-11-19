"""Resolve an explicit repository root and a contained indexing directory."""

from pathlib import Path
from typing import Tuple


def resolve_index_paths(repo_root: Path, directory: Path) -> Tuple[Path, Path]:
    """Require absolute existing paths and keep the scan inside the repository."""
    if not repo_root.is_absolute() or not directory.is_absolute():
        raise ValueError("Repository root and indexing directory must be absolute paths.")
    repo_root = repo_root.resolve()
    directory = directory.resolve()
    if not repo_root.is_dir():
        raise ValueError("Repository root must be an existing directory.")
    if not directory.is_dir():
        raise ValueError("Indexing directory must be an existing directory.")
    if not directory.is_relative_to(repo_root):
        raise ValueError("Indexing directory must be inside the repository root.")
    return repo_root, directory
