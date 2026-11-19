"""Translate approved host indexing paths to the corresponding container mounts."""

import os
from pathlib import Path, PurePosixPath, PureWindowsPath


def host_path(value):
    """Parse a canonical host path without reinterpreting it on the container OS."""
    windows = PureWindowsPath(value)
    path = windows if windows.is_absolute() else PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Indexing paths must be absolute and contain no parent traversal.")
    return path


def mapped_index_paths(repository, scan, source):
    """Select exactly one authorized source root and its contained scan directory."""
    roots = {
        "amiga": (os.environ.get("RAG_HOST_AMIGA_ROOT"), Path("/sources/amiga")),
        "devnotes": (os.environ.get("RAG_HOST_DEVNOTES_ROOT"), Path("/sources/devnotes")),
    }
    configured = roots.get(source.strip().lower())
    if not configured or not configured[0]:
        raise ValueError("The selected source has no approved host mount.")
    return bind_scan(configured[0], configured[1], repository, scan)


def bind_scan(host_root, mount, repository, scan):
    """Match the host identity before resolving filesystem containment."""
    configured_root = host_path(host_root)
    host_repo = host_path(repository)
    host_scan = host_path(scan)
    if host_repo != configured_root or not host_scan.is_relative_to(host_repo):
        raise ValueError("The repository and scan must match the selected source mount.")
    result = mount.joinpath(*host_scan.relative_to(host_repo).parts).resolve()
    if mount.resolve() != mount or not result.is_relative_to(mount):
        raise ValueError("The scan escapes the selected source mount.")
    return mount, result


def matches_host_index_path(value):
    configured = os.environ.get("RAG_HOST_INDEX_JSON")
    return bool(configured and host_path(value) == host_path(configured))
