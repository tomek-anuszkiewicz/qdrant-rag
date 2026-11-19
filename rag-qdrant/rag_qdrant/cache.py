"""Collection-scoped cache schema for incremental RAG indexing."""

from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Dict, Tuple


def validate_source_paths(source_cache: Dict[str, Any]) -> None:
    """Reject old absolute-path state before indexing can modify the source."""
    for key in source_cache:
        path = PurePosixPath(key)
        if (path.is_absolute() or PureWindowsPath(key).drive or "\\" in key
                or ".." in path.parts or key != path.as_posix() or key == "."):
            raise ValueError(
                "Source index state does not use repository-relative paths. "
                "Rebuild the collection and matching state as a separate, explicit operation; "
                "existing data has not been migrated."
            )


def new_cache(collection_name: str) -> Dict[str, Any]:
    """Create an empty cache owned by one Qdrant collection."""
    return {
        "collection_name": collection_name,
        "sources": {},
    }


def normalize_cache(cache: Any, collection_name: str) -> Tuple[Dict[str, Any], bool]:
    """Return a usable cache and whether it must be written back.

    File hashes are valid only for the Qdrant collection that received their
    vectors. A collection change therefore clears those hashes.
    """
    if not isinstance(cache, dict):
        return new_cache(collection_name), False

    if cache.get("collection_name") != collection_name:
        return {
            "collection_name": collection_name,
            "sources": {},
        }, True

    changed = False
    sources = cache.get("sources")
    if not isinstance(sources, dict):
        cache["sources"] = {}
        changed = True
    if "image_descriptions" in cache:
        del cache["image_descriptions"]
        changed = True

    return cache, changed
