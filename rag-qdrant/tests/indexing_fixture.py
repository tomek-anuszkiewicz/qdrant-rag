"""Isolated production engine with local Qdrant and synthetic embeddings."""

import threading
from pathlib import Path
from unittest.mock import Mock

from qdrant_client import QdrantClient

from rag_qdrant.chunker import MarkdownChunker
from rag_qdrant.core import EMBEDDING_DIM, RagEngine


def make_engine(directory: Path) -> RagEngine:
    engine = RagEngine.__new__(RagEngine)
    engine.client = QdrantClient(location=":memory:")
    engine.index_json = directory / "index.json"
    engine.cache, engine.dirty_cache = engine._load_cache()
    engine.chunker = MarkdownChunker()
    engine.indexing_lock = threading.Lock()
    engine.fastembed_model = object()
    engine.active_provider = "test"
    engine.active_batch_size = 8
    engine.get_embeddings = Mock(
        side_effect=lambda texts: [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]
    )
    return engine
