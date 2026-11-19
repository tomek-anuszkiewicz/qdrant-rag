"""Source statistics describe database points independently of index state."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client import models

from indexing_fixture import make_engine
from rag_qdrant.core import COLLECTION_NAME, EMBEDDING_DIM
from rag_qdrant.security import ClientProfile


class SourceStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.engine = make_engine(self.root)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(self.engine.client.close)

    def seed_database(self):
        self.engine.ensure_collection()
        self.engine.client.upsert(COLLECTION_NAME, points=[
            models.PointStruct(id=index, vector=[1.0] + [0.0] * (EMBEDDING_DIM - 1), payload=payload)
            for index, payload in enumerate([
                {"source": "amiga", "file_path": "Reference/a.md", "last_indexed": "2026-11-12 12:00:00"},
                {"source": "amiga", "file_path": "Reference/a.md", "last_indexed": "2026-11-12 12:00:00"},
                {"source": "amiga", "file_path": "Design/b.md", "last_indexed": "2026-11-12 13:00:00"},
                {"source": "database-only", "file_path": "note.md"},
            ])
        ])
        self.engine.cache["sources"] = {
            "obsidian": {"missing.md": {"hash": "stale", "chunks": 2506}},
            "amiga": {"Reference/a.md": {"hash": "stale", "chunks": 8828}},
        }
        self.engine._save_cache(force=True)

    def test_statistics_scan_all_pages_and_ignore_stale_cache(self):
        self.seed_database()
        original_state = self.engine.index_json.read_bytes()
        scroll = self.engine.client.scroll

        def small_page(**kwargs):
            self.assertFalse(kwargs["with_vectors"])
            self.assertEqual(set(kwargs["with_payload"]), {"source", "file_path", "last_indexed"})
            kwargs["limit"] = 2
            return scroll(**kwargs)

        with patch.object(self.engine.client, "scroll", side_effect=small_page) as pages:
            stats = self.engine.get_sources_stats()
        self.assertGreaterEqual(pages.call_count, 2)
        self.assertEqual(stats, [
            {"source": "amiga", "files_count": 2, "chunks_count": 3, "last_updated": "2026-11-12 13:00:00"},
            {"source": "database-only", "files_count": 1, "chunks_count": 1, "last_updated": "N/A"},
        ])
        self.assertEqual(self.engine.index_json.read_bytes(), original_state)
        status = self.engine.get_status_payload()
        self.assertEqual((status["total_files"], status["total_vectors"], status["source_count"]), (3, 4, 2))

    def test_source_filter_is_applied_to_database_scan(self):
        self.seed_database()
        profile = ClientProfile(name="reader", token="fixture", can_read=True, allowed_search_sources=["amiga"])
        with patch.object(self.engine.client, "scroll", wraps=self.engine.client.scroll) as scroll:
            stats = self.engine.get_sources_stats(profile)
        self.assertEqual([row["source"] for row in stats], ["amiga"])
        self.assertIsNotNone(scroll.call_args.kwargs["scroll_filter"])

    def test_missing_collection_is_empty_even_when_cache_has_sources(self):
        self.engine.cache["sources"] = {"obsidian": {"missing.md": {"chunks": 2506}}}
        self.engine._save_cache(force=True)
        self.assertEqual(self.engine.get_sources_stats(), [])
        self.assertEqual(self.engine.client.get_collections().collections, [])

    def test_database_failure_is_not_reported_as_cached_success(self):
        self.seed_database()
        with patch.object(self.engine.client, "scroll", side_effect=RuntimeError("database unavailable")):
            with self.assertRaisesRegex(RuntimeError, "database unavailable"):
                self.engine.get_sources_stats()
