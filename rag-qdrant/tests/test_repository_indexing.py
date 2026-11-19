"""Repository-relative replacement and deletion across checkout locations."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from indexing_fixture import make_engine
from rag_qdrant.core import COLLECTION_NAME
from rag_qdrant.paths import resolve_index_paths


FIRST = "# First\n" + "Shared source paragraph. " * 12
SECOND = "\n# Second\n" + "Additional source paragraph. " * 12


class RepositoryIndexingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.engine = make_engine(self.root)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(self.engine.client.close)

    def document(self, checkout, relative="Reference/Book/chapter.md", text=FIRST + SECOND):
        path = self.root / checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def index(self, checkout, scan="Reference", source="amiga"):
        repo = self.root / checkout
        return self.engine.index_directory(repo / scan, repo, source)

    def points(self):
        return self.engine.client.scroll(COLLECTION_NAME, limit=100, with_vectors=False)[0]

    def test_identical_worktrees_share_cache_and_vectors_across_scan_roots(self):
        self.document("a")
        self.document("b")
        self.index("a")
        original_ids = {point.id for point in self.points()}
        self.engine.get_embeddings.reset_mock()
        stats = self.index("b", scan=".")
        self.assertEqual(stats["skipped"], 1)
        self.engine.get_embeddings.assert_not_called()
        self.assertEqual({point.id for point in self.points()}, original_ids)
        self.assertEqual(set(self.engine.cache["sources"]["amiga"]), {"Reference/Book/chapter.md"})
        for point in self.points():
            self.assertEqual(point.payload["file_path"], "Reference/Book/chapter.md")
            self.assertEqual(point.payload["relative_path"], "Reference/Book/chapter.md")
            self.assertEqual(point.payload["last_indexed"], self.engine.cache["sources"]["amiga"]["Reference/Book/chapter.md"]["last_indexed"])

    def test_unchanged_file_is_reindexed_when_no_fragment_remains(self):
        self.document("a")
        self.index("a")
        self.index("a", source="other")
        self.engine.delete_file_points("amiga", "Reference/Book/chapter.md")
        self.engine.get_embeddings.reset_mock()
        stats = self.index("a")
        self.assertEqual(stats["updated"], 1)
        self.engine.get_embeddings.assert_called()
        self.assertEqual(sum(p.payload["source"] == "amiga" for p in self.points()), 2)

    def test_one_remaining_fragment_is_enough_to_skip_unchanged_file(self):
        self.document("a")
        self.index("a")
        points = self.points()
        self.engine.client.delete(COLLECTION_NAME, points_selector=[points[0].id])
        self.engine.get_embeddings.reset_mock()
        self.assertEqual(self.index("a")["skipped"], 1)
        self.engine.get_embeddings.assert_not_called()
        self.assertEqual(len(self.points()), 1)

    def test_unchanged_empty_file_does_not_require_a_fragment(self):
        self.document("a", text="")
        self.index("a")
        self.engine.get_embeddings.reset_mock()
        self.assertEqual(self.index("a")["skipped"], 1)
        self.engine.get_embeddings.assert_not_called()
        self.assertEqual(self.points(), [])

    def test_shorter_and_empty_versions_remove_all_previous_fragments(self):
        self.document("a")
        path = self.document("b", text=FIRST.replace("Shared", "Changed"))
        self.index("a")
        self.assertEqual(len(self.points()), 2)
        self.assertEqual(self.index("b")["updated"], 1)
        self.assertEqual(len(self.points()), 1)
        self.assertIn("Changed", self.points()[0].payload["content"])
        path.write_text("", encoding="utf-8")
        self.assertEqual(self.index("b")["updated"], 1)
        self.assertEqual(self.points(), [])
        self.assertEqual(self.engine.cache["sources"]["amiga"]["Reference/Book/chapter.md"]["chunks"], 0)
        self.index("a")
        self.assertEqual(len(self.points()), 2)

    def test_missing_files_are_removed_only_inside_scan_and_source(self):
        self.document("a")
        self.document("a", "Design/chapter.md", FIRST)
        self.document("a", "Reference-backup/chapter.md", FIRST)
        self.index("a", ".")
        self.index("a", "Reference", "other")
        (self.root / "b" / "Reference").mkdir(parents=True)
        self.assertEqual(self.index("b")["deleted"], 1)
        remaining = {(p.payload["source"], p.payload["file_path"]) for p in self.points()}
        self.assertEqual(remaining, {
            ("amiga", "Design/chapter.md"),
            ("amiga", "Reference-backup/chapter.md"),
            ("other", "Reference/Book/chapter.md"),
        })

    def test_images_and_identifiers_use_repository_root(self):
        path = self.document("a", text=FIRST + "\n![diagram](diagram.png)")
        (path.parent / "diagram.png").write_bytes(b"fixture")
        self.index("a", "Reference/Book")
        payload = self.points()[0].payload
        self.assertEqual(payload["images"], ["Reference/Book/diagram.png"])
        self.assertEqual(payload["chunk_id"], "Reference/Book/chapter.md#0")

    def test_failed_upsert_remains_tracked_for_retry_or_deletion(self):
        self.document("a")
        self.index("a")
        path = self.document("b", text=FIRST)
        upsert = self.engine.client.upsert

        def write_then_fail(*args, **kwargs):
            upsert(*args, **kwargs)
            raise RuntimeError("write failed")

        with patch.object(self.engine.client, "upsert", side_effect=write_then_fail):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                self.index("b")
        persisted = json.loads(self.engine.index_json.read_text(encoding="utf-8"))
        self.assertIsNone(persisted["sources"]["amiga"]["Reference/Book/chapter.md"]["hash"])
        self.index("b")
        self.assertEqual(len(self.points()), 1)
        path.write_text(FIRST + SECOND, encoding="utf-8")
        with patch.object(self.engine.client, "upsert", side_effect=write_then_fail):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                self.index("b")
        self.assertEqual(len(self.points()), 2)
        path.unlink()
        self.assertEqual(self.index("b")["deleted"], 1)
        self.assertEqual(self.points(), [])

    def test_read_failure_preserves_old_vectors_and_hash(self):
        self.document("a")
        self.index("a")
        before = self.engine.index_json.read_bytes()
        self.document("a", text=FIRST)
        with patch.object(self.engine.chunker, "chunk_markdown", side_effect=OSError("read failed")):
            with self.assertRaisesRegex(OSError, "read failed"):
                self.index("a")
        self.assertEqual(self.engine.index_json.read_bytes(), before)
        self.assertEqual(len(self.points()), 2)

    def test_old_absolute_cache_is_rejected_without_writes(self):
        path = self.document("a")
        self.engine.cache["sources"] = {"amiga": {str(path): {"hash": "old"}}}
        self.engine._save_cache(force=True)
        before = self.engine.index_json.read_bytes()
        with self.assertRaisesRegex(ValueError, "repository-relative"):
            self.index("a")
        self.assertEqual(self.engine.index_json.read_bytes(), before)
        self.assertEqual(self.engine.client.get_collections().collections, [])

    def test_absolute_existing_contained_paths_are_required(self):
        self.document("a")
        self.document("b")
        for repo, directory in [
            (Path("a"), self.root / "a"),
            (self.root / "a", Path("Reference")),
            (self.root / "a", self.root / "b"),
            (self.root / "a", self.root / "a" / "missing"),
        ]:
            with self.subTest(repo=repo, directory=directory), self.assertRaises(ValueError):
                resolve_index_paths(repo, directory)
