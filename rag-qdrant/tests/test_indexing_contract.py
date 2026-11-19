"""Regression tests for the public RAG indexing interface."""

import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from rag_qdrant.arguments import create_parser, create_search_parser, validate_indexing_arguments
from rag_qdrant.cache import normalize_cache
from rag_qdrant.discovery import discover_markdown_files



class CliContractTests(unittest.TestCase):
    def test_removed_filter_options_are_reported_as_unknown(self):
        parser = create_parser()

        _, unknown = parser.parse_known_args(
            [".", "--source", "project-a", "--exclude", "private", "--no-root-notes", "--reindex"]
        )

        self.assertEqual(unknown, ["--exclude", "private", "--no-root-notes", "--reindex"])

    def test_index_json_is_required_for_indexing(self):
        args = create_parser().parse_args(
            [".", "--repo-root", ".", "--source", "project-a", "--index-json", "rag-index.json"]
        )

        self.assertEqual(args.path, ".")
        self.assertEqual(args.source, "project-a")
        self.assertEqual(args.index_json, "rag-index.json")
        self.assertEqual(args.repo_root, ".")
        self.assertIsNone(validate_indexing_arguments(args))

    def test_indexing_without_repository_root_is_rejected(self):
        args = create_parser().parse_args(
            [".", "--source", "project-a", "--index-json", "rag-index.json"]
        )
        self.assertIn("--repo-root", validate_indexing_arguments(args))

    def test_indexing_without_index_json_is_rejected(self):
        args = create_parser().parse_args([".", "--source", "project-a"])

        self.assertEqual(
            validate_indexing_arguments(args),
            "The --index-json option is required and must name the JSON index file.",
        )


class DiscoveryContractTests(unittest.TestCase):
    def test_ragignore_does_not_affect_discovery(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / ".ragignore").write_text("included\n", encoding="utf-8")
            indexed_note = root / "note.md"
            indexed_note.write_text("# Indexed\n", encoding="utf-8")

            files = discover_markdown_files(root)

        self.assertEqual(files, [indexed_note])

    def test_discovery_returns_all_markdown_below_the_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            root_note = root / "root.md"
            root_note.write_text("# Root\n", encoding="utf-8")
            (root / "01 Design").mkdir()
            selected_note = root / "01 Design" / "selected.md"
            selected_note.write_text("# Selected\n", encoding="utf-8")
            (root / "02 Other").mkdir()
            other_note = root / "02 Other" / "other.md"
            other_note.write_text("# Other\n", encoding="utf-8")
            (root / "Private Notes").mkdir()
            private_note = root / "Private Notes" / "note.md"
            private_note.write_text("# Note\n", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "ignored.md").write_text("# Ignored\n", encoding="utf-8")

            files = discover_markdown_files(root)

        self.assertEqual(sorted(files), sorted([root_note, selected_note, other_note, private_note]))

    def test_explicit_private_root_is_discovered(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "Private"
            root.mkdir()
            note = root / "note.md"
            note.write_text("# Note\n", encoding="utf-8")

            files = discover_markdown_files(root)

        self.assertEqual(files, [note])



class LauncherContractTests(unittest.TestCase):
    def test_rag_qdrant_launchers_exist(self):
        launchers_dir = PACKAGE_ROOT / "bin"

        self.assertTrue((launchers_dir / "rag_qdrant.ps1").is_file())
        self.assertTrue((launchers_dir / "rag_qdrant.bat").is_file())

    def test_cli_help_uses_the_rag_qdrant_command_name(self):
        cli_source = (PACKAGE_ROOT / "rag_qdrant" / "cli.py").read_text(encoding="utf-8")

        self.assertIn("rag_qdrant PATH --repo-root ROOT --source NAME --index-json FILE [OPTIONS]", cli_source)


class CacheContractTests(unittest.TestCase):
    def test_collection_change_clears_file_hashes_and_drops_legacy_image_descriptions(self):
        cache, requires_flush = normalize_cache(
            {
                "sources": {"project-a": {"C:/docs/note.md": {"hash": "old"}}},
                "image_descriptions": {"C:/docs/diagram.png": "Timing diagram"},
            },
            "projects_docs",
        )

        self.assertTrue(requires_flush)
        self.assertEqual(cache["collection_name"], "projects_docs")
        self.assertEqual(cache["sources"], {})
        self.assertNotIn("image_descriptions", cache)

    def test_matching_collection_retains_incremental_hashes(self):
        original = {
            "collection_name": "projects_docs",
            "sources": {"project-a": {"C:/docs/note.md": {"hash": "current"}}},
        }

        cache, requires_flush = normalize_cache(original, "projects_docs")

        self.assertFalse(requires_flush)
        self.assertIs(cache, original)
        self.assertEqual(cache["sources"], original["sources"])


class CommandContractTests(unittest.TestCase):
    def test_cli_passes_absolute_repository_and_scan_paths(self):
        from rag_qdrant import cli

        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            scan = repo / "docs"
            scan.mkdir()
            client = MagicMock()
            client.index_directory_stream.return_value = [{"type": "complete", "stats": {"indexed": 1}}]
            command = ["rag_qdrant", str(scan), "--repo-root", str(repo), "--source", "amiga", "--index-json", "index.json"]
            with patch.object(cli, "get_client", return_value=client), patch.object(cli, "show_status"), patch.object(sys, "argv", command), patch("sys.stdout", io.StringIO()):
                self.assertEqual(cli.main(), 0)
            client.index_directory_stream.assert_called_once_with(
                directory=scan, repo_root=repo, source="amiga", index_json="index.json"
            )

    def test_http_client_sends_repository_root(self):
        from rag_qdrant.client import RagServiceClient

        response = MagicMock()
        response.__enter__.return_value = [b'{"type":"complete","stats":{}}\n']
        with patch("urllib.request.urlopen", return_value=response) as send:
            events = list(RagServiceClient().index_directory_stream(
                directory="/repo/docs", repo_root="/repo", source="amiga", index_json="/index.json"
            ))
        self.assertEqual(events[0]["type"], "complete")
        self.assertEqual(json.loads(send.call_args.args[0].data), {
            "path": "/repo/docs", "repo_root": "/repo", "source": "amiga",
            "stream": True, "index_json": "/index.json",
        })

    def test_search_runs_without_index_state(self):
        from rag_qdrant import cli

        client = MagicMock()
        client.search.return_value = []
        with patch.object(cli, "get_client", return_value=client), patch.object(cli, "print_json"):
            self.assertEqual(cli.main_search(["Copper timing", "--source", "project-a", "--json"]), 0)
        client.search.assert_called_once_with(query="Copper timing", sources="project-a", limit=5)

    def test_legacy_search_index_path_is_not_forwarded(self):
        from rag_qdrant import cli

        client = MagicMock()
        client.search.return_value = []
        with patch.object(cli, "get_client", return_value=client), patch.object(cli, "print_json"):
            self.assertEqual(cli.main_search(["Copper timing", "--index-json", "old-index.json", "--json"]), 0)
        client.search.assert_called_once_with(query="Copper timing", sources=None, limit=5)

    def test_status_and_sources_run_without_index_state(self):
        from rag_qdrant import cli

        for selector in ["--status", "--list-sources"]:
            with self.subTest(selector=selector):
                client = MagicMock()
                with patch.object(cli, "get_client", return_value=client), patch.object(cli, "print_json"), patch.object(sys, "argv", ["rag_qdrant", selector, "--json"]):
                    self.assertEqual(cli.main(), 0)
                client.get_sources.assert_called_once_with()
                if selector == "--status":
                    client.get_status.assert_called_once_with()

    def test_search_command_accepts_machine_readable_source_filter(self):
        args = create_search_parser().parse_args(
            ["Copper timing", "--source", "project-a,project-b", "--limit", "3", "--json"]
        )

        self.assertEqual(args.query, "Copper timing")
        self.assertEqual(args.source, "project-a,project-b")
        self.assertEqual(args.limit, 3)
        self.assertTrue(args.json)
