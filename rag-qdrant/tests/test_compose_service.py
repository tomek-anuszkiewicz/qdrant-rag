"""Exercise the shared service's Compose-specific path and lifecycle boundaries."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_qdrant import cli, client, service
from rag_qdrant.mounted_paths import bind_scan, matches_host_index_path


class MountedSourceTests(unittest.TestCase):
    def test_subdirectory_keeps_the_host_relative_path(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory).resolve()
            result = bind_scan(r"C:\Public\Source", mount, r"c:\public\source", r"C:\Public\Source\Notes")
            self.assertEqual(result, (mount, mount / "Notes"))

    def test_sibling_and_parent_traversals_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory).resolve()
            for invalid in [r"C:\Public\Source2\Notes", r"C:\Public\Source\..\private", "relative/path"]:
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    bind_scan(r"C:\Public\Source", mount, r"C:\Public\Source", invalid)

    def test_writable_index_names_only_the_one_host_alias(self):
        with patch.dict(os.environ, {"RAG_HOST_INDEX_JSON": r"C:\State\index.json"}):
            self.assertTrue(matches_host_index_path(r"c:\state\index.json"))
            self.assertFalse(matches_host_index_path(r"C:\Elsewhere\index.json"))

    def test_rest_and_mcp_path_resolution_preserve_the_shared_ownership_check(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory).resolve()
            target = mount / "notes"
            target.mkdir()
            with patch.object(service, "SERVICE_IN_CONTAINER", True), patch.object(
                service, "mapped_index_paths", return_value=(mount, target)
            ) as map_paths:
                self.assertEqual(service.service_index_paths("repo", "scan", "amiga"), (mount, target))
                map_paths.assert_called_once_with("repo", "scan", "amiga")


class ComposeLifecycleTests(unittest.TestCase):
    def test_compose_selects_the_qdrant_project_and_disables_peer_removal(self):
        service_client = client.RagServiceClient()
        with patch.dict(os.environ, {"COMPOSE_REMOVE_ORPHANS": "true"}), patch.object(
            client.subprocess, "run"
        ) as run:
            run.return_value.returncode = 0
            service_client._compose("up", "-d", "--no-deps", "rag")

        command, = run.call_args.args
        self.assertEqual(command, [
            "docker", "compose", "--project-name", "qdrant", "--file", "docker-compose.yml",
            "up", "-d", "--no-deps", "rag",
        ])
        self.assertEqual(run.call_args.kwargs["cwd"], client.PACKAGE_ROOT.parent)
        self.assertEqual(run.call_args.kwargs["env"]["COMPOSE_REMOVE_ORPHANS"], "false")

    def test_lifecycle_mode_does_not_create_a_client(self):
        with patch.object(cli, "SERVICE_MODE", "compose"), patch.object(cli, "RagServiceClient") as create, patch("builtins.print") as log:
            self.assertEqual(cli.handle_service_command(["mode"]), 0)
            log.assert_called_once_with("compose")
            create.assert_not_called()

    def test_passive_cli_never_spawns_a_service_in_compose_mode(self):
        service_client = client.RagServiceClient()
        with patch.object(client, "SERVICE_MODE", "compose"), patch.object(
            service_client, "is_ready", return_value=False
        ), patch.object(service_client, "_compose") as compose, patch.object(client.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(client.ServiceUnavailableError, "Compose-managed"):
                service_client.ensure_service_running()
            compose.assert_not_called()
            spawn.assert_not_called()

    def test_explicit_start_and_stop_are_service_scoped_and_stop_is_admin_only(self):
        with patch.object(client, "SERVICE_MODE", "compose"), patch.object(client, "ADMIN_TOKEN", "fixture-admin"):
            admin = client.RagServiceClient(token="fixture-admin")
            reader = client.RagServiceClient(token="fixture-reader")
            with patch.object(admin, "is_ready", side_effect=(False, True)), patch.object(admin, "_compose") as manage:
                self.assertTrue(admin.ensure_service_running(explicit=True))
                manage.assert_called_once_with("up", "-d", "--no-deps", "rag")
            with patch.object(admin, "_compose") as manage:
                self.assertEqual(admin.stop_service(), {"status": "stopped"})
                manage.assert_called_once_with("stop", "rag")
            with patch.object(reader, "_compose") as manage:
                with self.assertRaises(client.ServiceError):
                    reader.stop_service()
                manage.assert_not_called()
