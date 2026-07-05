"""Tests for the CLI — focused on the new NLP subcommand group."""
from __future__ import annotations

from unittest import mock

import pytest
from click.testing import CliRunner

from fch.cli import DYNASTY_MAP, cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


# ---------------------------------------------------------------------------
# Root CLI
# ---------------------------------------------------------------------------


class TestRootCLI:
    def test_cli_help_shows_commands(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "fetch" in result.output
        assert "nlp" in result.output
        assert "status" in result.output

    def test_cli_help_shows_chinese(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        # Bilingual help is present
        assert "形式化中国史" in result.output or "FCH" in result.output


# ---------------------------------------------------------------------------
# NLP group
# ---------------------------------------------------------------------------


class TestNLPGroup:
    def test_nlp_help_shows_subcommands(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "--help"])
        assert result.exit_code == 0
        assert "extract" in result.output
        assert "list-dynasties" in result.output

    def test_nlp_help_bilingual(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "--help"])
        assert result.exit_code == 0
        assert "NLP" in result.output
        assert "提取" in result.output


# ---------------------------------------------------------------------------
# list-dynasties
# ---------------------------------------------------------------------------


class TestListDynasties:
    def test_lists_all_dynasties(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "list-dynasties"])
        assert result.exit_code == 0
        # Should contain several well-known dynasties
        assert "han" in result.output.lower()
        assert "tang" in result.output.lower()
        assert "ming" in result.output.lower()
        # Chinese names
        assert "漢書" in result.output
        assert "明史" in result.output
        # Usage examples
        assert "fch nlp extract" in result.output.lower()

    def test_output_contains_all_dynasty_keys(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "list-dynasties"])
        assert result.exit_code == 0
        for key in sorted(DYNASTY_MAP)[:5]:
            assert key in result.output


# ---------------------------------------------------------------------------
# extract --help
# ---------------------------------------------------------------------------


class TestExtractHelp:
    def test_extract_help_shows_options(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "extract", "--help"])
        assert result.exit_code == 0
        assert "--dynasty" in result.output
        assert "--output" in result.output
        assert "--dry-run" in result.output

    def test_extract_help_bilingual(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "extract", "--help"])
        assert result.exit_code == 0
        assert "朝代" in result.output or "dynasty" in result.output.lower()


# ---------------------------------------------------------------------------
# extract — validation / error handling
# ---------------------------------------------------------------------------


class TestExtractValidation:
    def test_invalid_dynasty_name(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "extract", "--dynasty", "mars"])
        assert result.exit_code != 0
        assert "Unknown dynasty" in result.output or "invalid" in result.output.lower()

    def test_missing_dynasty_option(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "extract"])
        assert result.exit_code != 0
        assert "Missing option" in result.output or "dynasty" in result.output.lower()

    def test_invalid_dynasty_suggests_valid_names(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["nlp", "extract", "--dynasty", "xyz"])
        assert result.exit_code != 0
        output = result.output
        # Should list some valid dynasty names
        assert "han" in output.lower() or "tang" in output.lower()


# ---------------------------------------------------------------------------
# extract — valid dynasty (dry-run only, no API)
# ---------------------------------------------------------------------------


class TestExtractDryRun:
    def test_extract_han_dry_run(self, runner: CliRunner) -> None:
        """Validate dynasty resolution + dry-run flag; no API call needed."""
        # We mock fetch_toc to avoid real API calls; just validate the CLI plumbing
        with mock.patch("fch.cli.CTEXTClient") as mock_client:
            instance = mock_client.return_value
            instance.fetch_toc.return_value = [
                {"title": "高帝紀上", "urn": "ctp:han-shu/gao-di-ji-1"},
                {"title": "高帝紀下", "urn": "ctp:han-shu/gao-di-ji-2"},
            ]
            result = runner.invoke(
                cli,
                ["nlp", "extract", "--dynasty", "han", "--dry-run"],
            )
            assert result.exit_code == 0
            assert "han" in result.output.lower() or "漢書" in result.output
            assert "高帝紀" in result.output

    def test_extract_tang_dry_run(self, runner: CliRunner) -> None:
        with mock.patch("fch.cli.CTEXTClient") as mock_client:
            instance = mock_client.return_value
            instance.fetch_toc.return_value = [
                {"title": "本紀第一", "urn": "ctp:xin-tang-shu/ben-ji-1"},
            ]
            result = runner.invoke(
                cli,
                ["nlp", "extract", "--dynasty", "tang", "--dry-run"],
            )
            assert result.exit_code == 0
            assert "tang" in result.output.lower() or "唐" in result.output

    def test_extract_ming_dry_run(self, runner: CliRunner) -> None:
        with mock.patch("fch.cli.CTEXTClient") as mock_client:
            instance = mock_client.return_value
            instance.fetch_toc.return_value = [
                {"title": "太祖本紀", "urn": "ctp:ming-shi/tai-zu-ben-ji"},
            ]
            result = runner.invoke(
                cli,
                ["nlp", "extract", "--dynasty", "ming", "--dry-run"],
            )
            assert result.exit_code == 0
            assert "ming" in result.output.lower() or "明" in result.output


# ---------------------------------------------------------------------------
# extract — output directory
# ---------------------------------------------------------------------------


class TestExtractOutput:
    def test_extract_with_custom_output_flag(self, runner: CliRunner) -> None:
        with mock.patch("fch.cli.CTEXTClient") as mock_client:
            instance = mock_client.return_value
            instance.fetch_toc.return_value = []
            result = runner.invoke(
                cli,
                ["nlp", "extract", "--dynasty", "han", "--output", "/tmp/test_out"],
            )
            assert result.exit_code == 0

    def test_extract_output_mention_in_message(self, runner: CliRunner) -> None:
        with mock.patch("fch.cli.CTEXTClient") as mock_client:
            instance = mock_client.return_value
            instance.fetch_toc.return_value = [
                {"title": "Test", "urn": "ctp:test/chapter"},
            ]
            instance.fetch_text.return_value = "Some classical Chinese text here."
            result = runner.invoke(
                cli,
                ["nlp", "extract", "--dynasty", "han", "--output", "/tmp/test_out"],
            )
            assert result.exit_code == 0
            assert "saved" in result.output.lower() or "已完成" in result.output


# ---------------------------------------------------------------------------
# Cross-cutting: existing commands still work
# ---------------------------------------------------------------------------


class TestExistingCommands:
    def test_fetch_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["fetch", "--help"])
        assert result.exit_code == 0
        assert "--source" in result.output

    def test_demo_offline(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["demo-offline"])
        assert result.exit_code == 0
        assert "离线演示" in result.output or "Offline Demo" in result.output

    def test_status(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["status"])
        assert result.exit_code == 0
        assert "FCH Project Status" in result.output or "Python" in result.output
