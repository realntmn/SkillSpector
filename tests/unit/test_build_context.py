# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for nodes/build_context.py — skill directory walking and context building."""

from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import patch

from skillspector.nodes.build_context import (
    _resolve_skill_dir,
    _walk_skill_files,
    _infer_file_type,
    _count_lines,
    _build_component_metadata,
    _read_file_cache,
    _parse_manifest,
    build_context,
)


# ---------------------------------------------------------------------------
# _resolve_skill_dir
# ---------------------------------------------------------------------------


class TestResolveSkillDir:
    def test_valid_directory(self, tmp_path: Path) -> None:
        state = {"skill_path": str(tmp_path)}
        result = _resolve_skill_dir(state)  # type: ignore[arg-type]
        assert result == tmp_path.resolve()

    def test_missing_skill_path_raises(self) -> None:
        with pytest.raises(ValueError, match="skill_path is required"):
            _resolve_skill_dir({})  # type: ignore[arg-type]

    def test_none_skill_path_raises(self) -> None:
        with pytest.raises(ValueError, match="skill_path is required"):
            _resolve_skill_dir({"skill_path": None})  # type: ignore[arg-type]

    def test_empty_string_raises(self) -> None:
        with pytest.raises(ValueError, match="skill_path is required"):
            _resolve_skill_dir({"skill_path": "   "})  # type: ignore[arg-type]

    def test_nonexistent_path_raises(self) -> None:
        with pytest.raises(ValueError, match="is not an existing directory"):
            _resolve_skill_dir({"skill_path": "/nonexistent/path/that/does/not/exist"})  # type: ignore[arg-type]

    def test_file_path_raises(self, tmp_path: Path) -> None:
        f = tmp_path / "not_a_dir.txt"
        f.write_text("hello")
        with pytest.raises(ValueError, match="is not an existing directory"):
            _resolve_skill_dir({"skill_path": str(f)})  # type: ignore[arg-type]

    def test_non_string_raises(self) -> None:
        with pytest.raises(ValueError, match="skill_path is required"):
            _resolve_skill_dir({"skill_path": 123})  # type: ignore[arg-type]

    def test_oserror_on_resolve_raises_value_error(self) -> None:
        with patch.object(Path, "resolve", side_effect=OSError("resolve failed")):
            with pytest.raises(ValueError, match="Invalid skill_path"):
                _resolve_skill_dir({"skill_path": "/some/path"})  # type: ignore[arg-type]

    def test_runtime_error_on_resolve_raises_value_error(self) -> None:
        with patch.object(Path, "resolve", side_effect=RuntimeError("loop")):
            with pytest.raises(ValueError, match="Invalid skill_path"):
                _resolve_skill_dir({"skill_path": "/some/path"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _walk_skill_files
# ---------------------------------------------------------------------------


class TestWalkSkillFiles:
    def test_finds_regular_files(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("# skill")
        (tmp_path / "tool.py").write_text("print('hi')")
        result = _walk_skill_files(tmp_path)
        assert "SKILL.md" in result
        assert "tool.py" in result

    def test_skips_dot_git(self, tmp_path: Path) -> None:
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("[core]")
        result = _walk_skill_files(tmp_path)
        assert not any(".git" in p for p in result)

    def test_skips_pycache(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "module.cpython-311.pyc").write_bytes(b"\x00\x00")
        result = _walk_skill_files(tmp_path)
        assert not any("__pycache__" in p for p in result)

    def test_skips_venv(self, tmp_path: Path) -> None:
        venv_dir = tmp_path / ".venv"
        venv_dir.mkdir()
        (venv_dir / "activate").write_text("#!/bin/sh")
        result = _walk_skill_files(tmp_path)
        assert not any(".venv" in p for p in result)

    def test_skips_node_modules(self, tmp_path: Path) -> None:
        nm = tmp_path / "node_modules"
        nm.mkdir()
        (nm / "lodash.js").write_text("/* lodash */")
        result = _walk_skill_files(tmp_path)
        assert not any("node_modules" in p for p in result)

    def test_skips_hidden_files(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("SECRET=abc")
        result = _walk_skill_files(tmp_path)
        assert ".env" not in result

    def test_keeps_dot_claude_files(self, tmp_path: Path) -> None:
        (tmp_path / ".claude_config").write_text("config data")
        result = _walk_skill_files(tmp_path)
        assert ".claude_config" in result

    def test_relative_to_value_error_skips_path(self, tmp_path: Path) -> None:
        # Simulate item.relative_to raising ValueError (path not under skill_dir).
        (tmp_path / "file.py").write_text("x=1")
        with patch.object(Path, "relative_to", side_effect=ValueError("not relative")):
            result = _walk_skill_files(tmp_path)
        # All files skipped due to the ValueError
        assert result == []

    def test_result_is_sorted(self, tmp_path: Path) -> None:
        (tmp_path / "z_last.py").write_text("")
        (tmp_path / "a_first.py").write_text("")
        (tmp_path / "m_middle.py").write_text("")
        result = _walk_skill_files(tmp_path)
        assert result == sorted(result)

    def test_empty_directory(self, tmp_path: Path) -> None:
        result = _walk_skill_files(tmp_path)
        assert result == []

    def test_nested_files(self, tmp_path: Path) -> None:
        subdir = tmp_path / "src"
        subdir.mkdir()
        (subdir / "main.py").write_text("x = 1")
        result = _walk_skill_files(tmp_path)
        assert "src/main.py" in result


# ---------------------------------------------------------------------------
# _infer_file_type
# ---------------------------------------------------------------------------


class TestInferFileType:
    def test_python(self) -> None:
        assert _infer_file_type("script.py") == "python"

    def test_markdown(self) -> None:
        assert _infer_file_type("README.md") == "markdown"

    def test_yaml(self) -> None:
        assert _infer_file_type("config.yaml") == "yaml"

    def test_yml(self) -> None:
        assert _infer_file_type("config.yml") == "yaml"

    def test_json(self) -> None:
        assert _infer_file_type("data.json") == "json"

    def test_shell(self) -> None:
        assert _infer_file_type("run.sh") == "shell"

    def test_typescript(self) -> None:
        assert _infer_file_type("app.ts") == "typescript"

    def test_unknown_extension(self) -> None:
        assert _infer_file_type("archive.tar.gz") == "other"

    def test_no_extension(self) -> None:
        assert _infer_file_type("Makefile") == "other"


# ---------------------------------------------------------------------------
# _count_lines
# ---------------------------------------------------------------------------


class TestCountLines:
    def test_counts_lines(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("line1\nline2\nline3\n")
        assert _count_lines(f) == 3

    def test_single_line_no_newline(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hello")
        assert _count_lines(f) == 1

    def test_empty_file(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.txt"
        f.write_text("")
        assert _count_lines(f) == 0

    def test_oserror_returns_zero(self, tmp_path: Path) -> None:
        f = tmp_path / "missing.txt"
        # File doesn't exist, should return 0 gracefully
        assert _count_lines(f) == 0

    def test_oserror_on_read_returns_zero(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("line1\nline2\n")
        with patch.object(Path, "read_text", side_effect=OSError("permission denied")):
            assert _count_lines(f) == 0


# ---------------------------------------------------------------------------
# _build_component_metadata
# ---------------------------------------------------------------------------


class TestBuildComponentMetadata:
    def test_basic_metadata(self, tmp_path: Path) -> None:
        (tmp_path / "tool.py").write_text("x = 1\ny = 2\n")
        metadata, has_exec = _build_component_metadata(tmp_path, ["tool.py"])
        assert len(metadata) == 1
        m = metadata[0]
        assert m["path"] == "tool.py"
        assert m["type"] == "python"
        assert m["executable"] is True
        assert m["lines"] == 2

    def test_has_executable_scripts_false_for_markdown(self, tmp_path: Path) -> None:
        (tmp_path / "README.md").write_text("# Hi\n")
        _metadata, has_exec = _build_component_metadata(tmp_path, ["README.md"])
        assert has_exec is False

    def test_has_executable_scripts_true_for_python(self, tmp_path: Path) -> None:
        (tmp_path / "script.py").write_text("pass\n")
        _metadata, has_exec = _build_component_metadata(tmp_path, ["script.py"])
        assert has_exec is True

    def test_skips_missing_files(self, tmp_path: Path) -> None:
        metadata, _has_exec = _build_component_metadata(tmp_path, ["nonexistent.py"])
        assert metadata == []

    def test_multiple_files(self, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("pass")
        (tmp_path / "b.md").write_text("# doc")
        metadata, has_exec = _build_component_metadata(tmp_path, ["a.py", "b.md"])
        assert len(metadata) == 2
        assert has_exec is True

    def test_size_bytes_populated(self, tmp_path: Path) -> None:
        content = "x = 1\n"
        (tmp_path / "script.py").write_text(content)
        metadata, _ = _build_component_metadata(tmp_path, ["script.py"])
        assert metadata[0]["size_bytes"] == len(content.encode())

    def test_stat_oserror_falls_back_to_zero(self, tmp_path: Path) -> None:
        script = tmp_path / "script.py"
        script.write_text("pass\n")
        # We call stat() twice: once via is_file() and once explicitly for st_size.
        # To let is_file() succeed but fail the size stat, we use a call-count approach.
        original_stat = Path.stat
        call_counts: dict[str, int] = {}

        def patched_stat(self: Path, *args: object, **kwargs: object) -> object:
            key = str(self)
            call_counts[key] = call_counts.get(key, 0) + 1
            # First call (from is_file) succeeds; second call (for st_size) fails
            if self == script and call_counts[key] >= 2:
                raise OSError("stat failed")
            return original_stat(self, *args, **kwargs)

        with patch.object(Path, "stat", patched_stat):
            metadata, _ = _build_component_metadata(tmp_path, ["script.py"])
        # Should still have an entry with size_bytes=0
        assert len(metadata) == 1
        assert metadata[0]["size_bytes"] == 0


# ---------------------------------------------------------------------------
# _read_file_cache
# ---------------------------------------------------------------------------


class TestReadFileCache:
    def test_reads_file_content(self, tmp_path: Path) -> None:
        content = "print('hello')\n"
        (tmp_path / "script.py").write_text(content)
        cache = _read_file_cache(tmp_path, ["script.py"])
        assert cache["script.py"] == content

    def test_skips_missing_file(self, tmp_path: Path) -> None:
        cache = _read_file_cache(tmp_path, ["missing.py"])
        assert "missing.py" not in cache

    def test_multiple_files(self, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("a = 1")
        (tmp_path / "b.py").write_text("b = 2")
        cache = _read_file_cache(tmp_path, ["a.py", "b.py"])
        assert "a.py" in cache
        assert "b.py" in cache

    def test_empty_components(self, tmp_path: Path) -> None:
        cache = _read_file_cache(tmp_path, [])
        assert cache == {}

    def test_oserror_on_read_stores_empty_string(self, tmp_path: Path) -> None:
        (tmp_path / "locked.py").write_text("content")
        with patch.object(Path, "read_text", side_effect=OSError("permission denied")):
            cache = _read_file_cache(tmp_path, ["locked.py"])
        # Falls back to empty string
        assert cache.get("locked.py") == ""


# ---------------------------------------------------------------------------
# _parse_manifest
# ---------------------------------------------------------------------------


class TestParseManifest:
    def test_valid_skill_md(self, tmp_path: Path) -> None:
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text(
            "---\n"
            "name: my-skill\n"
            "description: Does stuff\n"
            "triggers:\n"
            "  - keyword1\n"
            "  - keyword2\n"
            "permissions:\n"
            "  - read_files\n"
            "---\n"
            "# My Skill\n"
        )
        manifest = _parse_manifest(tmp_path)
        assert manifest["name"] == "my-skill"
        assert manifest["description"] == "Does stuff"
        assert "keyword1" in manifest["triggers"]
        assert "read_files" in manifest["permissions"]

    def test_lowercase_skill_md(self, tmp_path: Path) -> None:
        skill_md = tmp_path / "skill.md"
        skill_md.write_text("---\nname: lowercase\n---\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest["name"] == "lowercase"

    def test_no_manifest_returns_empty(self, tmp_path: Path) -> None:
        manifest = _parse_manifest(tmp_path)
        assert manifest == {}

    def test_no_frontmatter_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("# Just a heading\nNo frontmatter here\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest == {}

    def test_unclosed_frontmatter_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("---\nname: broken\n# no closing ---\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest == {}

    def test_invalid_yaml_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("---\n: : invalid yaml :::\n---\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest == {}

    def test_non_dict_yaml_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("---\n- item1\n- item2\n---\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest == {}

    def test_triggers_non_list_becomes_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("---\nname: t\ntriggers: not_a_list\n---\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest["triggers"] == []

    def test_permissions_non_list_becomes_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("---\nname: t\npermissions: not_a_list\n---\n")
        manifest = _parse_manifest(tmp_path)
        assert manifest["permissions"] == []

    def test_parameters_preserved_as_dicts(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text(
            "---\n"
            "name: t\n"
            "parameters:\n"
            "  - name: input\n"
            "    type: string\n"
            "---\n"
        )
        manifest = _parse_manifest(tmp_path)
        params = manifest["parameters"]
        assert isinstance(params, list)
        assert len(params) == 1
        assert params[0]["name"] == "input"

    def test_oserror_on_manifest_read_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text("---\nname: skill\n---\n")
        with patch.object(Path, "read_text", side_effect=OSError("permission denied")):
            manifest = _parse_manifest(tmp_path)
        assert manifest == {}

    def test_parameters_non_dicts_filtered(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text(
            "---\n"
            "name: t\n"
            "parameters:\n"
            "  - just_a_string\n"
            "  - name: valid\n"
            "    type: int\n"
            "---\n"
        )
        manifest = _parse_manifest(tmp_path)
        params = manifest["parameters"]
        # Only dict items kept
        assert all(isinstance(p, dict) for p in params)


# ---------------------------------------------------------------------------
# build_context (integration)
# ---------------------------------------------------------------------------


class TestBuildContext:
    def test_full_build_context(self, tmp_path: Path) -> None:
        (tmp_path / "SKILL.md").write_text(
            "---\nname: test-skill\ndescription: A test\n---\n# Test Skill\n"
        )
        (tmp_path / "tool.py").write_text("def run(): pass\n")
        (tmp_path / "README.md").write_text("# Docs\n")

        state = {"skill_path": str(tmp_path)}
        result = build_context(state)  # type: ignore[arg-type]

        assert "components" in result
        assert "file_cache" in result
        assert "manifest" in result
        assert "component_metadata" in result
        assert "has_executable_scripts" in result
        assert result["ast_cache"] == {}
        assert result["previous_manifest"] is None
        assert result["manifest"]["name"] == "test-skill"
        assert "tool.py" in result["components"]
        assert result["has_executable_scripts"] is True

    def test_raises_on_missing_skill_path(self) -> None:
        with pytest.raises(ValueError, match="skill_path is required"):
            build_context({})  # type: ignore[arg-type]

    def test_raises_on_invalid_dir(self) -> None:
        with pytest.raises(ValueError, match="is not an existing directory"):
            build_context({"skill_path": "/no/such/path"})  # type: ignore[arg-type]

    def test_empty_skill_directory(self, tmp_path: Path) -> None:
        state = {"skill_path": str(tmp_path)}
        result = build_context(state)  # type: ignore[arg-type]
        assert result["components"] == []
        assert result["file_cache"] == {}
        assert result["manifest"] == {}

    def test_model_config_present(self, tmp_path: Path) -> None:
        state = {"skill_path": str(tmp_path)}
        result = build_context(state)  # type: ignore[arg-type]
        assert "model_config" in result
        assert isinstance(result["model_config"], dict)

    def test_file_cache_contains_content(self, tmp_path: Path) -> None:
        content = "secret_content = True\n"
        (tmp_path / "data.py").write_text(content)
        state = {"skill_path": str(tmp_path)}
        result = build_context(state)  # type: ignore[arg-type]
        assert result["file_cache"]["data.py"] == content

    def test_skips_git_directory(self, tmp_path: Path) -> None:
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "HEAD").write_text("ref: refs/heads/main")
        (tmp_path / "tool.py").write_text("pass")
        state = {"skill_path": str(tmp_path)}
        result = build_context(state)  # type: ignore[arg-type]
        assert not any(".git" in c for c in result["components"])

    def test_has_executable_false_when_only_markdown(self, tmp_path: Path) -> None:
        (tmp_path / "README.md").write_text("# Hi")
        state = {"skill_path": str(tmp_path)}
        result = build_context(state)  # type: ignore[arg-type]
        assert result["has_executable_scripts"] is False
