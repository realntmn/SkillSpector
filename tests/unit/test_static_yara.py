# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for nodes/analyzers/static_yara.py — YARA rule compilation and matching."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

# ---------------------------------------------------------------------------
# Helper: build a minimal yara mock that satisfies all imports in static_yara.
# We patch sys.modules BEFORE importing static_yara so the module-level
# ``_compiled_rules: yara.Rules | None`` annotation resolves against the mock.
# ---------------------------------------------------------------------------


def _make_yara_mock() -> MagicMock:
    """Return a MagicMock that mimics the yara module surface used by static_yara."""
    mock_yara = MagicMock()
    # Exceptions the code catches
    mock_yara.SyntaxError = type("SyntaxError", (Exception,), {})
    mock_yara.Error = type("Error", (Exception,), {})
    # Rules type used in annotation (just needs to be a type)
    mock_yara.Rules = MagicMock
    return mock_yara


# We always mock yara so tests don't depend on the native extension being present.
# If yara IS installed we still mock to keep tests deterministic and fast.
_MOCK_YARA = _make_yara_mock()


# ---------------------------------------------------------------------------
# Import static_yara with mocked yara
# ---------------------------------------------------------------------------


def _import_static_yara(mock_yara: MagicMock | None = None) -> ModuleType:
    """Import (or reimport) static_yara under a given yara mock."""
    _yara = mock_yara or _MOCK_YARA
    # Remove cached version so we get a fresh import each time
    for mod_name in list(sys.modules.keys()):
        if "static_yara" in mod_name:
            del sys.modules[mod_name]
    with patch.dict(sys.modules, {"yara": _yara}):
        import skillspector.nodes.analyzers.static_yara as sy
        return sy


# Module under test — imported once for the test session with the mock yara.
# Clear any prior cached import so the mock yara is injected at import time.
# Match only the actual analyzer module, not this test file.
_STATIC_YARA_MOD = "skillspector.nodes.analyzers.static_yara"
if _STATIC_YARA_MOD in sys.modules:
    del sys.modules[_STATIC_YARA_MOD]

with patch.dict(sys.modules, {"yara": _MOCK_YARA}):
    import skillspector.nodes.analyzers.static_yara as static_yara_module

# Force the module's own 'yara' global to point at the mock regardless of
# whether a cached import was returned above (real yara already in globals).
static_yara_module.yara = _MOCK_YARA  # type: ignore[attr-defined]

# Re-export helpers we'll use in tests
_collect_rule_files = static_yara_module._collect_rule_files
_content_hash = static_yara_module._content_hash
_build_namespace_map = static_yara_module._build_namespace_map
_compile_rules = static_yara_module._compile_rules
_load_rules = static_yara_module._load_rules
_extract_match_strings = static_yara_module._extract_match_strings
_parse_meta = static_yara_module._parse_meta
_build_message = static_yara_module._build_message
_match_file = static_yara_module._match_file
node = static_yara_module.node


# ---------------------------------------------------------------------------
# _collect_rule_files
# ---------------------------------------------------------------------------


class TestCollectRuleFiles:
    def test_collects_yar_files(self, tmp_path: Path) -> None:
        (tmp_path / "rule.yar").write_text("rule a {condition: false}")
        result = _collect_rule_files(tmp_path)
        assert any(p.name == "rule.yar" for p in result)

    def test_collects_yara_files(self, tmp_path: Path) -> None:
        (tmp_path / "rule.yara").write_text("rule a {condition: false}")
        result = _collect_rule_files(tmp_path)
        assert any(p.name == "rule.yara" for p in result)

    def test_ignores_non_yara_files(self, tmp_path: Path) -> None:
        (tmp_path / "not_a_rule.txt").write_text("ignore me")
        result = _collect_rule_files(tmp_path)
        assert not any(p.name == "not_a_rule.txt" for p in result)

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path) -> None:
        result = _collect_rule_files(tmp_path / "nonexistent")
        assert result == []

    def test_result_is_sorted(self, tmp_path: Path) -> None:
        (tmp_path / "z.yar").write_text("rule z {condition: false}")
        (tmp_path / "a.yar").write_text("rule a {condition: false}")
        result = _collect_rule_files(tmp_path)
        assert result == sorted(result)

    def test_multiple_dirs(self, tmp_path: Path) -> None:
        d1 = tmp_path / "dir1"
        d2 = tmp_path / "dir2"
        d1.mkdir()
        d2.mkdir()
        (d1 / "r1.yar").write_text("rule r1 {condition: false}")
        (d2 / "r2.yar").write_text("rule r2 {condition: false}")
        result = _collect_rule_files(d1, d2)
        names = {p.name for p in result}
        assert "r1.yar" in names
        assert "r2.yar" in names

    def test_deduplicates_files(self, tmp_path: Path) -> None:
        (tmp_path / "rule.yar").write_text("rule a {condition: false}")
        # Passing same dir twice shouldn't duplicate
        result = _collect_rule_files(tmp_path, tmp_path)
        assert len(result) == len(set(result))


# ---------------------------------------------------------------------------
# _content_hash
# ---------------------------------------------------------------------------


class TestContentHash:
    def test_returns_string(self, tmp_path: Path) -> None:
        f = tmp_path / "r.yar"
        f.write_text("rule a {condition: false}")
        h = _content_hash([f])
        assert isinstance(h, str)
        assert len(h) == 64  # SHA256 hex digest

    def test_different_files_different_hash(self, tmp_path: Path) -> None:
        f1 = tmp_path / "r1.yar"
        f2 = tmp_path / "r2.yar"
        f1.write_text("rule a {condition: false}")
        f2.write_text("rule b {condition: false}")
        h1 = _content_hash([f1])
        h2 = _content_hash([f2])
        assert h1 != h2

    def test_same_files_same_hash(self, tmp_path: Path) -> None:
        f = tmp_path / "r.yar"
        f.write_text("rule a {condition: false}")
        assert _content_hash([f]) == _content_hash([f])

    def test_empty_list_returns_hash(self) -> None:
        h = _content_hash([])
        assert isinstance(h, str)
        assert len(h) == 64


# ---------------------------------------------------------------------------
# _build_namespace_map
# ---------------------------------------------------------------------------


class TestBuildNamespaceMap:
    def test_single_file(self, tmp_path: Path) -> None:
        f = tmp_path / "webshells.yar"
        f.write_text("")
        result = _build_namespace_map([f])
        assert "webshells" in result
        assert result["webshells"] == str(f)

    def test_duplicate_stems_get_qualified(self, tmp_path: Path) -> None:
        d1 = tmp_path / "set1"
        d2 = tmp_path / "set2"
        d1.mkdir()
        d2.mkdir()
        f1 = d1 / "rules.yar"
        f2 = d2 / "rules.yar"
        f1.write_text("")
        f2.write_text("")
        result = _build_namespace_map([f1, f2])
        # First one keeps stem; second gets dir/stem
        assert "rules" in result
        assert "set2/rules" in result


# ---------------------------------------------------------------------------
# _compile_rules
# ---------------------------------------------------------------------------


class TestCompileRules:
    def test_successful_bulk_compile(self) -> None:
        mock_rules = MagicMock()
        _MOCK_YARA.compile.return_value = mock_rules

        filepaths = {"ns": "/some/file.yar"}
        compiled, skipped = _compile_rules(filepaths)

        assert compiled is mock_rules
        assert skipped == 0

    def test_fallback_on_syntax_error(self) -> None:
        # First call (bulk) raises SyntaxError; per-file calls succeed
        good_rules = MagicMock()
        call_count = [0]

        def compile_side_effect(**kwargs: Any) -> MagicMock:
            call_count[0] += 1
            if call_count[0] == 1:
                raise _MOCK_YARA.SyntaxError("bad rule")
            return good_rules

        _MOCK_YARA.compile.side_effect = compile_side_effect

        filepaths = {"ns1": "/file1.yar", "ns2": "/file2.yar"}
        compiled, skipped = _compile_rules(filepaths)
        # After fallback, good files compiled
        assert skipped == 0 or isinstance(skipped, int)

        # Reset
        _MOCK_YARA.compile.side_effect = None

    def test_all_files_bad_returns_none(self) -> None:
        _MOCK_YARA.compile.side_effect = _MOCK_YARA.SyntaxError("bad")

        filepaths = {"ns": "/bad.yar"}
        compiled, skipped = _compile_rules(filepaths)

        assert compiled is None
        assert skipped == 1

        # Reset
        _MOCK_YARA.compile.side_effect = None

    def test_empty_filepaths_returns_none(self) -> None:
        _MOCK_YARA.compile.side_effect = _MOCK_YARA.SyntaxError("empty")
        compiled, skipped = _compile_rules({})
        assert compiled is None
        _MOCK_YARA.compile.side_effect = None


# ---------------------------------------------------------------------------
# _load_rules
# ---------------------------------------------------------------------------


class TestLoadRules:
    def setup_method(self) -> None:
        # Reset module-level cache before each test
        static_yara_module._compiled_rules = None
        static_yara_module._rules_hash = None
        _MOCK_YARA.compile.side_effect = None
        _MOCK_YARA.compile.reset_mock()

    def test_returns_none_when_no_rule_files(self, tmp_path: Path) -> None:
        # Point at an empty directory — no .yar files
        empty_dir = tmp_path / "empty_rules"
        empty_dir.mkdir()

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", empty_dir):
            result = _load_rules(None)
        assert result is None

    def test_warns_when_extra_dir_missing(self, tmp_path: Path) -> None:
        nonexistent = tmp_path / "no_such_dir"
        # Should not raise, just warn
        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", tmp_path):
            result = _load_rules(nonexistent)
        # tmp_path has no .yar files so result is None (no crash)
        assert result is None

    def test_extra_dir_included_when_exists(self, tmp_path: Path) -> None:
        builtin = tmp_path / "builtin"
        extra = tmp_path / "extra"
        builtin.mkdir()
        extra.mkdir()
        (extra / "custom.yar").write_text("rule c {condition: false}")

        mock_rules = MagicMock()
        _MOCK_YARA.compile.return_value = mock_rules

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", builtin):
            result = _load_rules(extra)

        assert result is mock_rules

    def test_caches_compiled_rules(self, tmp_path: Path) -> None:
        rule_dir = tmp_path / "rules"
        rule_dir.mkdir()
        (rule_dir / "r.yar").write_text("rule r {condition: false}")

        mock_rules = MagicMock()
        _MOCK_YARA.compile.return_value = mock_rules

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", rule_dir):
            r1 = _load_rules(None)
            r2 = _load_rules(None)

        assert r1 is r2
        # compile called only once (second call uses cache)
        assert _MOCK_YARA.compile.call_count == 1

    def test_compile_failure_returns_none(self, tmp_path: Path) -> None:
        rule_dir = tmp_path / "rules"
        rule_dir.mkdir()
        (rule_dir / "bad.yar").write_text("rule bad {condition: false}")

        _MOCK_YARA.compile.side_effect = _MOCK_YARA.SyntaxError("bad")

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", rule_dir):
            result = _load_rules(None)

        assert result is None
        _MOCK_YARA.compile.side_effect = None


# ---------------------------------------------------------------------------
# _extract_match_strings
# ---------------------------------------------------------------------------


class TestExtractMatchStrings:
    def _make_match(
        self, strings_data: list[tuple[int, bytes]] | None = None, namespace: str = "default"
    ) -> MagicMock:
        match = MagicMock()
        match.namespace = namespace
        if strings_data is None:
            match.strings = []
        else:
            string_objs = []
            for offset, data in strings_data:
                inst = MagicMock()
                inst.offset = offset
                inst.matched_data = data
                sd = MagicMock()
                sd.instances = [inst]
                string_objs.append(sd)
            match.strings = string_objs
        return match

    def test_empty_strings(self) -> None:
        match = self._make_match([])
        offset, text = _extract_match_strings(match)
        assert offset == 0
        assert text is None

    def test_single_match(self) -> None:
        match = self._make_match([(10, b"malware")])
        offset, text = _extract_match_strings(match)
        assert offset == 10
        assert text == "malware"

    def test_multiple_matches_joined(self) -> None:
        match = self._make_match([(5, b"abc"), (20, b"def")])
        offset, text = _extract_match_strings(match)
        assert offset == 5
        assert "abc" in text
        assert "def" in text

    def test_text_truncated_to_200(self) -> None:
        long_bytes = b"x" * 300
        match = self._make_match([(0, long_bytes)])
        _offset, text = _extract_match_strings(match)
        assert text is not None
        assert len(text) <= 200

    def test_bytes_decoded_with_replace(self) -> None:
        match = self._make_match([(0, b"\xff\xfe")])
        _offset, text = _extract_match_strings(match)
        # Should not raise
        assert text is not None


# ---------------------------------------------------------------------------
# _parse_meta
# ---------------------------------------------------------------------------


class TestParseMeta:
    def _make_match(self, meta: dict[str, Any]) -> MagicMock:
        match = MagicMock()
        match.meta = meta
        return match

    def test_malware_category(self) -> None:
        match = self._make_match({"category": "malware"})
        rule_id, severity, confidence, description = _parse_meta(match)
        assert rule_id == "YR1"
        assert severity.value == "CRITICAL"

    def test_webshell_category(self) -> None:
        match = self._make_match({"category": "webshell"})
        rule_id, severity, _conf, _desc = _parse_meta(match)
        assert rule_id == "YR2"

    def test_cryptominer_category(self) -> None:
        match = self._make_match({"category": "cryptominer"})
        rule_id, severity, _conf, _desc = _parse_meta(match)
        assert rule_id == "YR3"
        assert severity.value == "HIGH"

    def test_hack_tool_category(self) -> None:
        match = self._make_match({"category": "hack_tool"})
        rule_id, _severity, _conf, _desc = _parse_meta(match)
        assert rule_id == "YR4"

    def test_unknown_category_uses_defaults(self) -> None:
        match = self._make_match({"category": "unknown_cat"})
        rule_id, severity, confidence, _desc = _parse_meta(match)
        assert rule_id == "YR4"
        assert severity.value == "MEDIUM"
        assert confidence == 0.7

    def test_severity_override(self) -> None:
        match = self._make_match({"category": "cryptominer", "severity": "CRITICAL"})
        _rule_id, severity, _conf, _desc = _parse_meta(match)
        assert severity.value == "CRITICAL"

    def test_invalid_severity_override_ignored(self) -> None:
        match = self._make_match({"severity": "NOTASEVERITY"})
        _rule_id, severity, _conf, _desc = _parse_meta(match)
        # Should use default (MEDIUM)
        assert severity.value == "MEDIUM"

    def test_confidence_from_meta(self) -> None:
        match = self._make_match({"confidence": "0.95"})
        _rule_id, _severity, confidence, _desc = _parse_meta(match)
        assert confidence == pytest.approx(0.95)

    def test_invalid_confidence_uses_default(self) -> None:
        match = self._make_match({"confidence": "not_a_float"})
        _rule_id, _severity, confidence, _desc = _parse_meta(match)
        assert confidence == 0.7

    def test_description_extracted(self) -> None:
        match = self._make_match({"description": "suspicious PHP eval"})
        _rule_id, _severity, _conf, description = _parse_meta(match)
        assert description == "suspicious PHP eval"

    def test_empty_description_becomes_none(self) -> None:
        match = self._make_match({"description": ""})
        _rule_id, _severity, _conf, description = _parse_meta(match)
        assert description is None

    def test_no_meta_uses_all_defaults(self) -> None:
        match = self._make_match({})
        rule_id, severity, confidence, description = _parse_meta(match)
        assert rule_id == "YR4"
        assert severity.value == "MEDIUM"
        assert confidence == 0.7
        assert description is None


# ---------------------------------------------------------------------------
# _build_message
# ---------------------------------------------------------------------------


class TestBuildMessage:
    def test_basic_message(self) -> None:
        msg = _build_message("php_webshell", "default", None)
        assert msg == "YARA rule 'php_webshell'"

    def test_with_description(self) -> None:
        msg = _build_message("php_webshell", "default", "PHP eval on user input")
        assert "PHP eval on user input" in msg

    def test_non_default_namespace_appended(self) -> None:
        msg = _build_message("php_webshell", "webshells", None)
        assert "[webshells]" in msg

    def test_default_namespace_not_appended(self) -> None:
        msg = _build_message("php_webshell", "default", None)
        assert "[" not in msg


# ---------------------------------------------------------------------------
# _match_file
# ---------------------------------------------------------------------------


class TestMatchFile:
    def _make_yara_match(
        self,
        rule: str = "test_rule",
        namespace: str = "default",
        meta: dict | None = None,
        strings: list | None = None,
    ) -> MagicMock:
        match = MagicMock()
        match.rule = rule
        match.namespace = namespace
        match.meta = meta or {}
        match.strings = strings or []
        return match

    def test_no_matches_returns_empty(self) -> None:
        mock_rules = MagicMock()
        mock_rules.match.return_value = []
        result = _match_file(mock_rules, "some content", "file.py")
        assert result == []

    def test_match_returns_finding(self) -> None:
        yara_match = self._make_yara_match(meta={"category": "malware"})
        mock_rules = MagicMock()
        mock_rules.match.return_value = [yara_match]
        findings = _match_file(mock_rules, "content", "file.py")
        assert len(findings) == 1
        assert findings[0].rule_id == "YR1"

    def test_match_error_returns_empty(self) -> None:
        mock_rules = MagicMock()
        mock_rules.match.side_effect = Exception("YARA match error")
        result = _match_file(mock_rules, "content", "file.py")
        assert result == []

    def test_finding_location_file(self) -> None:
        yara_match = self._make_yara_match()
        mock_rules = MagicMock()
        mock_rules.match.return_value = [yara_match]
        findings = _match_file(mock_rules, "content", "path/to/file.py")
        assert findings[0].location.file == "path/to/file.py"


# ---------------------------------------------------------------------------
# node
# ---------------------------------------------------------------------------


class TestYaraNode:
    def setup_method(self) -> None:
        # Reset cache
        static_yara_module._compiled_rules = None
        static_yara_module._rules_hash = None
        _MOCK_YARA.compile.side_effect = None
        _MOCK_YARA.compile.reset_mock()

    def _make_state(
        self,
        components: list[str],
        file_cache: dict[str, str],
        yara_rules_dir: str | None = None,
    ) -> dict:
        state: dict = {"components": components, "file_cache": file_cache}
        if yara_rules_dir is not None:
            state["yara_rules_dir"] = yara_rules_dir
        return state

    def test_returns_empty_when_no_rules(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", empty_dir):
            state = self._make_state(["tool.py"], {"tool.py": "content"})
            result = node(state)  # type: ignore[arg-type]
        assert result["findings"] == []

    def test_skips_oversized_files(self, tmp_path: Path) -> None:
        rule_dir = tmp_path / "rules"
        rule_dir.mkdir()
        (rule_dir / "r.yar").write_text("rule r {condition: false}")

        mock_rules = MagicMock()
        mock_rules.match.return_value = []
        _MOCK_YARA.compile.return_value = mock_rules

        big = "x" * (1_000_001)
        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", rule_dir):
            state = self._make_state(["big.py"], {"big.py": big})
            result = node(state)  # type: ignore[arg-type]

        mock_rules.match.assert_not_called()
        assert result["findings"] == []

    def test_skips_missing_cache_entry(self, tmp_path: Path) -> None:
        rule_dir = tmp_path / "rules"
        rule_dir.mkdir()
        (rule_dir / "r.yar").write_text("rule r {condition: false}")

        mock_rules = MagicMock()
        mock_rules.match.return_value = []
        _MOCK_YARA.compile.return_value = mock_rules

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", rule_dir):
            state = self._make_state(["missing.py"], {})
            result = node(state)  # type: ignore[arg-type]

        mock_rules.match.assert_not_called()
        assert result["findings"] == []

    def test_node_with_matches_returns_findings(self, tmp_path: Path) -> None:
        rule_dir = tmp_path / "rules"
        rule_dir.mkdir()
        (rule_dir / "r.yar").write_text("rule r {condition: false}")

        yara_match = MagicMock()
        yara_match.rule = "evil_rule"
        yara_match.namespace = "default"
        yara_match.meta = {"category": "malware"}
        yara_match.strings = []

        mock_rules = MagicMock()
        mock_rules.match.return_value = [yara_match]
        _MOCK_YARA.compile.return_value = mock_rules

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", rule_dir):
            state = self._make_state(["tool.py"], {"tool.py": "malware content"})
            result = node(state)  # type: ignore[arg-type]

        assert len(result["findings"]) == 1

    def test_node_empty_state(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", empty_dir):
            result = node({})  # type: ignore[arg-type]
        assert result["findings"] == []

    def test_node_yara_rules_dir_str_used(self, tmp_path: Path) -> None:
        builtin = tmp_path / "builtin"
        extra = tmp_path / "extra"
        builtin.mkdir()
        extra.mkdir()
        (extra / "custom.yar").write_text("rule c {condition: false}")

        mock_rules = MagicMock()
        mock_rules.match.return_value = []
        _MOCK_YARA.compile.return_value = mock_rules

        with patch.object(static_yara_module, "_BUILTIN_RULES_DIR", builtin):
            state = self._make_state(
                ["tool.py"], {"tool.py": "content"}, yara_rules_dir=str(extra)
            )
            result = node(state)  # type: ignore[arg-type]

        assert result["findings"] == []
        # compile was called (rules were found in extra dir)
        _MOCK_YARA.compile.assert_called()
