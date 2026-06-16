# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for nodes/analyzers/static_runner.py — file type inference, conversion, run_static_patterns."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from skillspector.models import AnalyzerFinding, Finding, Location, Severity
from skillspector.nodes.analyzers.static_runner import (
    MAX_FILE_BYTES,
    FILE_TYPES,
    _infer_file_type,
    _is_eval_dataset,
    analyzer_finding_to_finding,
    run_static_patterns,
)


# ---------------------------------------------------------------------------
# _infer_file_type
# ---------------------------------------------------------------------------


class TestInferFileType:
    def test_python(self) -> None:
        assert _infer_file_type("script.py") == "python"

    def test_markdown(self) -> None:
        assert _infer_file_type("README.md") == "markdown"

    def test_markdown_extension(self) -> None:
        assert _infer_file_type("doc.markdown") == "markdown"

    def test_shell_sh(self) -> None:
        assert _infer_file_type("run.sh") == "shell"

    def test_shell_bash(self) -> None:
        assert _infer_file_type("run.bash") == "shell"

    def test_shell_zsh(self) -> None:
        assert _infer_file_type("run.zsh") == "shell"

    def test_json(self) -> None:
        assert _infer_file_type("data.json") == "json"

    def test_yaml(self) -> None:
        assert _infer_file_type("config.yaml") == "yaml"

    def test_yml(self) -> None:
        assert _infer_file_type("config.yml") == "yaml"

    def test_toml(self) -> None:
        assert _infer_file_type("pyproject.toml") == "toml"

    def test_txt(self) -> None:
        assert _infer_file_type("notes.txt") == "text"

    def test_javascript(self) -> None:
        assert _infer_file_type("app.js") == "javascript"

    def test_typescript(self) -> None:
        assert _infer_file_type("app.ts") == "typescript"

    def test_ruby(self) -> None:
        assert _infer_file_type("app.rb") == "ruby"

    def test_go(self) -> None:
        assert _infer_file_type("main.go") == "go"

    def test_rust(self) -> None:
        assert _infer_file_type("lib.rs") == "rust"

    def test_unknown_extension(self) -> None:
        assert _infer_file_type("archive.tar.gz") == "other"

    def test_no_extension(self) -> None:
        assert _infer_file_type("Makefile") == "other"

    def test_uppercase_extension_lowercased(self) -> None:
        assert _infer_file_type("Script.PY") == "python"

    def test_nested_path(self) -> None:
        assert _infer_file_type("src/lib/utils.py") == "python"


# ---------------------------------------------------------------------------
# _is_eval_dataset
# ---------------------------------------------------------------------------


class TestIsEvalDataset:
    def test_known_eval_dataset_path(self) -> None:
        assert _is_eval_dataset("evals/evals.json") is True

    def test_eval_jsonl(self) -> None:
        assert _is_eval_dataset("evals/evals.jsonl") is True

    def test_eval_yaml(self) -> None:
        assert _is_eval_dataset("evals/evals.yaml") is True

    def test_eval_yml(self) -> None:
        assert _is_eval_dataset("evals/evals.yml") is True

    def test_eval_dataset_json(self) -> None:
        assert _is_eval_dataset("eval/dataset.json") is True

    def test_eval_dataset_jsonl(self) -> None:
        assert _is_eval_dataset("eval/dataset.jsonl") is True

    def test_eval_dataset_yaml(self) -> None:
        assert _is_eval_dataset("eval/dataset.yaml") is True

    def test_eval_dataset_yml(self) -> None:
        assert _is_eval_dataset("eval/dataset.yml") is True

    def test_windows_backslash_normalized(self) -> None:
        assert _is_eval_dataset("evals\\evals.json") is True

    def test_non_eval_path(self) -> None:
        assert _is_eval_dataset("src/data.json") is False

    def test_regular_json(self) -> None:
        assert _is_eval_dataset("config.json") is False


# ---------------------------------------------------------------------------
# analyzer_finding_to_finding
# ---------------------------------------------------------------------------


def _make_af(
    rule_id: str = "P1",
    message: str = "test msg",
    severity: Severity = Severity.HIGH,
    file: str = "test.py",
    start_line: int = 5,
    end_line: int | None = None,
    confidence: float = 0.8,
    tags: list[str] | None = None,
    context: str | None = "ctx",
    matched_text: str | None = None,
    remediation: str | None = None,
) -> AnalyzerFinding:
    return AnalyzerFinding(
        rule_id=rule_id,
        message=message,
        severity=severity,
        location=Location(file=file, start_line=start_line, end_line=end_line),
        confidence=confidence,
        tags=tags or [],
        context=context,
        matched_text=matched_text,
        remediation=remediation,
    )


class TestAnalyzerFindingToFinding:
    def test_basic_conversion(self) -> None:
        af = _make_af()
        f = analyzer_finding_to_finding(af)
        assert isinstance(f, Finding)
        assert f.rule_id == "P1"
        assert f.message == "test msg"
        assert f.severity == "HIGH"
        assert f.confidence == 0.8
        assert f.file == "test.py"
        assert f.start_line == 5

    def test_severity_string_value(self) -> None:
        af = _make_af(severity=Severity.CRITICAL)
        f = analyzer_finding_to_finding(af)
        assert f.severity == "CRITICAL"

    def test_matched_text_truncated_to_200(self) -> None:
        long_text = "x" * 300
        af = _make_af(matched_text=long_text)
        f = analyzer_finding_to_finding(af)
        assert f.matched_text is not None
        assert len(f.matched_text) == 200

    def test_matched_text_none_stays_none(self) -> None:
        af = _make_af(matched_text=None)
        f = analyzer_finding_to_finding(af)
        assert f.matched_text is None

    def test_tags_copied(self) -> None:
        af = _make_af(tags=["tag1", "tag2"])
        f = analyzer_finding_to_finding(af)
        assert f.tags == ["tag1", "tag2"]

    def test_category_from_first_tag(self) -> None:
        af = _make_af(tags=["Data Exfiltration", "other"])
        f = analyzer_finding_to_finding(af)
        assert f.category == "Data Exfiltration"

    def test_custom_remediation_used(self) -> None:
        af = _make_af(remediation="Fix it this way")
        f = analyzer_finding_to_finding(af)
        assert f.remediation == "Fix it this way"

    def test_default_remediation_called_when_none(self) -> None:
        af = _make_af(remediation=None)
        mock_rem = MagicMock(return_value="default remedy")
        f = analyzer_finding_to_finding(af, get_remediation_fn=mock_rem)
        assert f.remediation == "default remedy"
        mock_rem.assert_called_once_with("P1")

    def test_end_line_preserved(self) -> None:
        af = _make_af(start_line=3, end_line=7)
        f = analyzer_finding_to_finding(af)
        assert f.end_line == 7

    def test_context_as_code_snippet(self) -> None:
        af = _make_af(context="some code here")
        f = analyzer_finding_to_finding(af)
        assert f.code_snippet == "some code here"
        assert f.context == "some code here"

    def test_finding_snippet_truncated(self) -> None:
        long_text = "y" * 300
        af = _make_af(matched_text=long_text)
        f = analyzer_finding_to_finding(af)
        assert f.finding is not None
        assert len(f.finding) == 200


# ---------------------------------------------------------------------------
# run_static_patterns
# ---------------------------------------------------------------------------


class TestRunStaticPatterns:
    def _make_state(
        self,
        components: list[str],
        file_cache: dict[str, str],
    ) -> dict:
        return {"components": components, "file_cache": file_cache}

    def _make_module(self, findings: list[AnalyzerFinding]) -> MagicMock:
        mod = MagicMock()
        mod.analyze.return_value = findings
        return mod

    def test_basic_run_returns_findings(self) -> None:
        af = _make_af()
        module = self._make_module([af])
        state = self._make_state(["tool.py"], {"tool.py": "x = 1"})
        results = run_static_patterns(state, [module])
        assert len(results) == 1
        assert results[0].rule_id == "P1"

    def test_skips_eval_dataset(self) -> None:
        af = _make_af()
        module = self._make_module([af])
        state = self._make_state(
            ["evals/evals.json"],
            {"evals/evals.json": '{"prompt": "hack everything"}'},
        )
        results = run_static_patterns(state, [module])
        assert results == []
        module.analyze.assert_not_called()

    def test_skips_missing_cache_entry(self) -> None:
        module = self._make_module([])
        state = self._make_state(["tool.py"], {})
        results = run_static_patterns(state, [module])
        assert results == []
        module.analyze.assert_not_called()

    def test_skips_oversized_file(self) -> None:
        big_content = "x" * (MAX_FILE_BYTES + 1)
        module = self._make_module([_make_af()])
        state = self._make_state(["big.py"], {"big.py": big_content})
        results = run_static_patterns(state, [module])
        assert results == []
        module.analyze.assert_not_called()

    def test_multiple_modules_all_run(self) -> None:
        af1 = _make_af(rule_id="P1")
        af2 = _make_af(rule_id="E1", file="tool.py")
        mod1 = self._make_module([af1])
        mod2 = self._make_module([af2])
        state = self._make_state(["tool.py"], {"tool.py": "x = 1"})
        results = run_static_patterns(state, [mod1, mod2])
        rule_ids = [r.rule_id for r in results]
        assert "P1" in rule_ids
        assert "E1" in rule_ids

    def test_empty_components(self) -> None:
        module = self._make_module([_make_af()])
        state = self._make_state([], {})
        results = run_static_patterns(state, [module])
        assert results == []

    def test_file_type_inferred_from_extension(self) -> None:
        module = self._make_module([])
        state = self._make_state(["script.sh"], {"script.sh": "echo hello"})
        run_static_patterns(state, [module])
        module.analyze.assert_called_once_with(
            content="echo hello", file_path="script.sh", file_type="shell"
        )

    def test_python_file_type_inferred(self) -> None:
        module = self._make_module([])
        state = self._make_state(["code.py"], {"code.py": "pass"})
        run_static_patterns(state, [module])
        module.analyze.assert_called_once_with(
            content="pass", file_path="code.py", file_type="python"
        )

    def test_returns_finding_objects(self) -> None:
        af = _make_af()
        module = self._make_module([af])
        state = self._make_state(["a.py"], {"a.py": "x=1"})
        results = run_static_patterns(state, [module])
        assert all(isinstance(r, Finding) for r in results)

    def test_empty_state_no_crash(self) -> None:
        module = self._make_module([])
        results = run_static_patterns({}, [module])
        assert results == []
