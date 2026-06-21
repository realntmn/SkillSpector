# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the meta_analyzer graph node and its helper functions.

Covers the parts not exercised by ``tests/nodes/test_llm_analyzer_base.py``:
``_format_metadata``, ``_fallback_filtered``, the stringified-assessment
validator, and the ``meta_analyzer`` node function (no-findings, ``use_llm``
False, LLM success, LLM failure fallback, and ``ValueError`` propagation).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from skillspector.models import Finding
from skillspector.nodes.meta_analyzer import (
    MetaAnalyzerResult,
    _fallback_filtered,
    _format_metadata,
    meta_analyzer,
)

NODE_TARGET = "skillspector.nodes.meta_analyzer.LLMMetaAnalyzer"


# ---------------------------------------------------------------------------
# _format_metadata
# ---------------------------------------------------------------------------


class TestFormatMetadata:
    def test_empty_manifest(self) -> None:
        assert _format_metadata({}) == "No metadata available"

    def test_name_only(self) -> None:
        assert _format_metadata({"name": "my-skill"}) == "Name: my-skill"

    def test_description_only(self) -> None:
        assert _format_metadata({"description": "does things"}) == "Description: does things"

    def test_all_fields(self) -> None:
        text = _format_metadata(
            {
                "name": "my-skill",
                "description": "does things",
                "triggers": ["on_save", "on_open"],
                "permissions": ["read", "write"],
            }
        )
        assert "Name: my-skill" in text
        assert "Description: does things" in text
        assert "Triggers: on_save, on_open" in text
        assert "Permissions: read, write" in text

    def test_falsy_values_skipped(self) -> None:
        """Empty/None values do not produce blank lines."""
        text = _format_metadata(
            {"name": "", "description": None, "triggers": [], "permissions": None}
        )
        assert text == "No metadata available"

    def test_non_string_trigger_values_coerced(self) -> None:
        text = _format_metadata({"triggers": [1, 2, 3]})
        assert "Triggers: 1, 2, 3" in text


# ---------------------------------------------------------------------------
# _fallback_filtered
# ---------------------------------------------------------------------------


class TestFallbackFiltered:
    def test_empty(self) -> None:
        assert _fallback_filtered([]) == []

    def test_passthrough_preserves_findings(self) -> None:
        findings = [
            Finding(rule_id="E1", message="a", file="a.py", start_line=1),
            Finding(rule_id="E2", message="b", file="b.py", start_line=5, end_line=9),
        ]
        result = _fallback_filtered(findings)
        assert len(result) == 2
        assert {f.rule_id for f in result} == {"E1", "E2"}
        assert result[1].start_line == 5
        assert result[1].end_line == 9

    def test_default_remediation_applied_when_missing(self) -> None:
        f = Finding(rule_id="E1", message="a", file="a.py", start_line=1, remediation="")
        result = _fallback_filtered([f])
        # A default remediation is filled in from pattern_defaults.
        assert result[0].remediation

    def test_existing_remediation_preserved(self) -> None:
        f = Finding(
            rule_id="E1",
            message="a",
            file="a.py",
            start_line=1,
            remediation="custom fix",
        )
        result = _fallback_filtered([f])
        assert result[0].remediation == "custom fix"

    def test_code_snippet_falls_back_to_context(self) -> None:
        f = Finding(
            rule_id="E1",
            message="a",
            file="a.py",
            start_line=1,
            context="snippet of code",
        )
        result = _fallback_filtered([f])
        assert result[0].code_snippet == "snippet of code"


# ---------------------------------------------------------------------------
# MetaAnalyzerResult._parse_stringified_assessment
# ---------------------------------------------------------------------------


class TestParseStringifiedAssessment:
    def test_stringified_json_parsed(self) -> None:
        result = MetaAnalyzerResult.model_validate(
            {
                "findings": [],
                "overall_assessment": '{"risk_level": "HIGH", "summary": "bad"}',
            }
        )
        assert result.overall_assessment is not None
        assert result.overall_assessment.risk_level == "HIGH"
        assert result.overall_assessment.summary == "bad"

    def test_invalid_json_string_becomes_none(self) -> None:
        result = MetaAnalyzerResult.model_validate(
            {"findings": [], "overall_assessment": "not json {"}
        )
        assert result.overall_assessment is None

    def test_dict_passthrough(self) -> None:
        result = MetaAnalyzerResult.model_validate(
            {
                "findings": [],
                "overall_assessment": {"risk_level": "LOW", "summary": "ok"},
            }
        )
        assert result.overall_assessment is not None
        assert result.overall_assessment.risk_level == "LOW"

    def test_none_passthrough(self) -> None:
        result = MetaAnalyzerResult.model_validate({"findings": [], "overall_assessment": None})
        assert result.overall_assessment is None


# ---------------------------------------------------------------------------
# meta_analyzer graph node
# ---------------------------------------------------------------------------


class TestMetaAnalyzerNode:
    def test_no_findings_returns_empty(self) -> None:
        result = meta_analyzer({"findings": []})
        assert result == {"filtered_findings": []}

    def test_missing_findings_key_returns_empty(self) -> None:
        result = meta_analyzer({})
        assert result == {"filtered_findings": []}

    def test_use_llm_false_uses_fallback(self) -> None:
        findings = [Finding(rule_id="E1", message="a", file="a.py", start_line=1)]
        result = meta_analyzer({"findings": findings, "use_llm": False})
        filtered = result["filtered_findings"]
        assert len(filtered) == 1
        assert filtered[0].rule_id == "E1"
        # Fallback fills a default remediation.
        assert filtered[0].remediation

    @patch(NODE_TARGET)
    def test_llm_success_path(self, mock_cls: MagicMock) -> None:
        findings = [Finding(rule_id="E1", message="a", file="a.py", start_line=1)]
        confirmed = [
            Finding(
                rule_id="E1",
                message="confirmed",
                file="a.py",
                start_line=1,
                explanation="dangerous",
            )
        ]

        analyzer = mock_cls.return_value
        analyzer.get_batches.return_value = ["batch"]
        analyzer.arun_batches = AsyncMock(return_value=[("batch", [])])
        analyzer.apply_filter.return_value = confirmed

        result = meta_analyzer(
            {
                "findings": findings,
                "use_llm": True,
                "file_cache": {"a.py": "code"},
                "manifest": {"name": "skill"},
                "model_config": {"meta_analyzer": "nvidia/openai/gpt-oss-120b"},
            }
        )
        assert result["filtered_findings"] == confirmed
        analyzer.get_batches.assert_called_once()
        analyzer.apply_filter.assert_called_once()
        # metadata text built from the manifest is forwarded to arun_batches.
        _, kwargs = analyzer.arun_batches.call_args
        assert "Name: skill" in kwargs["metadata_text"]

    @patch(NODE_TARGET)
    def test_llm_failure_falls_back(self, mock_cls: MagicMock) -> None:
        findings = [Finding(rule_id="E1", message="a", file="a.py", start_line=1)]
        analyzer = mock_cls.return_value
        analyzer.get_batches.side_effect = RuntimeError("boom")

        result = meta_analyzer({"findings": findings, "use_llm": True})
        filtered = result["filtered_findings"]
        # Fallback returns the original finding (enriched with default remediation).
        assert len(filtered) == 1
        assert filtered[0].rule_id == "E1"
        assert filtered[0].remediation

    @patch(NODE_TARGET)
    def test_value_error_propagates(self, mock_cls: MagicMock) -> None:
        findings = [Finding(rule_id="E1", message="a", file="a.py", start_line=1)]
        analyzer = mock_cls.return_value
        analyzer.get_batches.side_effect = ValueError("No LLM API key configured.")

        with pytest.raises(ValueError, match="API key"):
            meta_analyzer({"findings": findings, "use_llm": True})

    @patch(NODE_TARGET)
    def test_value_error_from_constructor_propagates(self, mock_cls: MagicMock) -> None:
        findings = [Finding(rule_id="E1", message="a", file="a.py", start_line=1)]
        mock_cls.side_effect = ValueError("No LLM API key configured.")

        with pytest.raises(ValueError, match="API key"):
            meta_analyzer({"findings": findings, "use_llm": True})

    @patch(NODE_TARGET)
    def test_use_llm_defaults_to_true(self, mock_cls: MagicMock) -> None:
        """When ``use_llm`` is absent it defaults to True and the LLM path runs."""
        findings = [Finding(rule_id="E1", message="a", file="a.py", start_line=1)]
        analyzer = mock_cls.return_value
        analyzer.get_batches.return_value = ["batch"]
        analyzer.arun_batches = AsyncMock(return_value=[("batch", [])])
        analyzer.apply_filter.return_value = []

        meta_analyzer({"findings": findings})
        analyzer.get_batches.assert_called_once()
