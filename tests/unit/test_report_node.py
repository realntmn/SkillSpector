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

"""Unit tests for skillspector/nodes/report.py."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from skillspector.models import Finding
from skillspector.nodes.report import (
    _build_metadata,
    _build_sarif,
    _compute_risk_score,
    _format_json,
    _format_markdown,
    _format_terminal,
    _severity_to_sarif_level,
    report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_finding(
    rule_id: str = "R001",
    message: str = "test finding",
    severity: str = "LOW",
    confidence: float = 0.8,
    file: str = "skill.py",
    start_line: int = 10,
    end_line: int | None = None,
    remediation: str | None = None,
) -> Finding:
    return Finding(
        rule_id=rule_id,
        message=message,
        severity=severity,
        confidence=confidence,
        file=file,
        start_line=start_line,
        end_line=end_line,
        remediation=remediation,
    )


# ---------------------------------------------------------------------------
# _severity_to_sarif_level
# ---------------------------------------------------------------------------

class TestSeverityToSarifLevel:
    def test_critical_returns_error(self) -> None:
        assert _severity_to_sarif_level("CRITICAL") == "error"

    def test_high_returns_error(self) -> None:
        assert _severity_to_sarif_level("HIGH") == "error"

    def test_medium_returns_warning(self) -> None:
        assert _severity_to_sarif_level("MEDIUM") == "warning"

    def test_low_returns_note(self) -> None:
        assert _severity_to_sarif_level("LOW") == "note"

    def test_unknown_returns_note(self) -> None:
        assert _severity_to_sarif_level("UNKNOWN") == "note"

    def test_case_insensitive(self) -> None:
        assert _severity_to_sarif_level("critical") == "error"
        assert _severity_to_sarif_level("High") == "error"
        assert _severity_to_sarif_level("medium") == "warning"


# ---------------------------------------------------------------------------
# _compute_risk_score
# ---------------------------------------------------------------------------

class TestComputeRiskScore:
    def test_empty_findings_zero_score(self) -> None:
        score, band, rec = _compute_risk_score([], False)
        assert score == 0
        assert band == "LOW"
        assert rec == "SAFE"

    def test_critical_adds_50(self) -> None:
        f = make_finding(severity="CRITICAL")
        score, band, rec = _compute_risk_score([f], False)
        assert score == 50
        assert band == "MEDIUM"

    def test_high_adds_25(self) -> None:
        f = make_finding(severity="HIGH")
        score, band, rec = _compute_risk_score([f], False)
        assert score == 25
        assert band == "MEDIUM"

    def test_medium_adds_10(self) -> None:
        f = make_finding(severity="MEDIUM")
        score, band, rec = _compute_risk_score([f], False)
        assert score == 10
        assert band == "LOW"

    def test_low_adds_5(self) -> None:
        f = make_finding(severity="LOW")
        score, band, rec = _compute_risk_score([f], False)
        assert score == 5
        assert band == "LOW"

    def test_executable_multiplies_1_3(self) -> None:
        f = make_finding(severity="HIGH")  # +25
        score, _, _ = _compute_risk_score([f], True)
        assert score == int(25 * 1.3)  # 32

    def test_score_capped_at_100(self) -> None:
        findings = [make_finding(severity="CRITICAL")] * 10  # 500 raw
        score, band, rec = _compute_risk_score(findings, False)
        assert score == 100
        assert band == "CRITICAL"
        assert rec == "DO_NOT_INSTALL"

    def test_critical_band_threshold_81(self) -> None:
        # Need >80 without executable multiplier: 2×CRITICAL = 100
        findings = [make_finding(severity="CRITICAL"), make_finding(severity="CRITICAL")]
        score, band, _ = _compute_risk_score(findings, False)
        assert band == "CRITICAL"

    def test_high_band_threshold_51(self) -> None:
        # 3×HIGH = 75 → HIGH band
        findings = [make_finding(severity="HIGH")] * 3
        score, band, _ = _compute_risk_score(findings, False)
        assert score == 75
        assert band == "HIGH"
        assert "DO_NOT_INSTALL" in _

    def test_medium_band_threshold_21(self) -> None:
        # 3×MEDIUM = 30 → MEDIUM band
        findings = [make_finding(severity="MEDIUM")] * 3
        score, band, _ = _compute_risk_score(findings, False)
        assert score == 30
        assert band == "MEDIUM"

    def test_none_severity_treated_as_low(self) -> None:
        f = Finding(rule_id="R", message="m", severity=None, file="f.py", start_line=1)
        score, _, _ = _compute_risk_score([f], False)
        assert score == 5

    def test_multiple_mixed_severities(self) -> None:
        findings = [
            make_finding(severity="CRITICAL"),  # +50
            make_finding(severity="HIGH"),       # +25
            make_finding(severity="MEDIUM"),     # +10
            make_finding(severity="LOW"),        # +5
        ]
        score, _, _ = _compute_risk_score(findings, False)
        assert score == 90


# ---------------------------------------------------------------------------
# _build_sarif
# ---------------------------------------------------------------------------

class TestBuildSarif:
    def test_empty_findings(self) -> None:
        result = _build_sarif([])
        assert result["version"] == "2.1.0"
        runs = result["runs"]
        assert len(runs) == 1
        assert runs[0]["results"] == []

    def test_single_finding_structure(self) -> None:
        f = make_finding(rule_id="SC001", severity="HIGH", start_line=42, end_line=45)
        result = _build_sarif([f])
        r = result["runs"][0]["results"][0]
        assert r["ruleId"] == "SC001"
        assert r["level"] == "error"
        loc = r["locations"][0]["physicalLocation"]
        assert loc["region"]["startLine"] == 42
        assert loc["region"]["endLine"] == 45

    def test_end_line_none_excluded(self) -> None:
        f = make_finding(start_line=10, end_line=None)
        result = _build_sarif([f])
        region = result["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
        assert "endLine" not in region

    def test_driver_name_is_skillspector(self) -> None:
        result = _build_sarif([])
        driver = result["runs"][0]["tool"]["driver"]
        assert driver["name"] == "skillspector"

    def test_schema_uri_present(self) -> None:
        result = _build_sarif([])
        assert "$schema" in result

    def test_multiple_findings(self) -> None:
        findings = [make_finding(rule_id=f"R{i}", severity="LOW") for i in range(3)]
        result = _build_sarif(findings)
        assert len(result["runs"][0]["results"]) == 3


# ---------------------------------------------------------------------------
# _build_metadata
# ---------------------------------------------------------------------------

class TestBuildMetadata:
    def test_llm_available_no_error_key(self) -> None:
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            meta = _build_metadata(False, True)
        assert meta["llm_available"] is True
        assert "llm_error" not in meta

    def test_llm_unavailable_and_requested_adds_error(self) -> None:
        with patch(
            "skillspector.nodes.report.is_llm_available",
            return_value=(False, "no api key"),
        ):
            meta = _build_metadata(False, True)
        assert meta["llm_available"] is False
        assert meta["llm_error"] == "no api key"

    def test_llm_unavailable_not_requested_no_error_key(self) -> None:
        with patch(
            "skillspector.nodes.report.is_llm_available",
            return_value=(False, "no api key"),
        ):
            meta = _build_metadata(False, False)
        assert "llm_error" not in meta

    def test_executable_flag_propagated(self) -> None:
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            meta = _build_metadata(True, False)
        assert meta["has_executable_scripts"] is True

    def test_version_present(self) -> None:
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            meta = _build_metadata(False, False)
        assert "skillspector_version" in meta


# ---------------------------------------------------------------------------
# _format_json
# ---------------------------------------------------------------------------

class TestFormatJson:
    def _call(self, findings=None, components=None, manifest=None, **kwargs):
        return _format_json(
            findings=findings or [],
            component_metadata=components or [],
            manifest=manifest or {"name": "test-skill"},
            skill_path="/tmp/skill",
            risk_score=kwargs.get("risk_score", 10),
            risk_severity=kwargs.get("risk_severity", "LOW"),
            risk_recommendation=kwargs.get("risk_recommendation", "SAFE"),
            has_executable_scripts=kwargs.get("has_executable_scripts", False),
        )

    def test_returns_valid_json(self) -> None:
        output = self._call()
        data = json.loads(output)
        assert isinstance(data, dict)

    def test_skill_name_from_manifest(self) -> None:
        output = self._call(manifest={"name": "my-skill"})
        data = json.loads(output)
        assert data["skill"]["name"] == "my-skill"

    def test_skill_name_fallback_when_no_manifest(self) -> None:
        output = _format_json(
            findings=[],
            component_metadata=[],
            manifest=None,
            skill_path=None,
            risk_score=0,
            risk_severity="LOW",
            risk_recommendation="SAFE",
            has_executable_scripts=False,
        )
        data = json.loads(output)
        assert data["skill"]["name"] == "unknown"

    def test_risk_assessment_fields(self) -> None:
        output = self._call(risk_score=42, risk_severity="MEDIUM", risk_recommendation="CAUTION")
        data = json.loads(output)
        ra = data["risk_assessment"]
        assert ra["score"] == 42
        assert ra["severity"] == "MEDIUM"
        assert ra["recommendation"] == "CAUTION"

    def test_components_serialized(self) -> None:
        components = [{"path": "a.py", "type": "python", "lines": 10, "executable": False, "size_bytes": 200}]
        output = self._call(components=components)
        data = json.loads(output)
        assert len(data["components"]) == 1
        assert data["components"][0]["path"] == "a.py"

    def test_issues_list(self) -> None:
        f = make_finding(rule_id="X1", severity="HIGH")
        output = self._call(findings=[f])
        data = json.loads(output)
        assert len(data["issues"]) == 1
        assert data["issues"][0]["id"] == "X1"

    def test_metadata_present(self) -> None:
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            output = self._call()
        data = json.loads(output)
        assert "metadata" in data

    def test_scanned_at_present(self) -> None:
        output = self._call()
        data = json.loads(output)
        assert "scanned_at" in data["skill"]

    def test_source_path(self) -> None:
        output = _format_json(
            findings=[],
            component_metadata=[],
            manifest={},
            skill_path="/some/path",
            risk_score=0,
            risk_severity="LOW",
            risk_recommendation="SAFE",
            has_executable_scripts=False,
        )
        data = json.loads(output)
        assert data["skill"]["source"] == "/some/path"


# ---------------------------------------------------------------------------
# _format_markdown
# ---------------------------------------------------------------------------

class TestFormatMarkdown:
    def _call(self, findings=None, components=None, manifest=None, **kwargs):
        return _format_markdown(
            findings=findings or [],
            component_metadata=components or [],
            manifest=manifest or {"name": "test-skill"},
            skill_path="/tmp/skill",
            risk_score=kwargs.get("risk_score", 10),
            risk_severity=kwargs.get("risk_severity", "LOW"),
            risk_recommendation=kwargs.get("risk_recommendation", "SAFE"),
            has_executable_scripts=kwargs.get("has_executable_scripts", False),
        )

    def test_has_header(self) -> None:
        output = self._call()
        assert "# SkillSpector Security Report" in output

    def test_skill_name_in_output(self) -> None:
        output = self._call(manifest={"name": "my-skill"})
        assert "my-skill" in output

    def test_risk_table_present(self) -> None:
        output = self._call(risk_score=55, risk_severity="HIGH")
        assert "55/100" in output
        assert "HIGH" in output

    def test_recommendation_underscore_replaced(self) -> None:
        output = self._call(risk_recommendation="DO_NOT_INSTALL")
        assert "DO NOT INSTALL" in output

    def test_components_table(self) -> None:
        components = [{"path": "main.py", "type": "python", "lines": 50, "executable": True}]
        output = self._call(components=components)
        assert "main.py" in output
        assert "Yes" in output

    def test_no_findings_message(self) -> None:
        output = self._call(findings=[])
        assert "No security issues detected" in output

    def test_findings_rendered(self) -> None:
        f = make_finding(rule_id="PI001", severity="HIGH", message="prompt injection detected")
        output = self._call(findings=[f])
        assert "PI001" in output
        assert "HIGH" in output

    def test_finding_with_remediation(self) -> None:
        f = make_finding(remediation="Fix the prompt.")
        output = self._call(findings=[f])
        assert "Fix the prompt" in output

    def test_finding_end_line_range(self) -> None:
        f = make_finding(start_line=10, end_line=20)
        output = self._call(findings=[f])
        assert "10" in output
        assert "20" in output

    def test_finding_no_end_line(self) -> None:
        f = make_finding(start_line=5, end_line=None)
        output = self._call(findings=[f])
        assert "5" in output

    def test_severity_low_rendering(self) -> None:
        f = make_finding(severity="LOW")
        output = self._call(findings=[f])
        assert "LOW" in output

    def test_severity_medium_rendering(self) -> None:
        f = make_finding(severity="MEDIUM")
        output = self._call(findings=[f])
        assert "MEDIUM" in output

    def test_severity_critical_rendering(self) -> None:
        f = make_finding(severity="CRITICAL")
        output = self._call(findings=[f])
        assert "CRITICAL" in output

    def test_metadata_footer(self) -> None:
        output = self._call()
        assert "SkillSpector" in output

    def test_executable_yes(self) -> None:
        output = self._call(has_executable_scripts=True)
        assert "Yes" in output

    def test_executable_no(self) -> None:
        output = self._call(has_executable_scripts=False)
        assert "No" in output

    def test_none_manifest_fallback(self) -> None:
        output = _format_markdown(
            findings=[],
            component_metadata=[],
            manifest=None,
            skill_path=None,
            risk_score=0,
            risk_severity="LOW",
            risk_recommendation="SAFE",
            has_executable_scripts=False,
        )
        assert "unknown" in output


# ---------------------------------------------------------------------------
# _format_terminal
# ---------------------------------------------------------------------------

class TestFormatTerminal:
    def _call(self, findings=None, components=None, manifest=None, **kwargs):
        return _format_terminal(
            findings=findings or [],
            component_metadata=components or [],
            manifest=manifest or {"name": "test-skill"},
            skill_path="/tmp/skill",
            risk_score=kwargs.get("risk_score", 10),
            risk_severity=kwargs.get("risk_severity", "LOW"),
            risk_recommendation=kwargs.get("risk_recommendation", "SAFE"),
            has_executable_scripts=kwargs.get("has_executable_scripts", False),
        )

    def test_returns_non_empty_string(self) -> None:
        output = self._call()
        assert isinstance(output, str)
        assert len(output) > 0

    def test_skill_name_present(self) -> None:
        output = self._call(manifest={"name": "cool-skill"})
        assert "cool-skill" in output

    def test_risk_score_present(self) -> None:
        output = self._call(risk_score=42)
        assert "42" in output

    def test_no_findings_message(self) -> None:
        output = self._call(findings=[])
        assert "No security issues detected" in output

    def test_findings_display(self) -> None:
        f = make_finding(rule_id="SC001", severity="HIGH", message="suspicious code found")
        output = self._call(findings=[f])
        assert "SC001" in output

    def test_more_than_15_components_truncated(self) -> None:
        components = [{"path": f"file{i}.py", "type": "python", "lines": 10, "executable": False}
                      for i in range(20)]
        output = self._call(components=components)
        assert "more" in output.lower() or "5 more" in output or "and" in output.lower()

    def test_executable_marker_shown(self) -> None:
        components = [{"path": "run.sh", "type": "shell", "lines": 5, "executable": True}]
        output = self._call(components=components)
        assert "Yes" in output

    def test_remediation_displayed(self) -> None:
        f = make_finding(remediation="Update the code to avoid this pattern.")
        output = self._call(findings=[f])
        assert "Remediation" in output

    def test_severity_icons_low(self) -> None:
        f = make_finding(severity="LOW")
        output = self._call(findings=[f])
        assert "LOW" in output

    def test_severity_icons_medium(self) -> None:
        f = make_finding(severity="MEDIUM")
        output = self._call(findings=[f])
        assert "MEDIUM" in output

    def test_severity_icons_high(self) -> None:
        f = make_finding(severity="HIGH")
        output = self._call(findings=[f])
        assert "HIGH" in output

    def test_severity_icons_critical(self) -> None:
        f = make_finding(severity="CRITICAL")
        output = self._call(findings=[f])
        assert "CRITICAL" in output

    def test_skill_path_displayed(self) -> None:
        output = _format_terminal(
            findings=[],
            component_metadata=[],
            manifest={},
            skill_path="/custom/path",
            risk_score=0,
            risk_severity="LOW",
            risk_recommendation="SAFE",
            has_executable_scripts=False,
        )
        assert "/custom/path" in output

    def test_end_line_range_in_finding(self) -> None:
        f = make_finding(start_line=5, end_line=10)
        output = self._call(findings=[f])
        assert "5" in output


# ---------------------------------------------------------------------------
# report() node
# ---------------------------------------------------------------------------

class TestReportNode:
    def _base_state(self, **overrides):
        state = {
            "findings": [],
            "component_metadata": [],
            "has_executable_scripts": False,
            "manifest": {"name": "test-skill"},
            "skill_path": "/tmp/skill",
            "output_format": "sarif",
            "use_llm": False,
        }
        state.update(overrides)
        return state

    def test_sarif_format_output_keys(self) -> None:
        state = self._base_state(output_format="sarif")
        out = report(state)
        assert "sarif_report" in out
        assert "risk_score" in out
        assert "risk_severity" in out
        assert "risk_recommendation" in out
        assert "report_body" in out
        assert "filtered_findings" in out

    def test_json_format(self) -> None:
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            state = self._base_state(output_format="json")
            out = report(state)
        data = json.loads(out["report_body"])
        assert "skill" in data

    def test_markdown_format(self) -> None:
        state = self._base_state(output_format="markdown")
        out = report(state)
        assert "# SkillSpector Security Report" in out["report_body"]

    def test_terminal_format(self) -> None:
        state = self._base_state(output_format="terminal")
        out = report(state)
        assert isinstance(out["report_body"], str)
        assert len(out["report_body"]) > 0

    def test_unknown_format_returns_sarif_json(self) -> None:
        state = self._base_state(output_format="xml")
        out = report(state)
        data = json.loads(out["report_body"])
        assert "runs" in data

    def test_none_format_returns_sarif_json(self) -> None:
        state = self._base_state(output_format=None)
        out = report(state)
        data = json.loads(out["report_body"])
        assert "runs" in data

    def test_filtered_findings_used_when_present(self) -> None:
        raw = [make_finding(rule_id="R1")]
        filtered = [make_finding(rule_id="R2")]
        state = self._base_state(findings=raw, filtered_findings=filtered, output_format="sarif")
        out = report(state)
        assert out["filtered_findings"] == filtered

    def test_raw_findings_fallback_when_no_filtered(self) -> None:
        raw = [make_finding(rule_id="R1")]
        state = self._base_state(findings=raw, output_format="sarif")
        out = report(state)
        assert out["filtered_findings"] == raw

    def test_risk_score_computed(self) -> None:
        findings = [make_finding(severity="CRITICAL")]
        state = self._base_state(findings=findings, output_format="sarif")
        out = report(state)
        assert out["risk_score"] == 50

    def test_executable_multiplier_applied(self) -> None:
        findings = [make_finding(severity="HIGH")]  # +25 × 1.3 = 32
        state = self._base_state(
            findings=findings, has_executable_scripts=True, output_format="sarif"
        )
        out = report(state)
        assert out["risk_score"] == 32

    def test_use_llm_false_passes_to_json(self) -> None:
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            state = self._base_state(output_format="json", use_llm=False)
            out = report(state)
        data = json.loads(out["report_body"])
        assert data["metadata"]["llm_requested"] is False

    def test_component_metadata_none_treated_as_empty(self) -> None:
        state = self._base_state(component_metadata=None, output_format="sarif")
        out = report(state)
        assert out is not None

    def test_manifest_none_handled(self) -> None:
        state = self._base_state(manifest=None, output_format="json")
        with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
            out = report(state)
        data = json.loads(out["report_body"])
        assert data["skill"]["name"] == "unknown"

    def test_sarif_always_set_regardless_of_format(self) -> None:
        for fmt in ("terminal", "json", "markdown", "sarif"):
            state = self._base_state(output_format=fmt)
            with patch("skillspector.nodes.report.is_llm_available", return_value=(True, None)):
                out = report(state)
            assert "runs" in out["sarif_report"]
