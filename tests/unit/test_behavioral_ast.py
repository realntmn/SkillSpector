# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for skillspector.nodes.analyzers.behavioral_ast."""

from __future__ import annotations

import pytest

from skillspector.nodes.analyzers.behavioral_ast import (
    _analyze_python,
    _contains_dangerous_source,
    _is_chain_sink,
    node,
)
from skillspector.models import Finding


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _parse_call(src: str):
    """Parse a single expression and return the ast.Call node."""
    import ast
    tree = ast.parse(src, mode="eval")
    return tree.body  # type: ignore[return-value]


def _rule_ids(findings) -> list[str]:
    return [f.rule_id for f in findings]


# ---------------------------------------------------------------------------
# _is_chain_sink
# ---------------------------------------------------------------------------

class TestIsChainSink:
    def test_exec_is_sink(self) -> None:
        node_ast = _parse_call("exec('code')")
        assert _is_chain_sink(node_ast) is True

    def test_eval_is_sink(self) -> None:
        node_ast = _parse_call("eval('1+1')")
        assert _is_chain_sink(node_ast) is True

    def test_compile_is_sink(self) -> None:
        node_ast = _parse_call("compile('x', 'f', 'exec')")
        assert _is_chain_sink(node_ast) is True

    def test_os_system_is_not_sink(self) -> None:
        node_ast = _parse_call("os.system('ls')")
        assert _is_chain_sink(node_ast) is False

    def test_print_is_not_sink(self) -> None:
        node_ast = _parse_call("print('hello')")
        assert _is_chain_sink(node_ast) is False


# ---------------------------------------------------------------------------
# _contains_dangerous_source
# ---------------------------------------------------------------------------

class TestContainsDangerousSource:
    def _parse_arg(self, src: str):
        import ast
        tree = ast.parse(src, mode="eval")
        # The argument to exec / eval is the inner call
        return tree.body  # type: ignore[return-value]

    def test_compile_inside_returns_compile(self) -> None:
        import ast
        arg = ast.parse("compile('x','f','exec')", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result == "compile"

    def test_import_inside_returns_import(self) -> None:
        import ast
        arg = ast.parse("__import__('os')", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result == "__import__"

    def test_subprocess_call_detected(self) -> None:
        import ast
        arg = ast.parse("subprocess.check_output(['ls'])", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result is not None
        assert "subprocess" in result

    def test_os_call_detected(self) -> None:
        import ast
        arg = ast.parse("os.popen('ls')", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result is not None
        assert "os" in result

    def test_base64_detected(self) -> None:
        import ast
        arg = ast.parse("base64.b64decode(data)", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result is not None
        assert "base64" in result

    def test_safe_string_returns_none(self) -> None:
        import ast
        arg = ast.parse("'hello world'", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result is None

    def test_urllib_detected(self) -> None:
        import ast
        arg = ast.parse("urllib.request.urlopen(url)", mode="eval").body
        result = _contains_dangerous_source(arg)
        assert result is not None


# ---------------------------------------------------------------------------
# _analyze_python — basic detections
# ---------------------------------------------------------------------------

class TestAnalyzePythonBasicDetections:
    def test_exec_detected(self) -> None:
        code = "exec('print(1)')\n"
        findings = _analyze_python(code, "test.py")
        ids = _rule_ids(findings)
        assert "AST1" in ids

    def test_eval_detected(self) -> None:
        code = "eval('1+1')\n"
        findings = _analyze_python(code, "test.py")
        ids = _rule_ids(findings)
        assert "AST2" in ids

    def test_dunder_import_detected(self) -> None:
        code = "__import__('os')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST3" in _rule_ids(findings)

    def test_compile_detected(self) -> None:
        code = "compile('x = 1', 'f', 'exec')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST6" in _rule_ids(findings)

    def test_subprocess_run_detected(self) -> None:
        code = "import subprocess\nsubprocess.run(['ls'])\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" in _rule_ids(findings)

    def test_subprocess_popen_detected(self) -> None:
        code = "import subprocess\nsubprocess.Popen(['ls'])\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" in _rule_ids(findings)

    def test_subprocess_call_detected(self) -> None:
        code = "import subprocess\nsubprocess.call(['ls'])\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" in _rule_ids(findings)

    def test_subprocess_check_output_detected(self) -> None:
        code = "import subprocess\nsubprocess.check_output(['ls'])\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" in _rule_ids(findings)

    def test_subprocess_check_call_detected(self) -> None:
        code = "import subprocess\nsubprocess.check_call(['ls'])\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" in _rule_ids(findings)

    def test_subprocess_getoutput_detected(self) -> None:
        code = "import subprocess\nsubprocess.getoutput('ls')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" in _rule_ids(findings)

    def test_os_system_detected(self) -> None:
        code = "import os\nos.system('ls')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST5" in _rule_ids(findings)

    def test_os_popen_detected(self) -> None:
        code = "import os\nos.popen('ls')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST5" in _rule_ids(findings)

    def test_os_execv_detected(self) -> None:
        code = "import os\nos.execv('/bin/sh', ['/bin/sh'])\n"
        findings = _analyze_python(code, "test.py")
        assert "AST5" in _rule_ids(findings)

    def test_getattr_dynamic_detected(self) -> None:
        # getattr with non-constant second arg triggers AST7
        code = "getattr(obj, name)\n"
        findings = _analyze_python(code, "test.py")
        assert "AST7" in _rule_ids(findings)

    def test_getattr_constant_not_detected(self) -> None:
        # getattr with string constant does NOT trigger AST7
        code = "getattr(obj, 'method')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST7" not in _rule_ids(findings)


# ---------------------------------------------------------------------------
# _analyze_python — chain detection (AST8)
# ---------------------------------------------------------------------------

class TestAnalyzePythonChainDetection:
    def test_exec_wrapping_compile_emits_ast8(self) -> None:
        code = "exec(compile('x=1', 'f', 'exec'))\n"
        findings = _analyze_python(code, "test.py")
        ids = _rule_ids(findings)
        assert "AST8" in ids

    def test_exec_wrapping_import_emits_ast8(self) -> None:
        code = "exec(__import__('os').system('id'))\n"
        findings = _analyze_python(code, "test.py")
        ids = _rule_ids(findings)
        assert "AST8" in ids

    def test_eval_wrapping_base64_emits_ast8(self) -> None:
        code = "import base64\neval(base64.b64decode(b'eCsx'))\n"
        findings = _analyze_python(code, "test.py")
        ids = _rule_ids(findings)
        assert "AST8" in ids

    def test_ast8_message_contains_chain_info(self) -> None:
        code = "exec(compile('pass', '<s>', 'exec'))\n"
        findings = _analyze_python(code, "test.py")
        ast8 = [f for f in findings if f.rule_id == "AST8"]
        assert ast8
        assert "compile" in ast8[0].message

    def test_exec_without_chain_no_ast8(self) -> None:
        code = "exec('print(1)')\n"
        findings = _analyze_python(code, "test.py")
        assert "AST8" not in _rule_ids(findings)
        assert "AST1" in _rule_ids(findings)


# ---------------------------------------------------------------------------
# _analyze_python — edge cases
# ---------------------------------------------------------------------------

class TestAnalyzePythonEdgeCases:
    def test_syntax_error_returns_empty(self) -> None:
        bad_code = "def broken(\n"
        findings = _analyze_python(bad_code, "broken.py")
        assert findings == []

    def test_empty_code_returns_empty(self) -> None:
        findings = _analyze_python("", "empty.py")
        assert findings == []

    def test_clean_code_returns_empty(self) -> None:
        code = "def add(a, b):\n    return a + b\n"
        findings = _analyze_python(code, "clean.py")
        assert findings == []

    def test_subprocess_unknown_attr_not_detected(self) -> None:
        # subprocess.PIPE is not a call in _SUBPROCESS_CALLS
        code = "import subprocess\nsubprocess.PIPE\n"
        findings = _analyze_python(code, "test.py")
        assert "AST4" not in _rule_ids(findings)

    def test_finding_has_location_set(self) -> None:
        code = "exec('x')\n"
        findings = _analyze_python(code, "myfile.py")
        ast1 = [f for f in findings if f.rule_id == "AST1"]
        assert ast1
        assert ast1[0].location.file == "myfile.py"
        assert ast1[0].location.start_line >= 1

    def test_finding_has_severity(self) -> None:
        code = "exec('x')\n"
        findings = _analyze_python(code, "f.py")
        ast1 = [f for f in findings if f.rule_id == "AST1"]
        assert ast1
        assert ast1[0].severity.value == "HIGH"

    def test_finding_has_confidence(self) -> None:
        code = "exec('x')\n"
        findings = _analyze_python(code, "f.py")
        ast1 = [f for f in findings if f.rule_id == "AST1"]
        assert ast1
        assert ast1[0].confidence == pytest.approx(0.85)

    def test_finding_tags_contain_tag(self) -> None:
        code = "exec('x')\n"
        findings = _analyze_python(code, "f.py")
        ast1 = [f for f in findings if f.rule_id == "AST1"]
        assert ast1
        assert "Dangerous Code Execution" in ast1[0].tags

    def test_multiline_code_correct_lineno(self) -> None:
        code = "x = 1\ny = 2\nexec('pass')\n"
        findings = _analyze_python(code, "f.py")
        ast1 = [f for f in findings if f.rule_id == "AST1"]
        assert ast1
        assert ast1[0].location.start_line == 3

    def test_getattr_with_one_arg_not_detected(self) -> None:
        # getattr with fewer than 2 args should not trigger
        code = "getattr(obj)\n"
        findings = _analyze_python(code, "f.py")
        assert "AST7" not in _rule_ids(findings)

    def test_os_unknown_attr_not_detected(self) -> None:
        code = "import os\nos.getcwd()\n"
        findings = _analyze_python(code, "f.py")
        assert "AST5" not in _rule_ids(findings)


# ---------------------------------------------------------------------------
# node() — graph integration
# ---------------------------------------------------------------------------

class TestBehavioralAstNode:
    def test_node_returns_findings_key(self) -> None:
        state = {
            "components": ["agent.py"],
            "file_cache": {"agent.py": "exec('x')\n"},
        }
        result = node(state)  # type: ignore[arg-type]
        assert "findings" in result

    def test_node_detects_exec_in_py_file(self) -> None:
        state = {
            "components": ["agent.py"],
            "file_cache": {"agent.py": "exec('x')\n"},
        }
        result = node(state)  # type: ignore[arg-type]
        ids = [f.rule_id for f in result["findings"]]
        assert "AST1" in ids

    def test_node_skips_non_py_files(self) -> None:
        state = {
            "components": ["README.md"],
            "file_cache": {"README.md": "exec('x')\n"},
        }
        result = node(state)  # type: ignore[arg-type]
        assert result["findings"] == []

    def test_node_skips_missing_cache_entry(self) -> None:
        state = {
            "components": ["agent.py"],
            "file_cache": {},
        }
        result = node(state)  # type: ignore[arg-type]
        assert result["findings"] == []

    def test_node_skips_oversized_file(self) -> None:
        from skillspector.nodes.analyzers.static_runner import MAX_FILE_BYTES
        big_content = "x = 1\n" * (MAX_FILE_BYTES // 6 + 1)
        assert len(big_content) > MAX_FILE_BYTES
        state = {
            "components": ["big.py"],
            "file_cache": {"big.py": big_content},
        }
        result = node(state)  # type: ignore[arg-type]
        assert result["findings"] == []

    def test_node_empty_state(self) -> None:
        state = {}
        result = node(state)  # type: ignore[arg-type]
        assert result["findings"] == []

    def test_node_findings_are_finding_instances(self) -> None:
        state = {
            "components": ["f.py"],
            "file_cache": {"f.py": "eval('1')\n"},
        }
        result = node(state)  # type: ignore[arg-type]
        for f in result["findings"]:
            assert isinstance(f, Finding)

    def test_node_multiple_files(self) -> None:
        state = {
            "components": ["a.py", "b.py"],
            "file_cache": {
                "a.py": "exec('a')\n",
                "b.py": "eval('b')\n",
            },
        }
        result = node(state)  # type: ignore[arg-type]
        ids = [f.rule_id for f in result["findings"]]
        assert "AST1" in ids
        assert "AST2" in ids
