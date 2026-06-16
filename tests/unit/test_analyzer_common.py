# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for skillspector.nodes.analyzers.common shared helpers."""

from __future__ import annotations

import ast

import pytest

from skillspector.models import Finding
from skillspector.nodes.analyzers.common import (
    _build_import_aliases,
    build_type_map,
    get_context_from_lines,
    get_source_segment,
    make_dummy_finding,
    resolve_call_name,
    resolve_call_name_typed,
    resolve_dotted_name,
)


# ---------------------------------------------------------------------------
# make_dummy_finding
# ---------------------------------------------------------------------------

class TestMakeDummyFinding:
    def test_returns_finding_instance(self) -> None:
        result = make_dummy_finding("test_analyzer")
        assert isinstance(result, Finding)

    def test_rule_id_matches_analyzer_id(self) -> None:
        result = make_dummy_finding("my_analyzer")
        assert result.rule_id == "my_analyzer"

    def test_message_contains_analyzer_id(self) -> None:
        result = make_dummy_finding("stub_id")
        assert "stub_id" in result.message

    def test_severity_is_low(self) -> None:
        result = make_dummy_finding("x")
        assert result.severity == "LOW"

    def test_confidence_is_half(self) -> None:
        result = make_dummy_finding("x")
        assert result.confidence == 0.5

    def test_file_is_skill_md(self) -> None:
        result = make_dummy_finding("x")
        assert result.file == "SKILL.md"

    def test_start_line_is_one(self) -> None:
        result = make_dummy_finding("x")
        assert result.start_line == 1


# ---------------------------------------------------------------------------
# get_context_from_lines
# ---------------------------------------------------------------------------

class TestGetContextFromLines:
    def _lines(self) -> list[str]:
        return [f"line{i}" for i in range(1, 11)]  # line1 .. line10

    def test_returns_surrounding_window(self) -> None:
        lines = self._lines()
        ctx = get_context_from_lines(lines, lineno=5, window=2)
        assert "line3" in ctx
        assert "line4" in ctx
        assert "line5" in ctx
        assert "line6" in ctx
        assert "line7" in ctx

    def test_clamps_at_start(self) -> None:
        lines = self._lines()
        ctx = get_context_from_lines(lines, lineno=1, window=3)
        # Should not raise; starts from index 0
        assert "line1" in ctx

    def test_clamps_at_end(self) -> None:
        lines = self._lines()
        ctx = get_context_from_lines(lines, lineno=10, window=3)
        assert "line10" in ctx

    def test_newline_joined(self) -> None:
        lines = ["a", "b", "c"]
        ctx = get_context_from_lines(lines, lineno=2, window=1)
        assert "\n" in ctx

    def test_default_window_is_three(self) -> None:
        lines = [f"L{i}" for i in range(1, 20)]
        ctx = get_context_from_lines(lines, lineno=10)
        # window=3 means start=6 (0-based), end=13 → 7 lines
        assert len(ctx.split("\n")) == 7


# ---------------------------------------------------------------------------
# resolve_dotted_name
# ---------------------------------------------------------------------------

class TestResolveDottedName:
    def _parse_expr(self, src: str) -> ast.expr:
        """Parse a single expression and return its AST node."""
        tree = ast.parse(src, mode="eval")
        return tree.body  # type: ignore[return-value]

    def test_name_node(self) -> None:
        node = self._parse_expr("exec")
        assert resolve_dotted_name(node) == "exec"

    def test_attribute_one_level(self) -> None:
        node = self._parse_expr("os.system")
        assert resolve_dotted_name(node) == "os.system"

    def test_attribute_two_levels(self) -> None:
        node = self._parse_expr("a.b.c")
        assert resolve_dotted_name(node) == "a.b.c"

    def test_non_name_non_attribute_returns_none(self) -> None:
        node = self._parse_expr("42")
        assert resolve_dotted_name(node) is None  # type: ignore[arg-type]

    def test_attribute_root_not_name_returns_none(self) -> None:
        # e.g. (lambda: None).attr — the root value is a lambda, not a Name
        node = self._parse_expr("(lambda: None).__class__")
        # root is a Lambda, not a Name → should return None
        assert resolve_dotted_name(node) is None


# ---------------------------------------------------------------------------
# resolve_call_name
# ---------------------------------------------------------------------------

class TestResolveCallName:
    def _call_node(self, src: str) -> ast.Call:
        tree = ast.parse(src, mode="eval")
        return tree.body  # type: ignore[return-value]

    def test_simple_call(self) -> None:
        node = self._call_node("exec('code')")
        assert resolve_call_name(node) == "exec"

    def test_dotted_call(self) -> None:
        node = self._call_node("os.system('ls')")
        assert resolve_call_name(node) == "os.system"

    def test_deeply_dotted_call(self) -> None:
        node = self._call_node("subprocess.Popen(['ls'])")
        assert resolve_call_name(node) == "subprocess.Popen"


# ---------------------------------------------------------------------------
# _build_import_aliases
# ---------------------------------------------------------------------------

class TestBuildImportAliases:
    def _parse(self, src: str) -> ast.Module:
        return ast.parse(src)

    def test_plain_import(self) -> None:
        tree = self._parse("import socket")
        aliases = _build_import_aliases(tree)
        assert aliases["socket"] == "socket"

    def test_import_as(self) -> None:
        tree = self._parse("import pathlib as pl")
        aliases = _build_import_aliases(tree)
        assert aliases["pl"] == "pathlib"

    def test_from_import(self) -> None:
        tree = self._parse("from pathlib import Path")
        aliases = _build_import_aliases(tree)
        assert aliases["Path"] == "pathlib.Path"

    def test_from_import_as(self) -> None:
        tree = self._parse("from os.path import join as pjoin")
        aliases = _build_import_aliases(tree)
        assert aliases["pjoin"] == "os.path.join"

    def test_multiple_imports(self) -> None:
        src = "import os\nfrom pathlib import Path\nimport socket as s"
        tree = self._parse(src)
        aliases = _build_import_aliases(tree)
        assert aliases["os"] == "os"
        assert aliases["Path"] == "pathlib.Path"
        assert aliases["s"] == "socket"

    def test_from_import_no_module(self) -> None:
        # Relative import with no module name: from . import something
        # ast.ImportFrom with module=None
        src = "from . import something"
        tree = self._parse(src)
        aliases = _build_import_aliases(tree)
        # module is None → local name maps to just the attribute name
        assert aliases["something"] == "something"


# ---------------------------------------------------------------------------
# build_type_map
# ---------------------------------------------------------------------------

class TestBuildTypeMap:
    def _parse(self, src: str) -> ast.Module:
        return ast.parse(src)

    def test_simple_assignment(self) -> None:
        src = "import socket\nsock = socket.socket()"
        tree = self._parse(src)
        tmap = build_type_map(tree)
        assert tmap.get("sock") == "socket.socket"

    def test_from_import_assignment(self) -> None:
        src = "from pathlib import Path\np = Path('/tmp')"
        tree = self._parse(src)
        tmap = build_type_map(tree)
        assert tmap.get("p") == "pathlib.Path"

    def test_with_statement(self) -> None:
        src = "import socket\nwith socket.socket() as s:\n    pass"
        tree = self._parse(src)
        tmap = build_type_map(tree)
        assert tmap.get("s") == "socket.socket"

    def test_unresolved_ctor_still_recorded(self) -> None:
        # When the root isn't in aliases, it stays as-is
        src = "x = UnknownClass()"
        tree = self._parse(src)
        tmap = build_type_map(tree)
        assert tmap.get("x") == "UnknownClass"

    def test_empty_module(self) -> None:
        tmap = build_type_map(self._parse(""))
        assert tmap == {}

    def test_assignment_non_call_not_recorded(self) -> None:
        src = "x = 42"
        tree = self._parse(src)
        tmap = build_type_map(tree)
        assert "x" not in tmap

    def test_with_no_as_clause_ignored(self) -> None:
        src = "with open('f'):\n    pass"
        tree = self._parse(src)
        # optional_vars is None → should not raise, just skipped
        tmap = build_type_map(tree)
        assert "open" not in tmap


# ---------------------------------------------------------------------------
# resolve_call_name_typed
# ---------------------------------------------------------------------------

class TestResolveCallNameTyped:
    def _call_node(self, src: str) -> ast.Call:
        tree = ast.parse(src, mode="eval")
        return tree.body  # type: ignore[return-value]

    def test_no_type_map_returns_plain(self) -> None:
        node = self._call_node("sock.recv(1024)")
        assert resolve_call_name_typed(node, None) == "sock.recv"

    def test_type_map_resolves_instance_method(self) -> None:
        node = self._call_node("sock.recv(1024)")
        tmap = {"sock": "socket.socket"}
        assert resolve_call_name_typed(node, tmap) == "socket.socket.recv"

    def test_unknown_root_returns_plain(self) -> None:
        node = self._call_node("foo.bar()")
        tmap = {"baz": "some.Type"}
        assert resolve_call_name_typed(node, tmap) == "foo.bar"

    def test_simple_call_no_dot_returns_plain(self) -> None:
        node = self._call_node("exec('x')")
        tmap = {"exec": "builtins.exec"}
        # "exec" has no "." → returns plain regardless of type_map
        assert resolve_call_name_typed(node, tmap) == "exec"

    def test_none_func_returns_none(self) -> None:
        # ast.Call with func that resolves to None (subscript call)
        node = self._call_node("funcs[0]()")
        tmap: dict[str, str] = {}
        assert resolve_call_name_typed(node, tmap) is None


# ---------------------------------------------------------------------------
# get_source_segment
# ---------------------------------------------------------------------------

class TestGetSourceSegment:
    def test_single_line(self) -> None:
        lines = ["import os", "os.system('ls')", "print('done')"]
        seg = get_source_segment(lines, lineno=2, end_lineno=2)
        assert seg == "os.system('ls')"

    def test_multi_line(self) -> None:
        lines = ["a = 1", "b = 2", "c = 3"]
        seg = get_source_segment(lines, lineno=1, end_lineno=3)
        assert "a = 1" in seg
        assert "c = 3" in seg

    def test_end_lineno_none_uses_single_line(self) -> None:
        lines = ["x = 1", "y = 2", "z = 3"]
        seg = get_source_segment(lines, lineno=2, end_lineno=None)
        assert "y = 2" in seg

    def test_truncated_at_200_chars(self) -> None:
        # Create a line that's 300 chars
        long_line = "x = " + "a" * 300
        lines = [long_line]
        seg = get_source_segment(lines, lineno=1, end_lineno=1)
        assert len(seg) <= 200

    def test_lineno_one_is_first_line(self) -> None:
        lines = ["first", "second"]
        seg = get_source_segment(lines, lineno=1, end_lineno=1)
        assert seg == "first"
