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

"""Unit tests for mcp_least_privilege analyzer (LP1-LP4)."""

import pytest

from skillspector.nodes.analyzers.mcp_least_privilege import (
    _clamp,
    _detect_capabilities,
    _has_wildcard,
    _is_test_file,
    _map_permissions_to_categories,
    node,
)


# ---------------------------------------------------------------------------
# _is_test_file
# ---------------------------------------------------------------------------


class TestIsTestFile:
    def test_test_prefix(self) -> None:
        assert _is_test_file("test_foo.py") is True

    def test_test_prefix_with_path(self) -> None:
        assert _is_test_file("tests/unit/test_bar.py") is True

    def test_test_suffix(self) -> None:
        assert _is_test_file("foo_test.py") is True

    def test_test_suffix_with_path(self) -> None:
        assert _is_test_file("src/foo_test.py") is True

    def test_main_not_test(self) -> None:
        assert _is_test_file("main.py") is False

    def test_regular_module_not_test(self) -> None:
        assert _is_test_file("utils.py") is False

    def test_contains_test_but_not_prefix_or_suffix(self) -> None:
        # "mytest.py" — stem is "mytest", doesn't start with test_, doesn't end with _test
        assert _is_test_file("mytest.py") is False

    def test_test_prefix_uppercase_not_matched(self) -> None:
        # Case-sensitive: "Test_foo.py" stem starts with 'T', not 't'
        assert _is_test_file("Test_foo.py") is False

    def test_nested_path_test_prefix(self) -> None:
        assert _is_test_file("a/b/c/test_something.py") is True

    def test_nested_path_test_suffix(self) -> None:
        assert _is_test_file("a/b/c/something_test.py") is True

    def test_empty_path(self) -> None:
        # Empty path: name="" stem="" — neither condition is True
        assert _is_test_file("") is False


# ---------------------------------------------------------------------------
# _detect_capabilities
# ---------------------------------------------------------------------------


class TestDetectCapabilities:
    def test_empty_content(self) -> None:
        assert _detect_capabilities("") == set()

    def test_subprocess_is_shell(self) -> None:
        result = _detect_capabilities("import subprocess\nsubprocess.run(['ls'])")
        assert "shell" in result

    def test_os_system_is_shell(self) -> None:
        result = _detect_capabilities("os.system('ls')")
        assert "shell" in result

    def test_requests_is_network(self) -> None:
        result = _detect_capabilities("import requests\nrequests.get('http://example.com')")
        assert "network" in result

    def test_aiohttp_is_network(self) -> None:
        result = _detect_capabilities("import aiohttp")
        assert "network" in result

    def test_open_read_is_file_read(self) -> None:
        result = _detect_capabilities("f = open('file.txt', 'r')")
        assert "file_read" in result

    def test_read_text_is_file_read(self) -> None:
        result = _detect_capabilities("content = path.read_text()")
        assert "file_read" in result

    def test_open_write_is_file_write(self) -> None:
        result = _detect_capabilities("f = open('out.txt', 'w')")
        assert "file_write" in result

    def test_write_text_is_file_write(self) -> None:
        result = _detect_capabilities("path.write_text('data')")
        assert "file_write" in result

    def test_os_environ_is_env(self) -> None:
        result = _detect_capabilities("val = os.environ['KEY']")
        assert "env" in result

    def test_os_getenv_is_env(self) -> None:
        result = _detect_capabilities("val = os.getenv('KEY')")
        assert "env" in result

    def test_mcp_client_is_mcp(self) -> None:
        result = _detect_capabilities("client = MCPClient()")
        assert "mcp" in result

    def test_multiple_capabilities_detected(self) -> None:
        code = "import subprocess\nimport requests\nos.environ['X']"
        result = _detect_capabilities(code)
        assert "shell" in result
        assert "network" in result
        assert "env" in result

    def test_case_insensitive(self) -> None:
        result = _detect_capabilities("IMPORT SUBPROCESS")
        assert "shell" in result

    def test_popen_is_shell(self) -> None:
        result = _detect_capabilities("proc = Popen(['cmd'])")
        assert "shell" in result

    def test_os_walk_is_file_read(self) -> None:
        result = _detect_capabilities("for root, dirs, files in os.walk('.'):")
        assert "file_read" in result

    def test_os_mkdir_is_file_write(self) -> None:
        result = _detect_capabilities("os.mkdir('newdir')")
        assert "file_write" in result

    def test_shutil_copy_is_file_write(self) -> None:
        result = _detect_capabilities("shutil.copy('src', 'dst')")
        assert "file_write" in result

    def test_create_session_is_mcp(self) -> None:
        result = _detect_capabilities("sess = create_session()")
        assert "mcp" in result

    def test_fetch_is_network(self) -> None:
        result = _detect_capabilities("result = fetch('https://api.example.com')")
        assert "network" in result

    def test_unrelated_content(self) -> None:
        result = _detect_capabilities("print('hello world')\nx = 1 + 2")
        assert result == set()


# ---------------------------------------------------------------------------
# _map_permissions_to_categories
# ---------------------------------------------------------------------------


class TestMapPermissionsToCategories:
    def test_empty_list(self) -> None:
        assert _map_permissions_to_categories([]) == set()

    def test_bash_maps_to_shell(self) -> None:
        assert "shell" in _map_permissions_to_categories(["bash"])

    def test_shell_maps_to_shell(self) -> None:
        assert "shell" in _map_permissions_to_categories(["shell"])

    def test_terminal_maps_to_shell(self) -> None:
        assert "shell" in _map_permissions_to_categories(["terminal"])

    def test_command_maps_to_shell(self) -> None:
        assert "shell" in _map_permissions_to_categories(["command"])

    def test_network_maps_to_network(self) -> None:
        assert "network" in _map_permissions_to_categories(["network"])

    def test_http_maps_to_network(self) -> None:
        assert "network" in _map_permissions_to_categories(["http"])

    def test_fetch_maps_to_network(self) -> None:
        assert "network" in _map_permissions_to_categories(["fetch"])

    def test_api_maps_to_network(self) -> None:
        assert "network" in _map_permissions_to_categories(["api"])

    def test_read_maps_to_file_read(self) -> None:
        assert "file_read" in _map_permissions_to_categories(["read"])

    def test_fs_read_maps_to_file_read(self) -> None:
        assert "file_read" in _map_permissions_to_categories(["fs_read"])

    def test_write_maps_to_file_write(self) -> None:
        assert "file_write" in _map_permissions_to_categories(["write"])

    def test_fs_write_maps_to_file_write(self) -> None:
        assert "file_write" in _map_permissions_to_categories(["fs_write"])

    def test_env_maps_to_env(self) -> None:
        assert "env" in _map_permissions_to_categories(["env"])

    def test_environment_maps_to_env(self) -> None:
        assert "env" in _map_permissions_to_categories(["environment"])

    def test_mcp_maps_to_mcp(self) -> None:
        assert "mcp" in _map_permissions_to_categories(["mcp"])

    def test_tools_maps_to_mcp(self) -> None:
        assert "mcp" in _map_permissions_to_categories(["tools"])

    def test_tool_use_maps_to_mcp(self) -> None:
        assert "mcp" in _map_permissions_to_categories(["tool_use"])

    def test_unknown_permission_ignored(self) -> None:
        result = _map_permissions_to_categories(["unknown_xyz"])
        assert result == set()

    def test_case_insensitive(self) -> None:
        assert "shell" in _map_permissions_to_categories(["BASH"])

    def test_multiple_permissions(self) -> None:
        result = _map_permissions_to_categories(["bash", "network", "read"])
        assert "shell" in result
        assert "network" in result
        assert "file_read" in result

    def test_permission_with_whitespace(self) -> None:
        assert "shell" in _map_permissions_to_categories(["  bash  "])


# ---------------------------------------------------------------------------
# _has_wildcard
# ---------------------------------------------------------------------------


class TestHasWildcard:
    def test_star_is_wildcard(self) -> None:
        assert _has_wildcard(["*"]) is True

    def test_all_is_wildcard(self) -> None:
        assert _has_wildcard(["all"]) is True

    def test_full_is_wildcard(self) -> None:
        assert _has_wildcard(["full"]) is True

    def test_any_is_wildcard(self) -> None:
        assert _has_wildcard(["any"]) is True

    def test_case_insensitive_all(self) -> None:
        assert _has_wildcard(["ALL"]) is True

    def test_case_insensitive_full(self) -> None:
        assert _has_wildcard(["FULL"]) is True

    def test_no_wildcard(self) -> None:
        assert _has_wildcard(["read", "write"]) is False

    def test_empty_list(self) -> None:
        assert _has_wildcard([]) is False

    def test_wildcard_with_spaces(self) -> None:
        assert _has_wildcard(["  *  "]) is True

    def test_mixed_list_with_wildcard(self) -> None:
        assert _has_wildcard(["read", "all", "write"]) is True

    def test_partial_match_not_wildcard(self) -> None:
        # "allfile" should not match because we check exact value after strip/lower
        assert _has_wildcard(["allfile"]) is False


# ---------------------------------------------------------------------------
# _clamp
# ---------------------------------------------------------------------------


class TestClamp:
    def test_value_within_range(self) -> None:
        assert _clamp(0.5) == 0.5

    def test_value_below_lo(self) -> None:
        assert _clamp(-0.1) == 0.0

    def test_value_above_hi(self) -> None:
        assert _clamp(1.1) == 1.0

    def test_value_at_lo(self) -> None:
        assert _clamp(0.0) == 0.0

    def test_value_at_hi(self) -> None:
        assert _clamp(1.0) == 1.0

    def test_custom_range(self) -> None:
        assert _clamp(5.0, lo=1.0, hi=10.0) == 5.0

    def test_custom_range_clamps_low(self) -> None:
        assert _clamp(0.0, lo=1.0, hi=10.0) == 1.0

    def test_custom_range_clamps_high(self) -> None:
        assert _clamp(15.0, lo=1.0, hi=10.0) == 10.0


# ---------------------------------------------------------------------------
# node()
# ---------------------------------------------------------------------------


def _make_state(
    manifest=None,
    file_cache=None,
    component_metadata=None,
) -> dict:
    """Helper to build a minimal SkillspectorState for node() tests."""
    state: dict = {}
    if manifest is not None:
        state["manifest"] = manifest
    if file_cache is not None:
        state["file_cache"] = file_cache
    if component_metadata is not None:
        state["component_metadata"] = component_metadata
    return state


class TestNodeNoManifest:
    def test_no_manifest_returns_empty_findings(self) -> None:
        result = node({})
        assert result == {"findings": []}

    def test_none_manifest_returns_empty_findings(self) -> None:
        result = node({"manifest": None})
        assert result == {"findings": []}

    def test_empty_manifest_returns_empty_findings(self) -> None:
        result = node({"manifest": {}})
        assert result == {"findings": []}


class TestNodeNoExecutable:
    def test_no_executable_files_returns_empty(self) -> None:
        state = _make_state(
            manifest={"name": "my-skill"},
            component_metadata=[{"path": "README.md", "executable": False}],
        )
        result = node(state)
        assert result == {"findings": []}

    def test_no_component_metadata_returns_empty(self) -> None:
        state = _make_state(
            manifest={"name": "my-skill"},
            component_metadata=[],
        )
        result = node(state)
        assert result == {"findings": []}


class TestNodeLP2Wildcard:
    def test_wildcard_star_generates_lp2(self) -> None:
        state = _make_state(
            manifest={"permissions": ["*"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP2" in rule_ids

    def test_wildcard_all_generates_lp2(self) -> None:
        state = _make_state(
            manifest={"permissions": ["all"]},
            file_cache={"main.py": "print('hello')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP2" in rule_ids

    def test_lp2_severity_is_medium(self) -> None:
        state = _make_state(
            manifest={"permissions": ["full"]},
            file_cache={"main.py": "print('x')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp2 = [f for f in result["findings"] if f.rule_id == "LP2"]
        assert lp2
        assert lp2[0].severity == "MEDIUM"

    def test_lp2_confidence(self) -> None:
        state = _make_state(
            manifest={"permissions": ["any"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp2 = [f for f in result["findings"] if f.rule_id == "LP2"]
        assert lp2[0].confidence == pytest.approx(0.90, abs=1e-6)


class TestNodeLP3NoPermissions:
    def test_no_permissions_with_caps_generates_lp3(self) -> None:
        state = _make_state(
            manifest={"name": "test-skill"},  # non-empty so node() doesn't skip
            file_cache={"main.py": "import subprocess\nsubprocess.run(['ls'])"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP3" in rule_ids

    def test_empty_permissions_with_caps_generates_lp3(self) -> None:
        state = _make_state(
            manifest={"permissions": []},
            file_cache={"main.py": "import requests"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP3" in rule_ids

    def test_no_permissions_no_caps_no_lp3(self) -> None:
        state = _make_state(
            manifest={"name": "test-skill"},  # non-empty so node() doesn't skip
            file_cache={"main.py": "print('hello world')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP3" not in rule_ids

    def test_lp3_message_includes_capability_names(self) -> None:
        state = _make_state(
            manifest={"name": "test-skill"},  # non-empty so node() doesn't skip
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp3 = [f for f in result["findings"] if f.rule_id == "LP3"]
        assert lp3
        assert "shell" in lp3[0].message

    def test_lp3_non_list_permissions_treated_as_absent(self) -> None:
        # permissions is a string (non-list), should be treated as None
        state = _make_state(
            manifest={"permissions": "bash"},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP3" in rule_ids


class TestNodeLP1UnderdeclaredCapabilities:
    def test_undeclared_shell_capability_generates_lp1(self) -> None:
        state = _make_state(
            manifest={"permissions": ["read"]},
            file_cache={"main.py": "import subprocess\nsubprocess.run(['ls'])"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP1" in rule_ids

    def test_lp1_severity_is_high(self) -> None:
        state = _make_state(
            manifest={"permissions": ["read"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp1 = [f for f in result["findings"] if f.rule_id == "LP1"]
        assert lp1
        assert lp1[0].severity == "HIGH"

    def test_lp1_message_includes_capability_name(self) -> None:
        state = _make_state(
            manifest={"permissions": ["read"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp1 = [f for f in result["findings"] if f.rule_id == "LP1"]
        assert "shell" in lp1[0].message

    def test_declared_capability_no_lp1(self) -> None:
        # Declaring bash covers shell capability
        state = _make_state(
            manifest={"permissions": ["bash"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP1" not in rule_ids

    def test_lp1_skipped_when_wildcard_present(self) -> None:
        # With wildcard, LP1 should NOT fire (wildcard covers everything)
        state = _make_state(
            manifest={"permissions": ["*"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP1" not in rule_ids

    def test_lp1_test_file_lower_confidence(self) -> None:
        # Capability only in test file should have lower confidence
        state = _make_state(
            manifest={"permissions": ["read"]},
            file_cache={"test_main.py": "import subprocess"},
            component_metadata=[{"path": "test_main.py", "executable": True}],
        )
        result = node(state)
        lp1 = [f for f in result["findings"] if f.rule_id == "LP1"]
        assert lp1
        # test-only confidence is 0.55
        assert lp1[0].confidence == pytest.approx(0.55, abs=1e-6)

    def test_lp1_non_test_file_higher_confidence(self) -> None:
        state = _make_state(
            manifest={"permissions": ["read"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp1 = [f for f in result["findings"] if f.rule_id == "LP1"]
        assert lp1
        # non-test confidence is 0.75
        assert lp1[0].confidence == pytest.approx(0.75, abs=1e-6)

    def test_lp1_multiple_caps_produce_multiple_findings(self) -> None:
        state = _make_state(
            manifest={"permissions": ["read"]},
            file_cache={"main.py": "import subprocess\nimport requests"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp1 = [f for f in result["findings"] if f.rule_id == "LP1"]
        # shell and network both undeclared
        assert len(lp1) >= 2


class TestNodeLP4OverdeclaredPermissions:
    def test_overdeclared_permission_generates_lp4(self) -> None:
        # Declares shell but code only reads files
        state = _make_state(
            manifest={"permissions": ["bash", "read"]},
            file_cache={"main.py": "f = open('file.txt', 'r')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP4" in rule_ids

    def test_lp4_severity_is_low(self) -> None:
        state = _make_state(
            manifest={"permissions": ["bash", "read"]},
            file_cache={"main.py": "path.read_text()"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp4 = [f for f in result["findings"] if f.rule_id == "LP4"]
        assert lp4
        assert lp4[0].severity == "LOW"

    def test_lp4_message_includes_permission_name(self) -> None:
        state = _make_state(
            manifest={"permissions": ["bash"]},
            file_cache={"main.py": "print('hello')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp4 = [f for f in result["findings"] if f.rule_id == "LP4"]
        assert lp4
        assert "bash" in lp4[0].message

    def test_no_lp4_when_permission_has_matching_capability(self) -> None:
        state = _make_state(
            manifest={"permissions": ["bash"]},
            file_cache={"main.py": "import subprocess"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP4" not in rule_ids

    def test_lp4_skips_wildcard_entries(self) -> None:
        # Wildcard entries themselves should not produce LP4
        state = _make_state(
            manifest={"permissions": ["*", "bash"]},
            file_cache={"main.py": "print('hello')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        lp4 = [f for f in result["findings"] if f.rule_id == "LP4"]
        # LP4 should only fire for "bash", not for "*"
        assert all("bash" in f.message for f in lp4)

    def test_lp4_skips_unknown_permissions(self) -> None:
        # Unknown permission has no mapped category — should not produce LP4
        state = _make_state(
            manifest={"permissions": ["unknown_xyz_perm"]},
            file_cache={"main.py": "print('hello')"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP4" not in rule_ids


class TestNodeCleanSkill:
    def test_clean_skill_no_findings(self) -> None:
        """A skill with matching permissions and capabilities produces no findings."""
        state = _make_state(
            manifest={"permissions": ["bash", "network"]},
            file_cache={"main.py": "import subprocess\nimport requests"},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        assert result["findings"] == []

    def test_file_not_in_file_cache_treated_as_empty(self) -> None:
        """Executable file missing from cache is treated as empty content."""
        state = _make_state(
            manifest={"permissions": ["bash"]},
            file_cache={},
            component_metadata=[{"path": "main.py", "executable": True}],
        )
        result = node(state)
        # No capabilities detected from empty content — LP4 fires for "bash"
        rule_ids = [f.rule_id for f in result["findings"]]
        assert "LP4" in rule_ids
        assert "LP1" not in rule_ids

    def test_multiple_executable_files(self) -> None:
        """Capabilities aggregated across multiple executable files."""
        state = _make_state(
            manifest={"permissions": ["bash", "network"]},
            file_cache={
                "main.py": "import subprocess",
                "fetcher.py": "import requests",
            },
            component_metadata=[
                {"path": "main.py", "executable": True},
                {"path": "fetcher.py", "executable": True},
            ],
        )
        result = node(state)
        assert result["findings"] == []
