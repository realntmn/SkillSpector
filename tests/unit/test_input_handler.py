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

"""Tests for skillspector input_handler (resolve directory, zip, single file)."""

from pathlib import Path

import pytest

from skillspector.input_handler import InputHandler


def test_resolve_directory(tmp_path: Path) -> None:
    """Resolving a local directory returns path and source_type directory."""
    (tmp_path / "SKILL.md").write_text("# Skill", encoding="utf-8")
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve(str(tmp_path))
        assert resolved.is_dir()
        assert (resolved / "SKILL.md").exists()
        assert source_type == "directory"
    finally:
        handler.cleanup()


def test_resolve_single_md_file(tmp_path: Path) -> None:
    """Resolving a single .md file wraps it in a temp dir."""
    f = tmp_path / "doc.md"
    f.write_text("# Doc", encoding="utf-8")
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve(str(f))
        assert resolved.is_dir()
        assert (resolved / "doc.md").exists()
        assert source_type == "file"
    finally:
        handler.cleanup()


def test_resolve_zip_file(tmp_path: Path) -> None:
    """Resolving a .zip file extracts and returns the extract dir."""
    import zipfile

    (tmp_path / "SKILL.md").write_text("# Skill", encoding="utf-8")
    zip_path = tmp_path / "skill.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(tmp_path / "SKILL.md", "SKILL.md")
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve(str(zip_path))
        assert resolved.is_dir()
        assert source_type == "zip"
    finally:
        handler.cleanup()


def test_resolve_nonexistent_raises() -> None:
    """Resolving a nonexistent path raises FileNotFoundError or ValueError."""
    handler = InputHandler()
    with pytest.raises((FileNotFoundError, ValueError)):
        handler.resolve("/nonexistent/path/xyz")


def test_resolve_single_non_md_file(tmp_path: Path) -> None:
    """Resolving a single non-.md file (e.g. .txt) wraps it in a temp dir."""
    f = tmp_path / "readme.txt"
    f.write_text("Read me", encoding="utf-8")
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve(str(f))
        assert resolved.is_dir()
        assert (resolved / "readme.txt").exists()
        assert source_type == "file"
    finally:
        handler.cleanup()


def test_cleanup_idempotent(tmp_path: Path) -> None:
    """cleanup() can be called after resolve and does not raise."""
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    handler = InputHandler()
    handler.resolve(str(tmp_path / "a.md"))
    handler.cleanup()
    handler.cleanup()


# ---------------------------------------------------------------------------
# _is_git_url edge cases (no network required)
# ---------------------------------------------------------------------------


def test_is_git_url_github_repo() -> None:
    handler = InputHandler()
    assert handler._is_git_url("https://github.com/user/repo") is True


def test_is_git_url_github_raw_file_is_not_git() -> None:
    handler = InputHandler()
    assert handler._is_git_url("https://github.com/user/repo/raw/main/SKILL.md") is False


def test_is_git_url_github_blob_is_not_git() -> None:
    handler = InputHandler()
    assert handler._is_git_url("https://github.com/user/repo/blob/main/README.md") is False


def test_is_git_url_github_md_file_is_not_git() -> None:
    handler = InputHandler()
    assert handler._is_git_url("https://github.com/user/repo/SKILL.md") is False


def test_is_git_url_dot_git_suffix() -> None:
    handler = InputHandler()
    assert handler._is_git_url("https://example.com/my-repo.git") is True


def test_is_git_url_git_at_prefix() -> None:
    handler = InputHandler()
    assert handler._is_git_url("git@github.com:user/repo.git") is True


def test_is_git_url_plain_https_non_git_host() -> None:
    handler = InputHandler()
    assert handler._is_git_url("https://example.com/some/path") is False


def test_is_git_url_local_path() -> None:
    handler = InputHandler()
    assert handler._is_git_url("/tmp/my-skill") is False


def test_is_file_url_plain_https() -> None:
    handler = InputHandler()
    assert handler._is_file_url("https://example.com/SKILL.md") is True


def test_is_file_url_github_repo_is_not_file_url() -> None:
    handler = InputHandler()
    assert handler._is_file_url("https://github.com/user/repo") is False


def test_is_file_url_local_path_is_false() -> None:
    handler = InputHandler()
    assert handler._is_file_url("/tmp/some/path") is False


# ---------------------------------------------------------------------------
# temp_dir_for_cleanup returns None before and path after
# ---------------------------------------------------------------------------


def test_temp_dir_for_cleanup_before_resolve() -> None:
    handler = InputHandler()
    assert handler.temp_dir_for_cleanup() is None


def test_temp_dir_for_cleanup_after_resolve(tmp_path: Path) -> None:
    f = tmp_path / "skill.md"
    f.write_text("# Skill", encoding="utf-8")
    handler = InputHandler()
    try:
        handler.resolve(str(f))
        td = handler.temp_dir_for_cleanup()
        assert td is not None
        assert td.is_dir()
    finally:
        handler.cleanup()


# ---------------------------------------------------------------------------
# ZIP error paths
# ---------------------------------------------------------------------------


def test_resolve_zip_not_found_raises() -> None:
    handler = InputHandler()
    with pytest.raises((FileNotFoundError, ValueError)):
        handler.resolve("/nonexistent/archive.zip")


def test_resolve_bad_zip_raises(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_bytes(b"not a zip file at all")
    handler = InputHandler()
    with pytest.raises(ValueError, match="Invalid zip"):
        handler.resolve(str(bad_zip))


def test_resolve_zip_single_dir_unwrapped(tmp_path: Path) -> None:
    """A zip containing a single top-level directory is unwrapped to that directory."""
    import zipfile

    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "SKILL.md").write_text("# Skill", encoding="utf-8")
    zip_path = tmp_path / "wrapped.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(inner / "SKILL.md", "inner/SKILL.md")
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve(str(zip_path))
        assert resolved.is_dir()
        assert (resolved / "SKILL.md").exists()
        assert source_type == "zip"
    finally:
        handler.cleanup()


# ---------------------------------------------------------------------------
# _wrap_single_file error path
# ---------------------------------------------------------------------------


def test_wrap_single_file_not_found_raises() -> None:
    handler = InputHandler()
    with pytest.raises((FileNotFoundError, ValueError)):
        handler.resolve("/nonexistent/SKILL.md")


# ---------------------------------------------------------------------------
# _clone_git — subprocess mocking
# ---------------------------------------------------------------------------


def test_clone_git_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_clone_git creates the clone dir and returns it on success."""
    import subprocess

    clone_target: list[Path] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        dest = Path(cmd[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "SKILL.md").write_text("# cloned", encoding="utf-8")
        clone_target.append(dest)

    monkeypatch.setattr(subprocess, "run", fake_run)
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve("https://github.com/user/repo")
        assert source_type == "git"
        assert resolved.is_dir()
    finally:
        handler.cleanup()


def test_clone_git_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """_clone_git raises ValueError when git returns a non-zero exit code."""
    import subprocess

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        raise subprocess.CalledProcessError(
            128, cmd, stderr=b"repository not found"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    handler = InputHandler()
    with pytest.raises(ValueError, match="Failed to clone"):
        handler.resolve("https://github.com/user/repo")


def test_clone_git_timeout_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """_clone_git raises ValueError when git clone times out."""
    import subprocess

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd, 60)

    monkeypatch.setattr(subprocess, "run", fake_run)
    handler = InputHandler()
    with pytest.raises(ValueError, match="timed out"):
        handler.resolve("https://github.com/user/repo")


def test_clone_git_not_installed_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """_clone_git raises ValueError when git binary is not found."""
    import subprocess

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(subprocess, "run", fake_run)
    handler = InputHandler()
    with pytest.raises(ValueError, match="[Gg]it"):
        handler.resolve("https://github.com/user/repo")


# ---------------------------------------------------------------------------
# _download_file — httpx mocking
# ---------------------------------------------------------------------------


def test_download_file_md_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_download_file saves a .md file and returns the temp dir."""
    import httpx

    class FakeResponse:
        content = b"# Remote Skill"
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            pass

    class FakeClient:
        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def get(self, url: str) -> FakeResponse:
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: FakeClient())
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve("https://example.com/SKILL.md")
        assert source_type == "url"
        assert resolved.is_dir()
        assert (resolved / "SKILL.md").exists()
    finally:
        handler.cleanup()


def test_download_file_http_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """_download_file raises ValueError on HTTP error."""
    import httpx

    class FakeClient:
        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def get(self, url: str) -> None:
            raise httpx.HTTPStatusError(
                "404",
                request=httpx.Request("GET", url),
                response=httpx.Response(404),
            )

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: FakeClient())
    handler = InputHandler()
    with pytest.raises(ValueError, match="Failed to download"):
        handler.resolve("https://example.com/SKILL.md")


def test_download_file_zip_content_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_download_file extracts a zip response when content-type is application/zip."""
    import io
    import zipfile

    import httpx

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("SKILL.md", "# zipped skill")
    zip_bytes = buf.getvalue()

    class FakeResponse:
        content = zip_bytes
        headers = {"content-type": "application/zip"}

        def raise_for_status(self) -> None:
            pass

    class FakeClient:
        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def get(self, url: str) -> FakeResponse:
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: FakeClient())
    handler = InputHandler()
    try:
        resolved, source_type = handler.resolve("https://example.com/archive")
        assert source_type == "url"
        assert resolved.is_dir()
    finally:
        handler.cleanup()
