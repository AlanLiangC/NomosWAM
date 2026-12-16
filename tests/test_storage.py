import os
import tempfile
from pathlib import Path

from nomoswam import storage


def test_project_storage_replaces_cached_tempdir(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "PROJECT", tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    monkeypatch.setattr(os, "environ", {"TMPDIR": "/tmp", "XDG_CACHE_HOME": "/root/.cache"})
    repo = tmp_path / "Projects/WAM-VLA/NomosWAM"
    storage.configure_storage(repo)
    with tempfile.NamedTemporaryFile() as f:
        assert Path(f.name).parent == tmp_path / ".nwt"
    assert os.environ["TEMP"] == os.environ["TMP"] == os.environ["TMPDIR"] == tempfile.gettempdir()
    cache = tmp_path / "Artifacts/NomosWAM/cache/tools"
    for key in ("UV_CACHE_DIR", "PIP_CACHE_DIR", "npm_config_cache", "TORCHINDUCTOR_CACHE_DIR"):
        assert Path(os.environ[key]).is_relative_to(cache)


def test_storage_is_scoped_to_this_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "PROJECT", tmp_path / "workspace")
    assert storage.storage_env(tmp_path / "elsewhere") == {}
    assert not (tmp_path / "workspace").exists()
