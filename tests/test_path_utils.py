from pt.core.utils import path_utils


def test_data_root_prefers_the_running_checkout_over_a_stale_working_directory(tmp_path, monkeypatch):
    old_checkout = tmp_path / "old-checkout"
    new_checkout = tmp_path / "new-checkout"
    old_checkout.mkdir()
    new_checkout.mkdir()
    (old_checkout / "pyproject.toml").touch()
    (new_checkout / "pyproject.toml").touch()
    launcher = new_checkout / "main.py"
    launcher.touch()
    monkeypatch.delenv("PT_DATA_ROOT", raising=False)
    monkeypatch.chdir(old_checkout)
    monkeypatch.setattr(path_utils.sys, "argv", [str(launcher)])

    assert path_utils.get_default_app_root() == str(new_checkout)

