import json
from unittest.mock import Mock

import launch_observatory


def test_launcher_rejects_a_server_from_another_checkout(tmp_path, monkeypatch):
    expected_app = tmp_path / "src" / "pt" / "api" / "app.py"
    expected_app.parent.mkdir(parents=True)
    expected_app.touch()
    monkeypatch.setattr(launch_observatory, "ROOT", str(tmp_path))
    response = Mock()
    response.read.return_value = json.dumps({"checkout_id": "different-checkout"}).encode()
    context = Mock()
    context.__enter__ = Mock(return_value=response)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(launch_observatory.urllib.request, "urlopen", lambda *_args, **_kwargs: context)

    assert not launch_observatory.server_matches_checkout()


def test_launcher_accepts_the_server_from_this_checkout(tmp_path, monkeypatch):
    expected_app = tmp_path / "src" / "pt" / "api" / "app.py"
    expected_app.parent.mkdir(parents=True)
    expected_app.touch()
    monkeypatch.setattr(launch_observatory, "ROOT", str(tmp_path))
    response = Mock()
    checkout_id = launch_observatory.uuid.uuid5(
        launch_observatory.uuid.NAMESPACE_URL,
        launch_observatory.os.path.normcase(launch_observatory.os.path.realpath(expected_app)),
    ).hex
    response.read.return_value = json.dumps({"checkout_id": checkout_id}).encode()
    context = Mock()
    context.__enter__ = Mock(return_value=response)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(launch_observatory.urllib.request, "urlopen", lambda *_args, **_kwargs: context)

    assert launch_observatory.server_matches_checkout()
