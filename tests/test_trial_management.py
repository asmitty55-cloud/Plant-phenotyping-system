import importlib
import re


def _photo_app(tmp_path, monkeypatch):
    monkeypatch.setenv("PT_DATA_ROOT", str(tmp_path))
    import pt.core.analysis.metric_store as metric_store

    metric_store = importlib.reload(metric_store)
    import pt.api.app as api_app

    captures_dir = tmp_path / "captures"
    captures_dir.mkdir(exist_ok=True)
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(api_app, "CAPTURES_DIR", str(captures_dir))
    monkeypatch.setattr(api_app, "VIDEOS_DIR", str(videos_dir))
    monkeypatch.setattr(api_app, "metric_store", metric_store)
    monkeypatch.setattr(api_app, "load_experiments", lambda: [
        {"id": "trial_a", "name": "Trial A", "status": "active", "devices": ["camera_a"]},
        {"id": "trial_b", "name": "Trial B", "status": "active", "devices": ["camera_a", "camera_b"]},
    ])

    images = [
        ("trial_a", "camera_a", "capture_20261001_100000.jpg", b"trial-a"),
        ("trial_b", "camera_a", "capture_20261001_110000.jpg", b"trial-b-a"),
        ("trial_b", "camera_b", "capture_20261001_120000.jpg", b"trial-b-b"),
    ]
    for trial_id, device_id, filename, contents in images:
        device_dir = captures_dir / device_id
        device_dir.mkdir(exist_ok=True)
        image_path = device_dir / filename
        image_path.write_bytes(contents)
        capture_set_id = f"CS_{trial_id}_{device_id}"
        metric_store.create_capture_set(capture_set_id, experiment_id=trial_id, source="test")
        metric_store.register_capture_image(capture_set_id, device_id, filename, str(image_path))

    video_path = videos_dir / "camera_a.mp4"
    video_path.write_bytes(b"compiled-video")
    return api_app, metric_store, captures_dir, video_path


def _challenge_answer(question):
    left, right = map(int, re.search(r"What is (\d+) \+ (\d+)\?", question).groups())
    return left + right


def test_raw_photo_purge_is_limited_to_the_selected_scope(tmp_path, monkeypatch):
    api_app, metric_store, captures_dir, video_path = _photo_app(tmp_path, monkeypatch)
    trial_image = "capture_20261001_100000.jpg"
    other_trial_image = "capture_20261001_110000.jpg"
    other_device_image = "capture_20261001_120000.jpg"
    metric_store.upsert_history_point("camera_a", {
        "timestamp": "2026-10-01 10:00:00",
        "filename": trial_image,
        "area": 42.0,
    })

    response = api_app.app.test_client().post(
        "/api/raw-photos/purge-challenge",
        json={"scope": "trial", "target_id": "trial_a"},
    )
    challenge = response.get_json()
    assert response.status_code == 200
    assert challenge["image_count"] == 1
    assert challenge["videos_preserved"] is True

    purge_response = api_app.app.test_client().post(
        "/api/raw-photos/purge",
        json={
            "challenge_id": challenge["challenge_id"],
            "answer": _challenge_answer(challenge["question"]),
        },
    )

    assert purge_response.status_code == 200
    assert not (captures_dir / "camera_a" / trial_image).exists()
    assert (captures_dir / "camera_a" / other_trial_image).exists()
    assert (captures_dir / "camera_b" / other_device_image).exists()
    assert video_path.read_bytes() == b"compiled-video"
    assert metric_store.capture_set_detail("CS_trial_a_camera_a")["images"] == []
    with metric_store.connect() as connection:
        assert connection.execute(
            "SELECT area FROM metric_history WHERE device_id = ? AND filename = ?",
            ("camera_a", trial_image),
        ).fetchone()["area"] == 42.0


def test_device_and_all_photo_purge_scopes(tmp_path, monkeypatch):
    api_app, _, captures_dir, video_path = _photo_app(tmp_path, monkeypatch)
    client = api_app.app.test_client()

    preview = client.post(
        "/api/raw-photos/purge-challenge",
        json={"scope": "device", "target_id": "camera_a"},
    ).get_json()
    purge = client.post(
        "/api/raw-photos/purge",
        json={"challenge_id": preview["challenge_id"], "answer": _challenge_answer(preview["question"])},
    )
    assert purge.status_code == 200
    assert not list((captures_dir / "camera_a").glob("*.jpg"))
    assert (captures_dir / "camera_b" / "capture_20261001_120000.jpg").exists()

    preview = client.post("/api/raw-photos/purge-challenge", json={"scope": "all"}).get_json()
    purge = client.post(
        "/api/raw-photos/purge",
        json={"challenge_id": preview["challenge_id"], "answer": _challenge_answer(preview["question"])},
    )
    assert purge.status_code == 200
    assert not list(captures_dir.glob("*/*.jpg"))
    assert video_path.read_bytes() == b"compiled-video"


def test_raw_photo_purge_rejects_wrong_addition_answer(tmp_path, monkeypatch):
    api_app, _, captures_dir, _ = _photo_app(tmp_path, monkeypatch)
    client = api_app.app.test_client()
    preview = client.post(
        "/api/raw-photos/purge-challenge",
        json={"scope": "trial", "target_id": "trial_a"},
    ).get_json()

    response = client.post(
        "/api/raw-photos/purge",
        json={"challenge_id": preview["challenge_id"], "answer": _challenge_answer(preview["question"]) + 1},
    )

    assert response.status_code == 400
    assert (captures_dir / "camera_a" / "capture_20261001_100000.jpg").exists()


def test_raw_photo_purge_skips_a_photo_changed_after_preview(tmp_path, monkeypatch):
    api_app, _, captures_dir, _ = _photo_app(tmp_path, monkeypatch)
    client = api_app.app.test_client()
    preview = client.post(
        "/api/raw-photos/purge-challenge",
        json={"scope": "trial", "target_id": "trial_a"},
    ).get_json()
    image_path = captures_dir / "camera_a" / "capture_20261001_100000.jpg"
    image_path.write_bytes(b"new photo content")

    response = client.post(
        "/api/raw-photos/purge",
        json={"challenge_id": preview["challenge_id"], "answer": _challenge_answer(preview["question"])},
    )

    assert response.status_code == 409
    assert image_path.read_bytes() == b"new photo content"


def test_raw_photo_purge_waits_for_capture_to_finish(tmp_path, monkeypatch):
    api_app, _, captures_dir, _ = _photo_app(tmp_path, monkeypatch)
    client = api_app.app.test_client()
    preview = client.post(
        "/api/raw-photos/purge-challenge",
        json={"scope": "trial", "target_id": "trial_a"},
    ).get_json()
    capture_lock = api_app._device_lock("camera_a")
    assert capture_lock.acquire(blocking=False)
    try:
        response = client.post(
            "/api/raw-photos/purge",
            json={"challenge_id": preview["challenge_id"], "answer": _challenge_answer(preview["question"])},
        )
    finally:
        capture_lock.release()

    assert response.status_code == 409
    assert (captures_dir / "camera_a" / "capture_20261001_100000.jpg").exists()


def test_trial_archive_can_be_restored(tmp_path, monkeypatch):
    monkeypatch.setenv("PT_DATA_ROOT", str(tmp_path))
    import pt.core.experiments as experiments
    import pt.api.app as api_app

    monkeypatch.setattr(experiments, "CONFIG_PATH", str(tmp_path / "experiments.yaml"))
    experiments.save_experiments([{
        "id": "trial_a", "name": "Trial A", "status": "active", "devices": ["camera_a"],
    }])
    client = api_app.app.test_client()

    archived = client.post("/experiments/trial_a/archive", json={"archived": True})
    assert archived.status_code == 200
    assert archived.get_json()["experiment"]["status"] == "archived"
    assert experiments.load_experiments()[0]["id"] == "trial_a"

    restored = client.post("/experiments/trial_a/archive", json={"archived": False})
    assert restored.status_code == 200
    assert restored.get_json()["experiment"]["status"] == "active"


def test_health_route_reports_the_running_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("PT_DATA_ROOT", str(tmp_path))
    import pt.api.app as api_app

    response = api_app.app.test_client().get("/api/health")

    assert response.status_code == 200
    assert response.get_json()["checkout_id"] == api_app.APP_CHECKOUT_ID
    dashboard = api_app.app.test_client().get("/")
    assert dashboard.status_code == 200
    assert b"Raw Photo Cleanup" in dashboard.data
    assert b"Archive trial" in dashboard.data
