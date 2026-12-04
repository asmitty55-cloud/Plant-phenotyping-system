import cv2
import numpy as np

from pt.core.analysis.image_analysis import calculate_canopy_metrics


def test_higher_green_sensitivity_includes_more_pixels():
    hsv = np.full((96, 96, 3), (22, 100, 150), dtype=np.uint8)
    hsv[24:72, 24:72] = (60, 220, 180)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    strict = calculate_canopy_metrics(frame, 1.0, green_sensitivity=0)
    permissive = calculate_canopy_metrics(frame, 1.0, green_sensitivity=100)

    assert strict["canopy_pixels"] < permissive["canopy_pixels"]
    assert strict["canopy_pixels"] > 0


def test_default_sensitivity_matches_explicit_default():
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    default = calculate_canopy_metrics(frame, 1.0)
    explicit_default = calculate_canopy_metrics(frame, 1.0, green_sensitivity=50)

    assert default["canopy_pixels"] == explicit_default["canopy_pixels"]


def test_preview_endpoint_uses_requested_sensitivity(tmp_path, monkeypatch):
    from pt.api import app as api_app

    device_dir = tmp_path / "camera-a"
    device_dir.mkdir()
    image_path = device_dir / "capture_20261003_120000.jpg"
    assert cv2.imwrite(str(image_path), np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(api_app, "CAPTURES_DIR", str(tmp_path))
    calls = []

    def preview_calculator(frame, px_per_mm, device_id=None, auto_ignore_mask=None, green_sensitivity=None):
        calls.append((device_id, green_sensitivity))
        return {"mask": np.full(frame.shape[:2], 255, dtype=np.uint8)}

    monkeypatch.setattr(api_app, "calculate_canopy_metrics", preview_calculator)
    response = api_app.app.test_client().get("/segmentation_preview/camera-a?sensitivity=83")

    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
    assert calls == [("camera-a", 83)]