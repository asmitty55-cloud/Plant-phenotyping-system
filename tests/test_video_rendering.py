import cv2
import numpy as np


def test_video_rendering_uses_opencv_when_ffmpeg_is_unavailable(monkeypatch, tmp_path):
    from pt.api import app as api_app

    captures_dir = tmp_path / "captures"
    device_dir = captures_dir / "camera_a"
    device_dir.mkdir(parents=True)
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    frame = np.full((48, 64, 3), 120, dtype=np.uint8)
    image_names = [
        "capture_20260101_120000.jpg",
        "night_20260101_120100.jpg",
    ]
    for image_name in image_names:
        assert cv2.imwrite(str(device_dir / image_name), frame)

    monkeypatch.setattr(api_app, "CAPTURES_DIR", str(captures_dir))
    monkeypatch.setattr(api_app, "VIDEOS_DIR", str(videos_dir))
    monkeypatch.setattr(api_app, "get_ffmpeg", lambda: None)
    output_file = videos_dir / "camera_a.mp4"

    ok, message = api_app._render_video_from_frames("camera_a", image_names, str(output_file))

    assert ok, message
    reader = cv2.VideoCapture(str(output_file))
    try:
        assert reader.isOpened()
        assert int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) == 11
        assert (int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (64, 48)
    finally:
        reader.release()
