from pathlib import Path

import pytest
import yaml

from tools.modal_detect_plan import detect_argv, load_modal_config, out_rel, volume_path

CFG = Path(__file__).resolve().parents[1] / "config" / "modal_detect.yaml"


def test_repo_config_loads():
    cfg = load_modal_config(CFG)
    assert cfg["max_parallel"] >= 1 and cfg["timeout_minutes"] >= 1


@pytest.mark.parametrize("change", [{"extra": 1}, {"schema": "other"}, {"max_parallel": 0}, {"timeout_minutes": "x"}])
def test_config_fails_closed(tmp_path, change):
    cfg = {**yaml.safe_load(CFG.read_text()), **change}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        load_modal_config(p)


@pytest.mark.parametrize("bad", ["", "/etc/passwd", "../x", "videos/../../x"])
def test_volume_path_refuses_escape(bad):
    with pytest.raises(ValueError):
        volume_path("/vol", bad)


def test_detect_argv_is_the_mac_cli_on_cuda():
    argv = detect_argv("/vol", "videos/h/a.mp4", out_rel("videos/h/a.mp4", "detections/h"), "/root")
    assert argv[:6] == ["python", "-m", "spana.cli", "detect", "--backend", "local"]
    assert argv[argv.index("--device") + 1] == "cuda" and argv[argv.index("--video") + 1] == "/vol/videos/h/a.mp4"
    assert argv[argv.index("--out") + 1] == "/vol/detections/h/a.det.json"
    with pytest.raises(ValueError):
        detect_argv("/vol", "../a.mp4", "detections/a.det.json", "/root")
