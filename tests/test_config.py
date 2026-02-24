from src.config import PATHS, ensure_dirs, get_device, get_runtime_summary

def test_config_smoke():
    ensure_dirs()
    assert PATHS.root.exists()
    assert get_device() in {"cpu", "cuda", "mps"}
    assert "device=" in get_runtime_summary()
