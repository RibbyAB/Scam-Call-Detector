"""
Workspace tes tidak punya PortAudio maupun GPU, sehingga aplikasi otomatis menganggapnya server CLOUD
(src/realtime/runtime_env.py) dan mengunci Mode Mendalam serta kualitas Whisper. Agar tes mode lokal tetap menguji
mode lokal, bawaannya dipaksa SCAM_CLOUD=0; tes khusus cloud memaksa SCAM_CLOUD=1 sendiri.
"""
import pytest


@pytest.fixture(autouse=True)
def _local_mode_by_default(monkeypatch):
    monkeypatch.setenv("SCAM_CLOUD", "0")
    yield
    from src.realtime import model_loader

    model_loader.set_max_models(None)  # batas model cloud tidak boleh bocor ke tes lain
