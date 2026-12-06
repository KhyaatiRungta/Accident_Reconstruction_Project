from pathlib import Path

import pytest

from accrecon.synthetic import make_sample_clip

FIXTURE = Path(__file__).parent / "fixtures" / "sample_synthetic.mp4"


@pytest.fixture(scope="session")
def sample_clip() -> Path:
    if not FIXTURE.exists():
        make_sample_clip(FIXTURE)
    return FIXTURE


@pytest.fixture(autouse=True)
def _no_ai_summary_calls(monkeypatch):
    """Tests never call OpenRouter, even if a key is in .env: the AI summary is tested with a fake model only."""
    monkeypatch.setenv("ACCRECON_DISABLE_AI_SUMMARY", "1")
