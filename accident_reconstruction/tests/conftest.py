from pathlib import Path

import pytest

from accrecon.synthetic import make_sample_clip

FIXTURE = Path(__file__).parent / "fixtures" / "sample_synthetic.mp4"


@pytest.fixture(scope="session")
def sample_clip() -> Path:
    if not FIXTURE.exists():
        make_sample_clip(FIXTURE)
    return FIXTURE
