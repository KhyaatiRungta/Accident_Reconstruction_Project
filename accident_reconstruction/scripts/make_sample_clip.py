"""Create the synthetic integration-test clip: python scripts/make_sample_clip.py"""
from pathlib import Path
from accrecon.synthetic import make_sample_clip

if __name__ == "__main__":
    p = make_sample_clip(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "sample_synthetic.mp4")
    print(f"wrote {p}")
