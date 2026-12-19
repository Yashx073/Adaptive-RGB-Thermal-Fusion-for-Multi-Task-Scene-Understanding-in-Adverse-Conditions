from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
COPIES = [ROOT / "guide_training" / "guide_gpu_training",
          ROOT / "guide_training" / "guide_gpu_training_2"]
PACKAGED_FILES = (
    "README.md", "app.py", "pyproject.toml", "requirements.txt", "requirements-lock.txt",
    "configs/class_mappings.yaml", "train_model.py", "docs/gpu_v2.md", "docs/results.md",
    *(path.relative_to(ROOT).as_posix() for name in ("scripts", "src")
      for path in sorted((ROOT / name).rglob("*.py"))),
    "data/labels/flir.csv", "data/labels/m3fd.csv", "data/labels/kaist.csv",
)


def test_guide_copies_match_validated_source_tree():
    for copy in COPIES:
        for relative in PACKAGED_FILES:
            assert (copy / relative).read_bytes() == (ROOT / relative).read_bytes(), relative
        assert "Canonical package source commit:" in (copy / "SOURCE_COMMIT.txt").read_text()


def test_training_archive_contains_the_validated_source_files():
    archive_path = ROOT / "guide_training" / "guide_gpu_training.zip"
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for relative in PACKAGED_FILES:
            assert archive.read(relative) == (ROOT / relative).read_bytes(), relative
