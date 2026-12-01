"""Build the reviewer ZIP from the explicitly listed working-tree files."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools/submission-files.txt"
OUTPUT = ROOT / "artifacts/submission-artifact.zip"


def main():
    members = MANIFEST.read_text(encoding="utf-8").splitlines()
    if len(members) != len(set(members)):
        raise ValueError(f"Duplicate path in {MANIFEST}")
    OUTPUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as staging:
        archive = Path(staging) / OUTPUT.name
        with ZipFile(archive, "w") as bundle:
            for name in members:
                source = ROOT / name
                if Path(name).is_absolute() or source.resolve() != source or not source.is_file():
                    raise ValueError(f"Missing or invalid submission file: {name}")
                # ZipInfo's fixed timestamp makes repeated exports of identical inputs comparable.
                info = ZipInfo(name)
                info.create_system = 3
                permissions = 0o100755 if source.stat().st_mode & 0o111 else 0o100644
                info.external_attr = permissions << 16
                compression = ZIP_STORED if source.suffix in {".zip", ".gz"} else ZIP_DEFLATED
                bundle.writestr(info, source.read_bytes(), compress_type=compression)
        archive.replace(OUTPUT)
    print(f"Packaged {len(members)} files in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
