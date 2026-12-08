"""Extract the bundled, checksum-verified project data and saved models."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    metadata = json.loads((ROOT / "assets.json").read_text(encoding="utf-8"))
    archive = ROOT / metadata["archive"]
    if not archive.exists():
        raise FileNotFoundError("Download data-and-models.zip from this repository before running setup.")
    with archive.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != metadata["sha256"]:
        raise ValueError("Asset ZIP checksum mismatch. Download a fresh copy from the repository.")
    with zipfile.ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            target = (ROOT / entry.filename).resolve()
            if not target.is_relative_to(ROOT.resolve()) or entry.filename.split("/")[0] not in {"data", "models", "results"}:
                raise ValueError("Unexpected path in asset archive.")
        bundle.extractall(ROOT)
    for relative, expected in metadata["files"].items():
        with (ROOT / relative).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Extracted file checksum mismatch: {relative}")
    print("Ready: raw/processed datasets and both saved models are in data/ and models/.")

if __name__ == "__main__":
    main()
