"""Reassemble a Colab export only when every part and the final ZIP match SHA-256."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def recover(manifest: Path, destination: Path) -> Path:
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta.get("schema") != 1 or meta.get("archive") != "NLP_Feedback_Results.zip":
        raise ValueError("Unexpected export manifest")
    parts = meta.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("Expected a nonempty list of parts")
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / meta["archive"]
    if archive.exists():
        raise FileExistsError(f"Refusing to overwrite {archive}")
    tmp = archive.with_suffix(".zip.partial")
    if tmp.exists():
        raise FileExistsError(f"Remove incomplete file first: {tmp}")
    try:
        with tmp.open("xb") as out:
            for i, record in enumerate(parts, start=1):
                name = record["name"]
                if name != f"NLP_Feedback_Results.zip.part{i:03d}":
                    raise ValueError(f"Unexpected or out-of-order part: {name}")
                p = manifest.parent / name
                if not p.is_file():
                    raise FileNotFoundError(f"Missing part: {name}")
                if p.stat().st_size != record["bytes"] or sha256(p) != record["sha256"]:
                    raise ValueError(f"Size or SHA-256 mismatch: {name}; download that part again")
                with p.open("rb") as f:
                    shutil.copyfileobj(f, out, 1024 * 1024)
        if tmp.stat().st_size != meta["bytes"] or sha256(tmp) != meta["sha256"]:
            raise ValueError("Reassembled archive does not match the original SHA-256")
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
            if bad is not None:
                raise ValueError(f"ZIP CRC failure: {bad}")
            names = set(z.namelist())
            required = {"model/contract.json", "model/heads.pt", "model/encoder/config.json",
                        "model/tokenizer/tokenizer_config.json", "dataset.csv", "model_comparison.csv"}
            if not required <= names or not any(n.startswith("model/encoder/") and
                n.endswith((".safetensors", ".bin")) for n in names):
                raise ValueError("Archive is missing required project artifacts")
        tmp.replace(archive)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return archive

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--destination", type=Path, default=Path("."))
    args = ap.parse_args()
    print(f"Verified ZIP: {recover(args.manifest, args.destination)}")

if __name__ == "__main__":
    main()
