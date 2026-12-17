# Run after training/export. If recovering the original archive from a live Colab
# session, this cell also works by itself: it uses an existing verified ZIP.
from pathlib import Path
import hashlib, json, shutil, zipfile

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def split_verified_archive(archive, part_dir, part_bytes=128*1024*1024):
    archive=Path(archive); part_dir=Path(part_dir)
    if part_dir.exists() and any(part_dir.iterdir()):
        raise FileExistsError(f"Move or rename {part_dir} before exporting again")
    part_dir.mkdir(exist_ok=True)
    parts=[]
    with archive.open("rb") as fh:
        i=1
        while True:
            block=fh.read(part_bytes)
            if not block: break
            p=part_dir/f"{archive.name}.part{i:03d}"
            p.write_bytes(block)
            parts.append({"name":p.name,"bytes":p.stat().st_size,"sha256":sha256(p)})
            i+=1
    if not parts: raise ValueError("Empty archive")
    manifest={"schema":1,"archive":archive.name,"bytes":archive.stat().st_size,
              "sha256":sha256(archive),"parts":parts}
    path=part_dir/"manifest.json"
    path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

archive=Path("NLP_Feedback_Results.zip")
if not archive.exists():
    if "OUT" not in globals():
        raise FileNotFoundError("No existing archive. Run the training and model export cells first.")
    (OUT/"best_trainable.pt").unlink(missing_ok=True)
    import importlib.metadata as metadata
    (OUT/"runtime_versions.json").write_text(json.dumps({
        pkg: metadata.version(pkg) for pkg in ("torch","transformers","sentencepiece","scikit-learn","numpy","pandas")
    },indent=2))
    archive=Path(shutil.make_archive(str(archive.with_suffix("")),"zip",OUT))
elif "OUT" in globals() and OUT.name=="feedback_artifacts_rerun":
    raise FileExistsError("An archive from another run already exists. Rename it before exporting this rerun.")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None, "Archive failed internal ZIP verification"
manifest=split_verified_archive(archive,Path("NLP_Export_Parts"))
print("Original archive SHA-256:",manifest["sha256"])
print("Verified parts:",len(manifest["parts"]))
print("Download manifest.json and each part from NLP_Export_Parts in the Colab Files sidebar.")
print("Keep all parts in one folder. Run recover_export.py manifest.json to verify and reassemble.")
