import ast, json, tempfile, zipfile
from pathlib import Path
from recover_export import recover, sha256

module=ast.parse(Path("colab_export_recovery.py").read_text())
definitions=[n for n in module.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
scope={}
exec(compile(ast.Module(body=definitions,type_ignores=[]),"<export>", "exec"),scope)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); archive=root/"NLP_Feedback_Results.zip"
    with zipfile.ZipFile(archive,"w") as z:
        for n in ("model/contract.json","model/heads.pt","model/encoder/config.json",
                  "model/encoder/model.safetensors","model/tokenizer/tokenizer_config.json",
                  "dataset.csv","model_comparison.csv"):
            z.writestr(n,"DUMMY FOR EXPORT TEST ONLY")
    meta=scope["split_verified_archive"](archive,root/"parts",100)
    manifest=root/"parts"/"manifest.json"
    recovered=recover(manifest,root/"restored")
    assert recovered.read_bytes()==archive.read_bytes()
    print("PASS: reassemble exact bytes and ZIP CRC")
    target=root/"parts"/meta["parts"][0]["name"]
    data=target.read_bytes()
    target.write_bytes(bytes([data[0]^1])+data[1:])
    try:
        recover(manifest,root/"tampered")
        raise AssertionError("Tampering was accepted")
    except ValueError as e:
        assert "SHA-256 mismatch" in str(e)
        assert not list((root/"tampered").glob("*.partial"))
        print("PASS: tampered download rejected and partial output removed")
    target.unlink()
    try:
        recover(manifest,root/"missing")
        raise AssertionError("Missing part was accepted")
    except FileNotFoundError:
        print("PASS: missing download rejected")
