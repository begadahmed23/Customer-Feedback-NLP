# Local interactive demo

The demo loads your actual exported encoder, tokenizer, heads and contract. It does not retrain or download a substitute model. First verify the extracted model integrity against Colab. Default model folder: ~/NLP-Project/model.

From the repository root on macOS, using Python 3.11 or 3.12:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r demo/requirements.txt "transformers==4.53.3" "sentencepiece>=0.2.1,<0.3"
    python demo/verify.py
    python -m streamlit run demo/app.py

Open http://localhost:8501 (or the address printed by Streamlit). Use port 8502 if the Big Data demo is already using 8501:

    python -m streamlit run demo/app.py --server.port 8502

Set and export NLP_MODEL_DIR to the absolute path of the extracted `model` directory before running verification or starting Streamlit if your artifact is elsewhere (for example, `export NLP_MODEL_DIR="$HOME/Desktop/NLP_FINAL_PROJECT/artifacts/model"`). The local model weights are not committed. The demo supports single comments, small CSV batches, corrective action suggestions, and measured evaluation results. No production access or external inference API. The project owner confirmed native Python 3.12 verification and dashboard launch on Apple Silicon. Local scores matched exported Colab probe scores within 0.002.

## Docker alternative (recommended if macOS pip cannot install PyTorch)
Start Docker Desktop. From the repository root:

    docker compose build
    docker compose run --rm demo python demo/verify.py
    docker compose up -d

Open http://localhost:8502. The image uses Python 3.11 and PyTorch 2.8 CPU Linux wheels; the existing model folder is mounted read-only. On Apple Silicon, Docker normally selects ARM64 Linux; on Intel it selects x86-64 Linux. This avoids macOS wheel compatibility issues, but uses CPU rather than the Mac GPU. The image build checks imports; actual inference must be verified against your model. Do not ignore archive integrity failures: even successful inference does not establish byte-for-byte equality with the original export. No changes to the Big Data Compose project.
