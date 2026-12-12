# Local interactive demo

The demo loads your actual exported encoder, tokenizer, heads and contract. It does not retrain or download a substitute model. First verify the extracted model integrity against Colab. Default model folder: ~/NLP-Project/model.

From the repository root on macOS, using Python 3.11 or 3.12:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r demo/requirements.txt
    python demo/verify.py
    python -m streamlit run demo/app.py

Open http://localhost:8501 (or the address printed by Streamlit). Use port 8502 if the Big Data demo is already using 8501:

    python -m streamlit run demo/app.py --server.port 8502

Set NLP_MODEL_DIR if your artifact is elsewhere. The local model weights are not committed. The demo supports single comments, small CSV batches, corrective action suggestions, and measured evaluation results. No production access or external inference API. Runtime verification on the student's Mac remains pending.
