FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
WORKDIR /app
RUN python -m pip install --no-cache-dir --upgrade pip && python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
COPY demo/requirements.txt /app/demo/requirements.txt
RUN python -m pip install --no-cache-dir -r demo/requirements.txt "transformers==5.24.1" && python -m pip check && python -c "import torch; from transformers import AutoModel, AutoTokenizer; import streamlit; print('Imports OK:', torch.__version__)"
COPY demo/*.py /app/demo/
COPY feedback_artifacts/model_comparison.csv /app/feedback_artifacts/model_comparison.csv
CMD ["python","-m","streamlit","run","demo/app.py","--server.address=0.0.0.0","--server.port=8502","--server.headless=true","--browser.gatherUsageStats=false"]
