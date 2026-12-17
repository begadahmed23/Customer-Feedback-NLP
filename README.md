# Multilingual Customer Feedback Intelligence

Standalone NLP university project for BeLoyal-style feedback. Classifies Egyptian Arabic, English and code-switched comments into four sentiment labels and seven multi-label business aspects. Uses a jointly fine-tuned XLM-RoBERTa model and a character TF-IDF/logistic-regression baseline, without an external inference API or production customer data.

## Results

| Evaluation split | Model | Sentiment accuracy | Macro sentiment F1 | Micro aspect F1 |
|---|---|---:|---:|---:|
| Test (720) | TF-IDF + logistic regression | 55.28% | 54.20% | 51.41% |
| Test (720) | Joint XLM-R | 82.78% | 81.92% | 64.17% |
| Authored challenge (30) | TF-IDF + logistic regression | 56.67% | 56.99% | 44.00% |
| Authored challenge (30) | Joint XLM-R | 70.00% | 69.05% | 46.15% |

The original December 12 Colab outputs are preserved in `Feedback_Intelligence_NLP_Executed.ipynb`. The December 17/18 recovery run reproduced the reported metrics (matching the model comparison CSV). These results are from synthetic comments, not independently annotated real-customer data.

## Reproduce the training

1. Open [the recovery notebook](Feedback_Intelligence_NLP_Rerun.ipynb) in Google Colab and choose a GPU runtime.
2. Run all cells in a fresh runtime. The notebook generates the dataset, trains the baseline and transformer, evaluates the held-out splits, exports the encoder/tokenizer/heads, and verifies the reloaded model.
3. Download the executed notebook and every numbered part and the manifest from `NLP_Export_Parts`.
4. Keep the parts together and run `python3 recover_export.py /path/to/manifest.json`. The script rejects missing/corrupt parts, verifies the full SHA-256 and ZIP CRC, and checks required files.
5. Extract the verified ZIP in a clean folder and follow [demo setup instructions](demo/README.md).

The model weights and large export files are intentionally not committed. Rerun the notebook to generate your own artifact, or use the separately supplied verified archive.

## Local interactive demo

See [demo/README.md](demo/README.md) for Python 3.12 setup and the optional Docker method. The dashboard provides multilingual single-comment analysis, CSV batch analysis, sentiment and aspect scores, corrective action suggestions, and evaluation for the loaded model.

The project owner's Apple Silicon MacBook was used to reconstruct the recovery archive and run native Python 3.12 verification. Reported checks: the model loaded, all smoke predictions were valid, local scores matched the saved Colab probes within 0.002, and the Streamlit dashboard opened successfully. These checks establish reproducible inference; they do not imply every prediction is correct.

## Data and methodology

- 3,600 unique synthetic comments: 2,160 training, 720 validation and 720 test, with separate wording families.
- 30 separately authored synthetic challenge comments.
- Conservative Unicode/whitespace normalization; character n-grams for the baseline and multilingual subword tokenization for XLM-R.
- Four sentiment labels: negative, neutral, positive and mixed.
- Seven multi-label aspects: product_quality, staff_service, waiting_time, pricing, cleanliness, loyalty_rewards and ambience.
- Cross-entropy and binary cross-entropy train the two classification heads; checkpoint selection and aspect threshold use validation only.
- Business type is metadata only, not a model feature. Mixed sentiment does not identify the polarity of individual aspects.

## Limitations

Synthetic wording is limited, especially slang, implicit complaints, spelling variation and sarcasm. The challenge set is authored, not independently validated. For real deployment, use consented, anonymized feedback, independent annotation and evaluation on held-out businesses. Corrective actions are human-review suggestions only. No automatic customer outreach.

## Project submission

See [SUBMISSION.md](SUBMISSION.md) for the submission checklist and discussion outline.

Pretrained model: https://huggingface.co/FacebookAI/xlm-roberta-base
