# NLP final project — submission and discussion

**Project:** Multilingual Customer Feedback Intelligence (BeLoyal AI Insights). Standalone academic prototype; no production connection.

**Due date:** December 19, 2026 (as previously communicated). Confirm the professor's current submission instructions.

## What is ready / what must be verified

- [x] Research goal, dataset generation and preprocessing.
- [x] Character TF-IDF with logistic regression; four-class sentiment and seven multi-label aspects.
- [x] Joint XLM-R fine-tuning; held-out test and separately authored challenge evaluation, recorded in `Feedback_Intelligence_NLP_Executed.ipynb`.
- [x] Streamlit single-feedback and CSV batch demo source.
- [x] Reliable export/recovery code tested with a synthetic archive: exact reconstruction, corrupt and missing part rejection.
- [x] Reran the recovery notebook in Colab and exported the new model; the six-part archive passed full SHA-256 and ZIP verification on the student's Mac.
- [x] Native Python 3.12 model verification passed on the student's Apple Silicon Mac (probe scores matched within 0.002); the owner confirmed the Streamlit dashboard opened.
- [ ] Save the latest executed recovery notebook with outputs from Colab; include it in the submission alongside the matching archive.
- [ ] Record the actual working demo and include the video. Fill in all three student names and IDs before submission.

## Measured results (December 12 original and December 17/18 recovery run, synthetic data)

| Split | Model | Sentiment accuracy | Sentiment macro F1 | Aspect micro F1 |
|---|---|---:|---:|---:|
| Test (720) | TF-IDF + LR | 55.28% | 54.20% | 51.41% |
| Test (720) | Joint XLM-R | 82.78% | 81.92% | 64.17% |
| Challenge (30) | TF-IDF + LR | 56.67% | 56.99% | 44.00% |
| Challenge (30) | Joint XLM-R | 70.00% | 69.05% | 46.15% |

The 3,600 synthetic comments use separate lexical/template families across train (2,160), validation (720), and test (720). Code-switching and dialect are represented; results are not real-customer accuracy. Overall mixed sentiment is not per-aspect polarity.

## Recover or rerun

**If the original Colab session still has the archive:** upload/open `colab_export_recovery.py` in that session and execute it from the directory holding `NLP_Feedback_Results.zip`. It validates the ZIP and creates parts plus `manifest.json`.

**Otherwise:** open `Feedback_Intelligence_NLP_Rerun.ipynb` in Colab, switch to GPU, then run every cell top to bottom. The rerun intentionally starts from an empty output directory and does not modify the historical executed notebook. Save the notebook with its actual outputs.

1. From the Colab Files sidebar, download all numbered files and `manifest.json` in `NLP_Export_Parts` into one local directory.
2. From the repository root: `python3 recover_export.py /path/to/manifest.json --destination ~/NLP-Project`.
3. If the script identifies a damaged or missing part, download that one part again. Do not open or submit a partially recovered archive.
4. Verify/extract the reconstructed ZIP in a clean destination. Example: `unzip -t ~/NLP-Project/NLP_Feedback_Results.zip`, then unzip into `~/NLP-Project` (ensure no old model or results will be overwritten).
5. Follow the native Python 3.12 instructions in `demo/README.md` (Docker is optional). Run the verification command first. The rerun model includes saved probe scores and its own evaluation CSV; the demo explicitly labels historical results if model-associated results are unavailable.

**Verification:** The owner provided the recovery run comparison CSV, matching the historical metrics, plus the exact archive reconstruction and Mac inference pass logs. The local dashboard launch was confirmed by the owner. The executed recovery notebook and final video still need to be included in the submission.

## Final files to submit

- Executed notebook from the matching training run, with all outputs.
- Recovered verified artifact archive: dataset, challenge examples, metrics, confusion matrices, model encoder/tokenizer, classification heads and inference contract.
- Repository link/source and demo setup instructions.
- Demo video recorded from the actual loaded model, not simulated predictions.
- Names and IDs of exactly three students.

## Demo recording outline (2–3 min)

1. Explain the business problem and the three supported language styles.
2. Show the dataset and train/validation/test method, making clear it is synthetic.
3. Show the baseline comparison and XLM-R architecture, including multiclass vs. multi-label heads.
4. Run examples: Arabic mixed feedback, English negative feedback, Arabic–English code-switching. Discuss actual predictions and any mistakes.
5. Show CSV batch aggregation and corrective action suggestions. Explain that suggestions require human review.
6. End with challenge-set performance and what a real-data evaluation would require.

## Discussion division

1. Student 1 — data generation, language varieties, normalization, splits and leakage controls.
2. Student 2 — character n-grams, XLM-R tokenization and two heads, frozen layers, CE/BCE, validation model selection.
3. Student 3 — sentiment and aspect metrics, challenge set, inference demo, export and limitations.

Everyone should be able to explain the full pipeline; do not memorize scores without understanding the experiment.
