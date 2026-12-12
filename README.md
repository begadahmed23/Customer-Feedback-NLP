# Multilingual Customer Feedback Intelligence

Standalone NLP university project. Classify Egyptian Arabic, English and mixed-language loyalty feedback into four sentiments and seven multi-label business aspects. No BeLoyal production integration or customer data.

## Run
Open `Feedback_Intelligence_NLP.ipynb` in Google Colab, choose a T4 GPU runtime, and run the cells from top to bottom. The notebook generates the dataset, trains TF-IDF + logistic regression, fine-tunes XLM-RoBERTa with two classification heads, evaluates, exports the model and verifies reload. It creates `NLP_Feedback_Results.zip` in the Colab working directory. Download it before the session ends.

## Included and verified locally
- 3,600 unique synthetic comments, split into 2,160 training, 720 validation, and 720 test examples with separate wording families.
- 30 separately authored synthetic challenge examples, not real customer records.
- Baseline metrics measured locally; see `feedback_artifacts/baseline_metrics.csv`.
- Notebook structure and Python syntax validated. Transformer training, GPU evaluation and final model export have not been executed locally (the pretrained model and compatible runtime need to be downloaded in Colab).

## Data contract
`text` maps to `CustomerFeedback.comment`. Labels: negative, neutral, positive, mixed. Multi-label aspects: product_quality, staff_service, waiting_time, pricing, cleanliness, loyalty_rewards, ambience. Business type is metadata only, not used for prediction. The synthetic sector metadata is randomly assigned, not evidence of sector-specific performance. Mixed sentiment does not identify the polarity of individual aspects.

## Research limitations
Synthetic wording is limited, especially slang, spelling variation, sarcasm and implicit complaints. For a stronger final submission, collect consented and anonymized real comments, double-annotate them independently, adjudicate differences and report a held-out evaluation on real businesses. Never imply synthetic metrics are real-world accuracy. The challenge set is authored, not independently verified. Corrective actions are human-review suggestions rather than automated outreach.

## Team division (three students)
1. Data collection, annotation, preprocessing and exploratory analysis.
2. Baseline and multilingual transformer architecture/training.
3. Evaluation, error analysis, inference demonstration and documentation.
All three should understand the complete pipeline and contribute to the final evaluation.

Model reference: https://huggingface.co/FacebookAI/xlm-roberta-base

## Completed Colab evaluation
The executed notebook reports test sentiment accuracy 82.78% (baseline 55.28%), macro F1 81.92%, and aspect micro F1 64.17%. On the 30-example challenge set, sentiment accuracy is 70% and aspect micro F1 46.15%. The exported model reload check passed in Colab. Metrics are transcribed from the executed notebook output (rounded as displayed where applicable). The initial dependency install failed on sentencepiece, but the preinstalled Colab environment allowed training and export to finish.

## Interactive demo
See [local demo instructions](demo/README.md). The model archive is intentionally not in GitHub; verify the local artifact before running. The app uses the original trained two-head transformer, no API and no fallback predictions. Mac runtime verification is pending.
