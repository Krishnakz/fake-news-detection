# Fake News Detection — NLP + AI Explanation

A Flask web application combining a supervised text classifier with an optional Gemini-generated explanation. It is designed as an educational misinformation-awareness prototype, not as a fact-checking authority.

## Architecture
`News text → TF-IDF (5,000 features) → logistic regression → prediction + maximum class probability → optional Gemini explanation → web UI`

The classifier and vectorizer are loaded using joblib; the backend prompts Gemini 2.5 Flash-Lite for a reason, indicators and summary in JSON format. Explanation errors are handled separately from the classifier.

## Dataset and methodology
The training data is included in [dataset/](https://github.com/Krishnakz/fake-news-detection/tree/main/dataset) (`Fake.csv`, `True.csv`). The preprocessing implementation is in `utils/`. `train_model.py` performs an 80/20 train/test split with random_state 42, fits a TF-IDF vectorizer on the training split only, trains LogisticRegression(max_iter=1000), and prints accuracy plus a classification report (precision, recall, F1 and support). It exports the two learned artifacts under `model/`.

## Local setup
1. Install Python 3.11 and clone the repository.
2. Create and activate a virtual environment: `python -m venv .venv`. On Windows PowerShell use `.\.venv\Scripts\Activate.ps1`.
3. Run `pip install -r requirements.txt`.
4. Optional: create a local `.env` with `GEMINI_API_KEY=your_own_key`. The classifier can run without this key; explanations require it. Keep the key private.
5. To reproduce the baseline, run `python train_model.py` from the repo root. This creates the classifier/vectorizer and reports holdout metrics. Existing saved model artifacts can also be used if compatible.
6. Run `python app.py`; open http://localhost:5000/ and submit an example news passage.

The repository includes a Procfile for a Gunicorn-based deployment. No independently measured evaluation values are claimed here; re-run training to obtain metrics for the checked-in data.

## Responsible interpretation
The confidence displayed is the trained model's maximum class probability, not verified factual truth or calibrated certainty. The system evaluates textual patterns; it does not independently verify claims against primary sources. Dataset provenance, cross-source generalization, leakage controls and calibration require further investigation. AI explanations are generated, not evidence. Do not use the output as the only basis for consequential decisions.

## Verified functional tests
Run `python -m unittest test_portfolio -v`. Five tests passed in a local Python environment on 2026-12-26: TF-IDF/classifier artifact round-trip using a tiny fictional fixture, missing/oversized input rejection, keyless ML-only prediction, and mocked structured AI explanation. The synthetic fixture validates integration only; it is not a misinformation dataset, calibration test, or production accuracy benchmark. The actual training dataset and train/test methodology are linked above. No credentials or network requests are required by these tests.
