import os
import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# All examples are fictional. Train a tiny fixture classifier solely to verify
# vectorization/loading/prediction plumbing, NOT to benchmark misinformation detection.
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.original_cwd = os.getcwd()
        root = Path(cls.temp.name)
        (root / "model").mkdir()
        text = ["blue token river", "blue token meadow", "red token mountain", "red token hill"]
        labels = [1, 1, 0, 0]
        vectorizer = TfidfVectorizer()
        model = LogisticRegression().fit(vectorizer.fit_transform(text), labels)
        joblib.dump(model, root / "model" / "fake_news_model.pkl")
        joblib.dump(vectorizer, root / "model" / "tfidf_vectorizer.pkl")
        os.chdir(root)
        try:
            with patch("dotenv.load_dotenv"), patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                import app
                import predict
                cls.project, cls.predict = app, predict
        finally:
            os.chdir(cls.original_cwd)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.web = self.project.app.test_client()

    def test_model_artifact_round_trip(self):
        for phrase in ("blue token river", "red token hill"):
            label, confidence = self.predict.predict_news(phrase)
            self.assertIn(label, ("Real News ✅", "Fake News ❌"))
            self.assertGreaterEqual(confidence, 0)
            self.assertLessEqual(confidence, 100)

    def test_missing_input_rejected(self):
        with patch.object(self.project, "render_template", return_value="rendered"):
            self.assertEqual(self.web.post("/predict", data={}).status_code, 400)

    def test_oversized_input_rejected(self):
        with patch.object(self.project, "render_template", return_value="rendered"):
            self.assertEqual(self.web.post("/predict", data={"news": "x" * 20001}).status_code, 400)

    def test_keyless_model_prediction_survives(self):
        with patch.object(self.project, "render_template", return_value="rendered") as render:
            response = self.web.post("/predict", data={"news": "blue token river"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("prediction", render.call_args.kwargs)
            self.assertIn("unavailable", render.call_args.kwargs["ai_data"]["indicators"][0])

    def test_mocked_ai_response(self):
        response = SimpleNamespace(text=json.dumps({"reason": "Example explanation", "indicators": [], "summary": "Synthetic summary"}))
        fake = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: response))
        with patch.object(self.project, "client", fake), patch.object(self.project, "render_template", return_value="rendered") as render:
            self.assertEqual(self.web.post("/predict", data={"news": "red token hill"}).status_code, 200)
            self.assertEqual(render.call_args.kwargs["ai_data"]["summary"], "Synthetic summary")

if __name__ == "__main__":
    unittest.main()
