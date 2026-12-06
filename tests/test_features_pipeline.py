import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tests.helpers import small_dataset
from retailiq import config as C, features as F, train as T
from retailiq.preprocessing import build_preprocessor
from retailiq.tracking import ExperimentTracker, dataframe_fingerprint


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.cc, cls.tc = small_dataset()
        cls.f = F.build_features(cls.tc, cls.cc)

    def test_one_row_per_customer(self):
        self.assertTrue(self.f["customer_id"].is_unique)

    def test_schema(self):
        self.assertTrue(set(C.FEATURE_COLS + [C.TARGET]) <= set(self.f.columns))

    def test_no_leakage_all_features_before_cutoff(self):
        self.assertTrue((self.f["last_order"] <= pd.Timestamp(C.CUTOFF)).all())
        self.assertTrue((self.f["recency_days"] >= 0).all())

    def test_label_matches_future_purchases(self):
        cut = pd.Timestamp(C.CUTOFF)
        fut = self.tc[(self.tc.order_date > cut) & (self.tc.order_date <= cut + pd.Timedelta(days=C.HORIZON_DAYS)) & (self.tc.is_return == 0)]
        active = set(fut.customer_id)
        expected = (~self.f.customer_id.isin(active)).astype(int)
        self.assertTrue((expected.values == self.f[C.TARGET].values).all())

    def test_changing_future_data_does_not_change_features(self):
        cut = pd.Timestamp(C.CUTOFF)
        tampered = self.tc.copy()
        tampered.loc[tampered.order_date > cut, "net_revenue"] *= 100
        f2 = F.build_features(tampered, self.cc)
        cols = C.SKEWED + C.NUMERIC
        pd.testing.assert_frame_equal(self.f[cols].fillna(-1), f2[cols].fillna(-1))

    def test_churn_rate_plausible(self):
        self.assertTrue(0.05 < self.f[C.TARGET].mean() < 0.6)

    def test_rfm_segments_cover_everyone(self):
        seg = F.rfm_segments(self.f)
        self.assertEqual(len(seg), len(self.f))
        self.assertTrue(set(seg) <= {"Champions", "Promising", "At Risk", "Hibernating"})


class TestPreprocessingAndTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cc, tc = small_dataset()
        cls.f = F.build_features(tc, cc)

    def test_preprocessor_output_is_finite(self):
        X = build_preprocessor().fit_transform(self.f[C.FEATURE_COLS])
        self.assertEqual(X.shape[0], len(self.f))
        self.assertTrue(np.isfinite(X).all())

    def test_preprocessor_handles_unseen_category_and_nan(self):
        prep = build_preprocessor().fit(self.f[C.FEATURE_COLS])
        row = self.f[C.FEATURE_COLS].head(2).copy()
        row.loc[row.index[0], "country"] = "Atlantis"
        row.loc[row.index[1], "age"] = np.nan
        self.assertTrue(np.isfinite(prep.transform(row)).all())

    def test_training_beats_baseline_and_exports_model(self):
        tmp = Path(tempfile.mkdtemp())
        res = T.run_experiments(self.f, ExperimentTracker(directory=tmp), models_dir=tmp)
        self.assertGreater(res["results"][res["best"]]["roc_auc"], 0.7)
        self.assertEqual(res["results"]["baseline_prior"]["roc_auc"], 0.5)
        model = joblib.load(tmp / "best_model.joblib")
        proba = model.predict_proba(self.f[C.FEATURE_COLS].head(5))[:, 1]
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())
        self.assertTrue((tmp / "model_card.json").exists())


class TestTracking(unittest.TestCase):
    def test_log_and_read_back(self):
        tr = ExperimentTracker(directory=tempfile.mkdtemp())
        tr.log_run("a", {"x": 1}, {"cv_roc_auc": 0.7})
        tr.log_run("b", {"x": 2}, {"cv_roc_auc": 0.9})
        self.assertEqual(len(tr.runs()), 2)
        self.assertEqual(tr.best()["name"], "b")
        self.assertTrue(tr.csv.exists())

    def test_fingerprint_changes_with_data(self):
        a = pd.DataFrame({"x": [1, 2, 3]})
        b = pd.DataFrame({"x": [1, 2, 4]})
        self.assertNotEqual(dataframe_fingerprint(a), dataframe_fingerprint(b))
        self.assertEqual(dataframe_fingerprint(a), dataframe_fingerprint(a.copy()))


if __name__ == "__main__":
    unittest.main()
