import unittest

import pandas as pd

from tests.helpers import small_dataset
from retailiq import config as C, validation as val
from retailiq.cleaning import parse_dates


class TestCleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cr, cls.tr, cls.cc, cls.tc = small_dataset()

    def test_raw_data_is_actually_dirty(self):
        s = val.summarize(val.validate_customers(self.cr) + val.validate_transactions(self.tr, self.cr))
        self.assertGreater(s["n_error_checks_failed"], 5)

    def test_clean_data_passes_all_blocking_checks(self):
        s = val.summarize(val.validate_customers(self.cc) + val.validate_transactions(self.tc, self.cc))
        self.assertEqual(s["n_error_checks_failed"], 0, s)

    def test_no_duplicate_orders_or_customers(self):
        self.assertTrue(self.tc["order_id"].is_unique)
        self.assertTrue(self.cc["customer_id"].is_unique)

    def test_categories_and_countries_canonical(self):
        self.assertTrue(set(self.tc.product_category) <= set(C.CATEGORIES))
        self.assertTrue(set(self.cc.country) <= set(C.COUNTRIES))

    def test_returns_flagged_and_negative_revenue(self):
        r = self.tc[self.tc.is_return == 1]
        self.assertTrue((r.net_revenue < 0).all())
        self.assertTrue((self.tc.quantity > 0).all())

    def test_pii_email_dropped(self):
        self.assertNotIn("email", self.cc.columns)

    def test_parse_dates_handles_mixed_formats(self):
        out = parse_dates(pd.Series(["2025-03-05", "05-Mar-2025", "N/A", "2025-02-30", None]))
        self.assertEqual(out.iloc[0], out.iloc[1])
        self.assertEqual(out.isna().tolist(), [False, False, True, True, True])


class TestValidationEngine(unittest.TestCase):
    def test_check_semantics(self):
        c = val.Check("t", "x", failed=0, total=10)
        self.assertTrue(c.passed)
        self.assertEqual(val.Check("t", "y", 2, 10).pass_rate, 0.8)

    def test_detects_injected_duplicate_id(self):
        _, _, cc, tc = small_dataset()
        bad = pd.concat([tc, tc.head(3)])
        res = {c.name: c for c in val.validate_transactions(bad, cc)}
        self.assertEqual(res["order_id_unique"].failed, 3)


if __name__ == "__main__":
    unittest.main()
