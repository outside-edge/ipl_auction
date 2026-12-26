import unittest

import numpy as np
import pandas as pd

from scripts import study


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = study.load()
        cls.results = study.tables(cls.t)

    def test_historical_reconciliation(self):
        old = self.results["historical"]
        self.assertEqual(len(old), 1242)
        self.assertEqual(old.year.max(), 2023)
        self.assertEqual((old.downside > 0).sum(), 705)
        rate = sum(old.price) / sum(max(0, s) for s in old.score)
        self.assertAlmostEqual(rate, 1.2989450959126956)
        loss = sum(
            min(r.price, max(0, r.prediction - r.score) * rate)
            for r in old.itertuples()
        )
        self.assertAlmostEqual(loss, 1763.384010922568)
        self.assertAlmostEqual(old.downside.sum(), loss)

    def test_sale_coverage(self):
        c = self.results["coverage"].set_index("year")
        self.assertEqual(c.loc[2024, "acquisition_rows"], 0)
        self.assertEqual(c.loc[2025, "saved_forecasts"], 44)
        self.assertEqual(c.loc[2025, "saved_observed"], 0)
        self.assertEqual(c.loc[2025, "acquisition_rows"], 46)
        self.assertEqual(c.loc[2025, "sold"], 0)
        self.assertEqual(c.loc[2012:2023, "sold"].sum(), 1067)
        f = self.results["forecasts"]
        self.assertTrue((f.training_end < f.year).all())
        self.assertEqual(len(f), 436)
        self.assertFalse(f.duplicated(["year", "player"]).any())
        self.assertEqual(len(f) + len(self.results["unscored"]), 1067)
        np.testing.assert_allclose(f.net, f.upside - f.downside)
        self.assertTrue((f.net.abs() <= f.price).all())

    def test_symmetric_cap(self):
        d = pd.DataFrame(
            {
                "year": [2020] * 3,
                "price": [1, 1, 2],
                "prediction": [1, 1, 1],
                "score": [-2, 4, 1],
            }
        )
        r = study.surprises(d)
        self.assertEqual(r.net.tolist(), [-1, 1, 0])
        self.assertEqual(r.downside.sum(), r.upside.sum())
        self.assertGreater(r.downside.sum(), 0)
        with self.assertRaises(ValueError):
            study.surprises(d.assign(score=0))

    def test_extremes_reach_selection_bounds(self):
        d = pd.concat([self.results["forecasts"], self.results["unscored"]])
        bounds = study.loss_bounds(d).set_index("benchmark")
        for key in bounds.index:
            for endpoint, fill in [("low", key), ("high", "prediction")]:
                y = d.score.fillna(d[fill])
                gap = (y - d[key]).abs() - (y - d.prediction).abs()
                self.assertAlmostEqual(gap.mean(), bounds.loc[key, endpoint])

    def test_future_scores_do_not_change_prior_forecast(self):
        p = study.performance(self.t["balls"], self.t["constants"])
        p.loc[p.year >= 2016, "score"] += 1234
        panel = study.sales_panel(self.t["sales"], self.t["aliases"], p)
        changed = study.forecast(panel, p, stop=2016)
        original = self.results["forecasts"].query("year <= 2016")
        np.testing.assert_allclose(changed.prediction, original.prediction)
        self.assertGreater(changed.score.max(), 1000)

    def test_ambiguous_and_wrong_team(self):
        ledger = self.results["linkage"]
        bad = ledger[ledger.status_check.isin(["team_mismatch", "ambiguous_alias"])]
        self.assertGreater(len(bad), 0)
        self.assertTrue(bad.merge(self.results["forecasts"], on=study.KEY).empty)
        with self.assertRaises(ValueError):
            study.sales_panel(
                pd.concat([self.t["sales"]] * 2), self.t["aliases"], pd.DataFrame()
            )

    def test_dismissal_and_wides(self):
        balls = pd.DataFrame(
            {
                "Date": ["2020-02-01"] * 62,
                "Innings": 1,
                "Bat First": "Delhi Capitals",
                "Bat Second": "Mumbai Indians",
                "Batter": "A",
                "Bowler": "B",
                "Batter Runs": 1,
                "Bowler Runs Conceded": 1,
                "Extra Type": ["['wides']"] + ["[]"] * 61,
                "Valid Ball": [0] + [1] * 61,
                "Player Out": ["C", "A"] + [None] * 60,
                "Method": ["run out", "caught"] + [None] * 60,
            }
        )
        constants = pd.DataFrame(
            {"year": [2020], "runs_per_win": [10], "runs_per_wicket": [6]}
        )
        s = study.performance(balls, constants).set_index("player").score
        self.assertAlmostEqual(s["C"], -0.6)
        self.assertAlmostEqual(s["A"], -0.6)
        self.assertAlmostEqual(s["B"], 0.6)
