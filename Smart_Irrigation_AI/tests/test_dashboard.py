"""Backend and Streamlit smoke checks. Run: python -m unittest discover -s tests"""
import unittest
from pathlib import Path

from config import CROP_PROFILES, FAULT_SCENARIOS, EPISODE_STEPS
from dashboard.engine import available_policies, simulate


class DashboardTests(unittest.TestCase):
    def test_baselines_all_crops_and_faults(self):
        for crop in CROP_PROFILES:
            for scenario in FAULT_SCENARIOS:
                s, df = simulate(crop, scenario, "mixed", "Fault-Aware Rule", 42)
                self.assertEqual(len(df), EPISODE_STEPS)
                self.assertTrue(df["sensor_reliability"].between(0,1).all())
                self.assertAlmostEqual(s["water_liters"], df["water_liters"].sum())

    def test_bundled_tomato_models(self):
        for name in ["Q-Learning (Fault-Aware)", "Q-Learning (Naive)"]:
            self.assertIn(name, available_policies("tomato"))
            _, df = simulate("tomato", "mixed", "mixed", name, 42)
            self.assertEqual(len(df), EPISODE_STEPS)
            self.assertTrue(df["action"].between(0,3).all())

    def test_streamlit_pages(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 3)
        # Select crop using underlying option value, then run.
        at.selectbox[0].set_value("wheat").run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        next(r for r in at.radio if r.label=="Navigation").set_value("Model comparison").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 2)
        next(r for r in at.radio if r.label=="Results source").set_value("Run fresh comparison").run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 2)
        next(r for r in at.radio if r.label=="Navigation").set_value("Project guide").run()
        self.assertFalse(at.exception)


if __name__=="__main__":
    unittest.main()
