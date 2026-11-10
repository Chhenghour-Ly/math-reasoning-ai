"""Lightweight Streamlit interaction checks using actual frozen checkpoints."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


APP = Path(__file__).with_name("math_ai_lab.py")


class MathAILabTests(unittest.TestCase):
    def open_section(self, name):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        app.sidebar.radio[0].set_value(name).run()
        self.assertFalse(app.exception)
        return app

    def test_neuron_live_inputs_and_activation(self):
        app = self.open_section("Neuron Explorer")
        self.assertEqual([m.value for m in app.metric], ["7", "7"])
        app.number_input[0].set_value(-3.0)
        app.selectbox[0].set_value("relu").run()
        self.assertEqual([m.value for m in app.metric], ["-5", "0"])
        self.assertFalse(app.exception)

    def test_v1_prediction_and_zero_coefficient(self):
        app = self.open_section("V1 Neural AI")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "5")
        self.assertGreaterEqual(float(app.metric[2].value), 0)
        app.text_input[0].set_value("0x+1=2")
        app.button[0].click().run()
        self.assertTrue(app.info)
        self.assertFalse(app.metric)

    def test_v2_verified_completion_and_honest_failure(self):
        app = self.open_section("V2 Reasoning AI")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.success)
        app.text_input[0].set_value("-6x+3=-84/5")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("premature_stop" in e.value for e in app.error))
        self.assertFalse(app.success)

    def test_hybrid_matched_budget_success_and_failure(self):
        app = self.open_section("V3 Hybrid AI")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.success), 2)
        app.slider[0].set_value(1)
        app.button[0].click().run()
        self.assertEqual(len(app.error), 2)
        self.assertFalse(app.success)

    def test_invalid_equations_are_safe(self):
        app = self.open_section("V1 Neural AI")
        for text in ("__import__('os')", "1/0x=2", "1000001x=2"):
            app.text_input[0].set_value(text)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            self.assertFalse(app.metric)


if __name__ == "__main__":
    unittest.main()
