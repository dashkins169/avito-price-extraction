import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import score
from candidates import base_candidates, candidates
from spans import spans_v2


class CoreTests(unittest.TestCase):
    def test_exact_price(self):
        for text, expected in [
            ("За 12,5к заберу?", "12,5к"),
            ("Ну максимум 13 тысяч.", "13 тысяч"),
            ("До 10–12 тысяч", "12 тысяч"),
            ("За 1 500 ₽ согласна", "1 500 ₽"),
        ]:
            with self.subTest(text=text):
                self.assertIn(expected, [text[a:b] for a, b in spans_v2(text)])

    def test_buyer_only(self):
        df = pd.DataFrame([{
            "chat_id": "007", "vertical": "Goods",
            "payload": '[{"side":true,"text":"Отдам за 14000"},'
                       '{"side":false,"text":"У меня 12 тысяч"}]',
            "target": "12 тысяч",
        }])
        q = base_candidates(df)[0]["prices"]
        self.assertIn("12 тысяч", q)
        self.assertNotIn("14000", q)
        c = candidates(df)
        self.assertEqual(set(c.loc[c.y == 1, "price"]), {"12 тысяч"})

    def test_exact_f1(self):
        df = pd.DataFrame({"vertical": ["Goods"] * 5,
                           "target": ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"]})
        pred = ["13 тысяч", "1 лям", "8к", "NONE", "NONE"]
        self.assertAlmostEqual(score(df, pred)["Goods"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
