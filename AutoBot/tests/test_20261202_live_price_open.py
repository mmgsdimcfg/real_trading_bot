# -*- coding: utf-8 -*-
"""[2026-12-02] fetch_live_price at the KRX open (user request - 11/30 / 12/01 trade review): 12/01 09:00:11 000500's KRX quote was
the previous close 244,000 with accumulated volume 0 (no print yet) and a VWAP live position was stopped out at -3.56% while it
traded at 256,000. A market with no print today is passed over while another candidate is left; all without a print = the first
answer as before. No broker call."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
except Exception:  # broker SDK missing on this machine
    r003 = None

OPEN = datetime(2026, 12, 1, 9, 0, 11)


def quote(price, vol):
    return pd.DataFrame([{"stck_prpr": str(price), "acml_vol": str(vol), "stck_oprc": "0" if vol == 0 else str(price)}])


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class LivePriceAtOpen(unittest.TestCase):
    def _fetch(self, answers, now=OPEN, nxt=True):
        calls = []

        def inquire_price(env_dv, fid_cond_mrkt_div_code, fid_input_iscd):
            calls.append(fid_cond_mrkt_div_code)
            return answers.get(fid_cond_mrkt_div_code)

        with mock.patch.object(r003.dsf, "inquire_price", side_effect=inquire_price), mock.patch.object(r003, "ENABLE_LIVE_QUOTE_LOG", False), \
                mock.patch.object(r003, "is_nxt_session", return_value=False):
            price = r003.fetch_live_price("000500", now, nxt)
        return price, calls

    def test_krx_quote_before_its_first_print_is_passed_over(self):
        price, calls = self._fetch({"J": quote(244000, 0), "UN": quote(256000, 1500)})
        self.assertEqual(price, 256000)
        self.assertEqual(calls, ["J", "UN"])
        self.assertEqual(r003._LAST_QUOTE_MKT["000500"], "UN")

    def test_a_traded_krx_quote_is_used_at_once(self):
        price, calls = self._fetch({"J": quote(255500, 120), "UN": quote(256000, 1500)})
        self.assertEqual(price, 255500)
        self.assertEqual(calls, ["J"])

    def test_no_print_anywhere_keeps_the_first_answer(self):
        price, _ = self._fetch({"J": quote(244000, 0), "UN": quote(244000, 0)})
        self.assertEqual(price, 244000)
        self.assertEqual(r003._LAST_QUOTE_MKT["000500"], "J")

    def test_missing_volume_is_not_taken_as_no_print(self):
        price, calls = self._fetch({"J": pd.DataFrame([{"stck_prpr": "250000"}]), "UN": quote(256000, 1500)})
        self.assertEqual(price, 250000)
        self.assertEqual(calls, ["J"])



@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class HeldPaperQuote(unittest.TestCase):
    """[2026-12-12] (Codex review) r022 poll_held's KRX quote: None before the day's first KRX print (the previous close)"""

    def _q(self, df):
        with mock.patch.object(r003.dsf, "inquire_price", return_value=df) as m:
            px = r003._krx_live_quote_for_paper("500")
        self.assertEqual(m.call_args.kwargs["fid_cond_mrkt_div_code"], "J")
        self.assertEqual(m.call_args.kwargs["fid_input_iscd"], "000500")
        return px

    def test_no_print_yet_is_none(self):
        self.assertIsNone(self._q(quote(244000, 0)))

    def test_traded_quote_is_used(self):
        self.assertEqual(self._q(quote(255500, 120)), 255500)

    def test_prpr_only_answer_is_used_like_fetch_live_price(self):
        self.assertEqual(self._q(pd.DataFrame([{"prpr": "255000", "acml_vol": "10"}])), 255000)

    def test_zero_stck_prpr_falls_back_to_prpr(self):   # [2026-12-12 Antigravity review]
        self.assertEqual(self._q(pd.DataFrame([{"stck_prpr": "0", "prpr": "255000", "acml_vol": "10"}])), 255000)
        self.assertIsNone(self._q(pd.DataFrame([{"stck_prpr": "x", "acml_vol": "10"}])))

    def test_empty_or_error_is_none(self):
        self.assertIsNone(self._q(pd.DataFrame()))
        with mock.patch.object(r003.dsf, "inquire_price", side_effect=RuntimeError("net")):
            self.assertIsNone(r003._krx_live_quote_for_paper("000500"))


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class HeldPaperMultiQuote(unittest.TestCase):
    """[2026-12-20] (user, stop lag) r022 poll_held's multi quote: up to 30 KRX symbols in one intstock_multprice request"""

    @staticmethod
    def rows(*items):
        return pd.DataFrame([{"inter_shrn_iscd": c, "inter2_prpr": str(p), "acml_vol": str(v)} for c, p, v in items])

    def _q(self, df, codes=("500", "010060")):
        with mock.patch.object(r003.dsf, "intstock_multprice", return_value=df, create=True) as m:
            got = r003._krx_live_quotes_for_paper(list(codes))
        return got, m

    def test_one_request_with_j_market_codes(self):
        got, m = self._q(self.rows(("000500", 255500, 120), ("010060", 10300, 5)))
        self.assertEqual(got, {"000500": 255500.0, "010060": 10300.0})
        m.assert_called_once()
        kw = m.call_args.kwargs
        self.assertEqual((kw["fid_cond_mrkt_div_code_1"], kw["fid_input_iscd_1"]), ("J", "000500"))
        self.assertEqual((kw["fid_cond_mrkt_div_code_2"], kw["fid_input_iscd_2"]), ("J", "010060"))
        self.assertNotIn("fid_input_iscd_3", kw)

    def test_no_print_zero_price_and_foreign_codes_are_left_out(self):
        got, _ = self._q(self.rows(("000500", 244000, 0), ("010060", 0, 5), ("999999", 100, 5)))
        self.assertEqual(got, {})

    def test_at_most_thirty_codes(self):
        codes = [f"{i:06d}" for i in range(1, 36)]
        _, m = self._q(self.rows(("000001", 1000, 1)), codes)
        self.assertIn("fid_input_iscd_30", m.call_args.kwargs)
        self.assertNotIn("fid_input_iscd_31", m.call_args.kwargs)

    def test_empty_or_error_is_none(self):
        self.assertIsNone(self._q(pd.DataFrame())[0])
        with mock.patch.object(r003.dsf, "intstock_multprice", side_effect=RuntimeError("net"), create=True):
            self.assertIsNone(r003._krx_live_quotes_for_paper(["000500"]))
        self.assertIsNone(self._q(self.rows(("000500", 1, 1)), ())[0])


if __name__ == "__main__":
    unittest.main()
