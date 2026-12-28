"""tools/watch_drop_alert.py のユニットテスト（ネットワーク・LINE送信なし）。

実行: python3 tests/test_watch_drop_alert.py
"""
import contextlib
import io
import os
import sys
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import watch_drop_alert as w  # noqa: E402

D1, D2, D3 = date(2026, 3, 27), date(2026, 3, 30), date(2026, 3, 31)
ENV = {"WATCH_DROP_STOCKS": "1234:テスト商事,567A:サンプル", "LINE_USER_ID": "Utest"}


def run(prices, argv=("--date", "2026-03-31")):
    """main() を実行し (終了コード, 標準出力, once の呼び出し, warn の呼び出し) を返す。"""
    def fetch(symbol, first, last):
        if prices.get(symbol) is None:
            raise RuntimeError("株価を取得できません")
        return prices[symbol]
    out = io.StringIO()
    with mock.patch.dict(os.environ, ENV), mock.patch.object(w, "fetch_closes", fetch), \
            mock.patch.object(w.notify, "once") as once, mock.patch.object(w.notify, "warn") as warn, \
            mock.patch.object(sys, "argv", ["x", *argv]), contextlib.redirect_stdout(out):
        rc = w.main()
    return rc, out.getvalue(), once.call_args_list, warn.call_args_list


def test_parse_stocks():
    assert w.parse_stocks("1234:名前, 567a ,") == [("1234", "名前"), ("567A", "567A")]
    assert w.parse_stocks("") == []


def test_daily_moves_uses_previous_session_and_range():
    m = w.daily_moves({D1: 100.0, D2: 90.0, D3: 99.0}, D2, D2)
    assert list(m) == [D2] and abs(m[D2][1] + 0.10) < 1e-9


def test_threshold_boundary():
    rc, _, once, _ = run({"^N225": {D2: 100, D3: 98.4}, "1234.T": {D2: 100, D3: 95.0}, "567A.T": {D2: 1000, D3: 951}})
    assert rc == 0 and len(once) == 1
    key, body = once[0].args
    assert key.startswith("watch_drop_2026-03-31_")
    assert "テスト商事 1234  -5.0%" in body and "日経平均 -1.6%" in body and "サンプル" not in body


def test_no_hit_sends_nothing():
    rc, _, once, warn = run({"^N225": {D2: 100, D3: 90}, "1234.T": {D2: 100, D3: 96}, "567A.T": {D2: 100, D3: 101}})
    assert (rc, once, warn) == (0, [], [])


def test_partial_failure_still_sends_and_warns():
    rc, _, once, warn = run({"1234.T": {D2: 100, D3: 90}})
    assert rc == 1 and len(once) == 1 and len(warn) == 1
    assert "日経平均は確認できず" in once[0].args[1]


def test_public_log_and_key_have_no_stock():
    _, log, once, _ = run({"1234.T": {D2: 100, D3: 90}})
    for s in ("1234", "テスト商事", "567A", "サンプル"):
        assert s not in log and s not in once[0].args[0]


def test_catches_up_previous_session():
    with mock.patch("web.dip_buy_alert.session_date", return_value=D3):
        _, _, once, _ = run({"^N225": {D1: 100, D2: 99}, "1234.T": {D1: 100, D2: 90}, "567A.T": {D1: 1, D2: 1}}, argv=())
    assert len(once) == 1 and once[0].args[0].startswith("watch_drop_2026-03-30_")


def test_key_ignores_list_order_but_not_hit_set():
    prices = {"1234.T": {D2: 100, D3: 90}, "567A.T": {D2: 100, D3: 90}}
    key = run(prices)[2][0].args[0]
    with mock.patch.dict(ENV, {"WATCH_DROP_STOCKS": "567A:サンプル,1234:テスト商事"}):
        assert run(prices)[2][0].args[0] == key
    assert run({**prices, "567A.T": {D2: 100, D3: 100}})[2][0].args[0] != key


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
