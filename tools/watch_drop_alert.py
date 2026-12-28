"""
tools/watch_drop_alert.py

オーナーが指定した銘柄が1日で-5%以下になったらLINEで知らせる。
押し目買い候補（web/dip_buy_alert.py）とは別で、日経平均・PBR等の条件は付けない
（日経平均の騰落率は参考として添えるだけ）。

対象銘柄: 環境変数 WATCH_DROP_STOCKS（GitHub Secret）に "コード:名前" をカンマ区切りで並べる。
          リポジトリとActionsのログが公開のため、銘柄はコード・ログ・重複防止キーに残さない。

直近の営業日もさかのぼって判定する（日本時間0時を越えた便ではYahooが当日の日足を返さないため、
次の便で拾う）。送信済みの日は notify.once が二度送らない。

実行: python tools/watch_drop_alert.py [--date YYYY-MM-DD] [--dry-run]
"""
import argparse
import hashlib
import hmac
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import notify  # noqa: E402

DROP = -0.05
LOOKBACK_DAYS = 5  # 判定日からさかのぼる暦日数（当日を含まない）
RETRIES = 3
JST = timezone(timedelta(hours=9))


def parse_stocks(raw: str) -> list[tuple[str, str]]:
    """"1234:名前,567A" → [("1234","名前"), ("567A","567A")]"""
    out = []
    for item in (raw or "").split(","):
        code, _, name = item.strip().partition(":")
        code = code.strip().upper()
        if code:
            out.append((code, name.strip() or code))
    return out


def daily_moves(closes: dict[date, float], first: date, last: date) -> dict[date, tuple[float, float]]:
    """first〜last の各営業日の {日付: (終値, 前営業日比)}。"""
    days = sorted(closes)
    return {d: (closes[d], closes[d] / closes[p] - 1)
            for p, d in zip(days, days[1:]) if first <= d <= last and closes[p]}


def dedupe_key(day: date, codes: list[str]) -> str:
    """該当銘柄の組で決まるキー（一覧の並び順に依存しない）。キーは公開ログに出るうえ、
    ただのハッシュは全銘柄の総当たりで戻せるので、非公開の LINE_USER_ID を鍵にする。"""
    secret = os.getenv("LINE_USER_ID", "").encode()
    digest = hmac.new(secret, ",".join(sorted(codes)).encode(), hashlib.sha256).hexdigest()
    return f"watch_drop_{day}_{digest[:12]}"


def build_message(day: date, hits: list[tuple[str, str, float, float]], nk_ret: "float | None") -> str:
    week = "月火水木金土日"[day.weekday()]
    nk = f"日経平均 {nk_ret * 100:+.1f}%" if nk_ret is not None else "日経平均は確認できず"
    lines = [f"📉 1日で-5%以下の下落 {day.month}/{day.day}（{week}）", nk, ""]
    lines += [f"・{name} {code}  {ret * 100:+.1f}%（終値{close:,.1f}円）" for code, name, close, ret in hits]
    return "\n".join(lines)


def fetch_closes(symbol: str, first: date, last: date) -> dict[date, float]:
    """分割調整済みの終値。取れなければ例外（メッセージに銘柄を含めない）。"""
    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # 公開ログに銘柄コードを出さない
    for i in range(RETRIES):
        try:
            h = yf.Ticker(symbol).history(start=(first - timedelta(days=20)).isoformat(),
                                          end=(last + timedelta(days=1)).isoformat(), auto_adjust=False)
            closes = {t.date(): float(c) for t, c in h["Close"].dropna().items()}
            if len(closes) >= 2:
                return closes
        except Exception:
            pass
        if i < RETRIES - 1:
            time.sleep(10)
    raise RuntimeError("株価を取得できません")


def main() -> int:
    from web.dip_buy_alert import session_date

    p = argparse.ArgumentParser()
    p.add_argument("--date", help="判定日。指定するとその日だけを判定する")
    p.add_argument("--dry-run", action="store_true", help="LINEに送らず本文を表示する")
    args = p.parse_args()

    stocks = parse_stocks(os.getenv("WATCH_DROP_STOCKS", ""))
    if not stocks:
        print("[watch_drop] WATCH_DROP_STOCKS 未設定のためスキップ")
        return 0
    last = date.fromisoformat(args.date) if args.date else session_date(datetime.now(JST))
    first = last if args.date else last - timedelta(days=LOOKBACK_DAYS)

    try:
        nk = daily_moves(fetch_closes("^N225", first, last), first, last)
    except RuntimeError:
        nk = {}
    hits: dict[date, list] = {}
    failed = []
    for code, name in stocks:
        try:
            moves = daily_moves(fetch_closes(f"{code}.T", first, last), first, last)
        except RuntimeError:
            failed.append(name)
            continue
        for d, (close, ret) in moves.items():
            if ret <= DROP:
                hits.setdefault(d, []).append((code, name, close, ret))
    print(f"[watch_drop] {first}〜{last} 対象{len(stocks)}銘柄 / -5%以下 {sum(map(len, hits.values()))}件 / 取得失敗{len(failed)}")

    for d in sorted(hits):
        body = build_message(d, hits[d], nk[d][1] if d in nk else None)
        if args.dry_run:
            print(body)
        else:
            # 後の便で該当が増えたらキーが変わり、その日の分を送り直す
            notify.once(dedupe_key(d, [h[0] for h in hits[d]]), body)
    if failed:
        if not args.dry_run:
            notify.warn("指定銘柄の下落通知", "株価を取得できず判定できませんでした",
                        detail="、".join(failed), dedupe_key=f"watch_drop_error_{last}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
