# -*- coding: utf-8 -*-
"""[2026-12-24] tests/bot/r009Ticks.test.ts 기대값 생성기: AutoBot r017 _tick_bars_r009 로 합성 / 실제 고정 파일의 틱봉을 만든다.

실행 (AutoBot venv python, AutoBotHtsH 폴더에서):  python tests/bot/r009data/gen_expected.py tests/bot/r009data
r009 / r017 틱봉 규칙을 바꾸면 이 스크립트로 expected_r017.json 을 다시 만들고 src/bot/shared/r009Ticks.ts 도 같이 고친다.
합성 파일은 random.seed(7) 로 같은 내용이 다시 만들어진다 (실제 파일 앞부분은 두 번째 인자를 줄 때만 다시 자른다).
"""
import sys, json, tempfile, pathlib, random
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4] / "AutoBot" / "live_trading"))
import r017_chart_data as r017
from r009_tick_bars import TICK_FILE_COLUMNS
fx = pathlib.Path(sys.argv[1]); src = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
H = ",".join(TICK_FILE_COLUMNS)
def row(d, hms, price, q, acml, seln, shnu, sess="regular"):
    vals = {"recv_ts": f"{d[:4]}-{d[4:6]}-{d[6:]}T{hms[:2]}:{hms[2:4]}:{hms[4:]}.100", "code": "123456", "bsop_date": d, "trade_time": hms,
            "price": price, "cntg_vol": q, "acml_vol": acml, "ccld_dvsn": 1, "seln_cntg_csnu": seln, "shnu_cntg_csnu": shnu,
            "askp1": price, "bidp1": price, "hour_cls_code": 0, "venue": "KRX", "session": sess}
    return ",".join(str(vals.get(c, "0")) for c in TICK_FILE_COLUMNS)
random.seed(7)
d = "20261223"; lines = [H]; acml = 0; k = 0; p = 10000
def hms(s): return f"{s//3600:02d}{s%3600//60:02d}{s%60:02d}"
t = 8*3600 + 50*60
lines.append(row(d, hms(t), p, 100, 100, 0, 1, "pre")); acml = 100; k = 1
t = 9*3600
for i in range(400):
    t += random.choice([0, 0, 1, 2])
    q = random.randint(1, 50); p += random.choice([-10, 0, 10])
    ev = random.random()
    if ev < 0.04:   # duplicate replay of the last line
        lines.append(lines[-1]); continue
    if ev < 0.07:   # late print (acml lower)
        lines.append(row(d, hms(t), p, q, max(1, acml - 5), 0, max(1, k - 1))); continue
    if ev < 0.11:   # missed prints: count jump + volume gap
        miss = random.randint(1, 8); gap = random.randint(miss, miss * 30)
        k += miss; acml += gap
    if ev >= 0.11 and ev < 0.13:   # count jump without volume gap (contradiction)
        k += 2
    if ev >= 0.13 and ev < 0.15:   # volume gap without count jump
        acml += 17
    k += 1; acml += q
    if 0.15 <= ev < 0.19:  # count fields missing on this print
        lines.append(row(d, hms(t), p, q, acml, "", "")); continue
    if 0.19 <= ev < 0.20:  # torn row
        lines.append(row(d, hms(t), p, q, acml, 0, k)[:40]); k -= 1; acml -= q; continue
    if 0.20 <= ev < 0.21:  # price 0
        lines.append(row(d, hms(t), 0, q, acml, 0, k)); continue
    lines.append(row(d, hms(t), p, q, acml, 0, k))
# counts that stop being cumulative (relative mode), then a volume gap while relative
for i in range(30):
    t += 1; q = 5; acml += q + (40 if i == 12 else 0)
    lines.append(row(d, hms(t), p + i, q, acml, 0, 3))
# closing auction + post-close prints
t = 15*3600 + 30*60
for i in range(5):
    acml += 9; k += 1; lines.append(row(d, hms(t + i), p, 9, acml, 0, k, "close_auction"))
t = 15*3600 + 45*60
for i in range(5):
    acml += 9; k += 1; lines.append(row(d, hms(t + i * 60), p, 9, acml, 0, k, "post"))
# the next day's print in the same file (session change) and a print of the earlier day after it
lines.append(row("20261224", "090001", p, 3, 3, 0, 1))
lines.append(row(d, "153300", p, 3, acml + 3, 0, k + 1))
(fx / "synthetic_20261223.csv").write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
# a real head: first 900 lines of a real file
if src is not None:  # the real head is kept in the repo; cut it again only from a given file
    real = src.read_text(encoding="utf-8").splitlines()[:900]
    (fx / "real_005380_20261223.csv").write_text("\n".join(real) + "\n", encoding="utf-8")
tmp = pathlib.Path(tempfile.mkdtemp())
r017._cache_path = lambda dd, c, tag: tmp / f"{dd}_{c}_{tag}_{random.random()}.json"
out = {}
for name, day in (("synthetic_20261223.csv", "20261223"), ("real_005380_20261223.csv", "20261223")):
    r017.tick_file = lambda dd, c, name=name: fx / name
    for n in (1, 3, 5, 60):
        for allS in (False, True):
            df, _ = r017._tick_bars_r009(day, "123456", n, allS)
            out[f"{name}/{n}/{'all' if allS else 'regular'}"] = r017._tick_bars_json(df)
(fx / "expected_r017.json").write_text(json.dumps(out, separators=(",", ":")))
print({k: len(v) for k, v in out.items()})
