"""Reads a bench-ab.ps1 result (runs.json): each run scored on its own fixed window only.

python -I bench-read.py <out>/runs.json

Per run: the 5 s meter windows whose timestamp falls in [from, to], plus the per-second relay
lines and the submit-path zones in the same window. Per arm: the mean of the run medians.
Paired: each A/B pair in run order (A B, B A, A B ...), diff = B - A in ms/frame; a lever is
credited only when every pair moves the same way AND a counter it targets moves.
"""
import json, re, sys, statistics as st
from datetime import datetime

ANSI = re.compile(r'\x1b\[[0-9;]*m')
TS = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z')
METER = re.compile(r'host::meter: ([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) ms preparing.*?(\d+) draws/frame')
RELAY = re.compile(r'([\d.]+) sent ahead, ([\d.]+) settles;.*relay: [\d.]+ landings, ([\d.]+) ms waiting for the card, [\d.]+ ms fetching, ([\d.]+) ms landing')
ZONES = re.compile(r'submit path by place .*?: (.*)$')
SENDPREP = re.compile(r'send as prepared \(LARP_SEND_AS_PREPARED=\S+\).*')
MUST_ZERO = ('order_violations', 'fence_before_last_group', 'sent_with_unsent_dependency')


def ts(s):
    s = s.rstrip('Z')
    if '.' in s:
        head, frac = s.split('.', 1)
        s = head + '.' + frac[:6]
    return datetime.fromisoformat(s.split('+')[0])


def score(run):
    lo, hi = ts(run['from']), ts(run['to'])
    meter, relay, zones, sendprep, errors = [], [], {}, None, 0
    for raw in open(run['log'], encoding='utf-8', errors='replace'):
        line = ANSI.sub('', raw)
        if ' ERROR ' in line:
            errors += 1
        m = SENDPREP.search(line)
        if m:
            sendprep = m.group(0)
        t = TS.match(line)
        if not t:
            continue
        when = ts(t[1])
        if not (lo <= when <= hi):
            continue
        if (m := METER.search(line)):
            meter.append((float(m[2]), float(m[1]), int(m[4]), float(m[3])))
        elif (m := RELAY.search(line)):
            relay.append(tuple(map(float, m.groups())))
        elif (m := ZONES.search(line)):
            for k, v in re.findall(r'([A-Za-z]+) ([\d.]+)', m[1]):
                zones.setdefault(k, []).append(float(v))
    return meter, relay, zones, sendprep, errors


def med(v):
    return st.median(v) if v else float('nan')


path = sys.argv[1]
runs = json.load(open(path, encoding='utf-8-sig'))
if isinstance(runs, dict):
    runs = [runs]

rows = []
print(f'{"run":>3} {"arm":14s} {"wins":>4} {"ms med":>7} {"ms p90":>7} {"fps med":>7} {"draws":>6} {"prep":>5} {"card":>6} {"land":>5} {"settl":>5} {"err":>3}')
for r in runs:
    meter, relay, zones, sp, err = score(r)
    ms = [x[0] for x in meter]
    row = dict(run=r['run'], slot=r.get('slot', r['run']), arm=r['arm'], n=len(meter), ms=med(ms),
               p90=sorted(ms)[int(len(ms) * .9)] if ms else float('nan'),
               fps=med([x[1] for x in meter]), draws=med([x[2] for x in meter]),
               prep=med([x[3] for x in meter]), card=med([x[2] for x in relay]),
               land=med([x[3] for x in relay]), settles=st.mean([x[1] for x in relay]) if relay else float('nan'),
               zones={k: med(v) for k, v in zones.items()}, sendprep=sp, err=err)
    rows.append(row)
    print(f'{row["run"]:>3} {row["arm"]:14s} {row["n"]:>4} {row["ms"]:7.2f} {row["p90"]:7.2f} {row["fps"]:7.2f} '
          f'{row["draws"]:6.0f} {row["prep"]:5.2f} {row["card"]:6.2f} {row["land"]:5.2f} {row["settles"]:5.2f} {row["err"]:>3}')
    if row['fps'] >= 58:
        print('    WARNING: at the 60 fps cap in this window; the spot is too light to price anything.')

arms = list(dict.fromkeys(r['arm'] for r in rows))
print('\nper arm (mean of run medians):')
for a in arms:
    rs = [r for r in rows if r['arm'] == a and r['n']]
    print(f'  {a:14s} runs={len(rs)} ms={st.mean([r["ms"] for r in rs]):6.2f}  fps={st.mean([r["fps"] for r in rs]):6.2f}  '
          f'draws={st.mean([r["draws"] for r in rs]):6.0f}  card={st.mean([r["card"] for r in rs]):6.2f}')

if len(arms) == 2:
    A, B = arms
    diffs = []
    groups = {}
    for r in rows:  # pairs are slots (1,2), (3,4), ... of the planned order; a retry keeps its slot
        groups.setdefault((r.get('slot', r['run']) - 1) // 2, {})[r['arm']] = r
    for k in sorted(groups):
        pair = groups[k]
        if A in pair and B in pair and pair[A]['n'] and pair[B]['n']:
            diffs.append(pair[B]['ms'] - pair[A]['ms'])
    if diffs:
        same = all(d < 0 for d in diffs) or all(d > 0 for d in diffs)
        verdict = ('  [too few pairs: no verdict]' if len(diffs) < 2 else
                   '  [every pair agrees]' if same else '  [pairs disagree: no verdict]')
        print(f'\npaired {B} - {A} (ms/frame, - = {B} faster): ' + ', '.join(f'{d:+.2f}' for d in diffs) +
              f'  mean {st.mean(diffs):+.2f}' + verdict)
        da = st.mean([r['draws'] for r in rows if r['arm'] == A and r['n']])
        db = st.mean([r['draws'] for r in rows if r['arm'] == B and r['n']])
        if abs(db - da) / da > 0.05:
            print(f'  WARNING: draws differ {da:.0f} vs {db:.0f} (>5%): the arms did not see the same scene.')

    keys = sorted({k for r in rows for k in r['zones']}, key=lambda k: -max(r['zones'].get(k, 0) for r in rows))[:12]
    print('\nsubmit zones, mean of run medians (ms/frame, threads added up):')
    print(f'  {"":14s}' + ''.join(f'{k[:10]:>11s}' for k in keys))
    for a in arms:
        rs = [r for r in rows if r['arm'] == a]
        print(f'  {a:14s}' + ''.join(f'{st.mean([r["zones"].get(k, 0) for r in rs]):11.2f}' for k in keys))

for r in rows:
    if r['sendprep']:
        bad = [f'{k}={v}' for k, v in re.findall(r'(\w+)=(\d+)', r['sendprep']) if k in MUST_ZERO and v != '0']
        print(f'\nrun {r["run"]} sendprep last line: {r["sendprep"][:400]}')
        if bad:
            print('  MUST-BE-ZERO COUNTERS NOT ZERO: ' + ', '.join(bad) + '  -> reject the lever')
