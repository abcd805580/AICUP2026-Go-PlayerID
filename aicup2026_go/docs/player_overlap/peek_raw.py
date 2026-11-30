"""唯讀檢查：官方原始 CSV 的 SGF 裡，除了落子之外還有哪些屬性（訓練 vs 測試）。"""
import collections
import csv
import glob
import re
import sys

csv.field_size_limit(10 ** 9)
R = sys.argv[1] + '/raw_official'
print('raw_official：', sorted(x.split('/')[-1] for x in glob.glob(R + '/*')))
print('tests：', sorted(x.split('/')[-1] for x in glob.glob(R + '/tests/*')))
tr = sorted(glob.glob(R + '/training/*.csv'))
te = sorted(glob.glob(R + '/tests/*.csv'))
print('training：', [x.split('/')[-1] for x in tr])


def root_props(sgf):
    m = re.search(r';\s*[BW]\[', sgf)
    head = sgf[: m.start()] if m else sgf
    return re.findall(r'([A-Z]{1,2})\[([^\]]*)\]', head), sgf[m.start():] if m else ''


def scan(name, sgfs):
    keys = collections.Counter()
    vals = collections.defaultdict(collections.Counter)
    body = collections.Counter()
    tails = collections.Counter()
    for s in sgfs:
        props, rest = root_props(s)
        keys.update({k for k, _ in props})
        for k, v in props:
            vals[k][v[:40]] += 1
        body.update(set(re.findall(r'([A-Z]{1,2})\[', rest)))
        tails[s.strip()[-12:]] += 1
    print(f'\n== {name}：{len(sgfs)} 盤')
    print('  根節點屬性：', keys.most_common())
    for k in keys:
        print(f'    {k}: {len(vals[k])} 種值，最常見 {vals[k].most_common(6)}')
    print('  落子區出現的屬性：', body.most_common())
    print('  結尾最常見：', tails.most_common(5))


for f in tr[:1] + tr[5:6] + tr[-1:]:
    with open(f, encoding='utf-8-sig', newline='') as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        rows = [r for _, r in zip(range(4000), rd)]
    print('\n', f.split('/')[-1], '表頭', hdr, '｜第一列', [x[:60] for x in rows[0][:4]], '｜SGF 開頭', ','.join(rows[0][4:])[:260])
    scan(f.split('/')[-1], [','.join(r[4:]) for r in rows])
for f in te:
    with open(f, encoding='utf-8-sig', newline='') as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        rows = list(rd)
    ix = [i for i, h in enumerate(hdr) if h.startswith('sgf_')]
    print('\n', f.split('/')[-1], '表頭', hdr[:4], '…', hdr[-2:], '｜列數', len(rows), '｜第一列', [x[:40] for x in rows[0][:2]], '｜SGF 開頭', rows[0][ix[0]][:260])
    scan(f.split('/')[-1], [r[i] for r in rows for i in ix if i < len(r) and r[i].strip()])
