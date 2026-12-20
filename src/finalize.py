"""Cross-fitted calibration and the fixed V20 prediction file."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from common import WORK, VERTICALS, WEAK, NONE, load_data, score, validate_answer
from ensemble_data import assemble, top
train, val, test = load_data()
OUT = WORK / 'v20'
OUT.mkdir(parents=True, exist_ok=True)
SCORE_DIRS = {k: WORK / f'v{k}' for k in (4, 6)}
A = assemble('val', val, SCORE_DIRS, WORK)
At = assemble('test', test, SCORE_DIRS, WORK)
seeds = [42, 123, 2026, 7, 2718]
grid = np.arange(0.1, 0.951, 0.025)
Y = val.target.to_numpy()
V = val.vertical.to_numpy()
positive = Y != NONE
strata = val.vertical + '__' + val.target.ne(NONE).astype(str)
B = {'E2_75': top(A, A.e2, len(val))}
Bt = {'E2_75': top(At, At.e2, len(test))}

def features(z):
    """Use probabilities, NONE mass, candidate rank and vertical as calibration features."""
    x = {}
    for p, n in [('b', 'nb'), ('q1', 'm1'), ('q2', 'm2'), ('e2', 'ne2'), ('mix', 'nmix')]:
        q = z[p].to_numpy()
        pn = z[n].to_numpy()
        maximum = z.groupby('row')[p].transform('max').to_numpy()
        x[p + '_logp'] = np.log(np.clip(q, 1e-07, 1))
        x[p + '_lognone'] = np.log(np.clip(pn, 1e-07, 1))
        x[p + '_relmax'] = np.log(np.clip(q, 1e-07, 1)) - np.log(np.clip(maximum, 1e-07, 1))
        x[p + '_is_top'] = (q == maximum).astype(float)
    x['log_candidates'] = np.log1p(z.groupby('row').price.transform('size').to_numpy())
    for v in VERTICALS:
        x['v_' + v] = z.v.eq(v).to_numpy(float)
    return pd.DataFrame(x).to_numpy(float)
X = features(A)
Xt = features(At)
rows = A.row.to_numpy()
yt = (A.price.to_numpy() == Y[rows]) & (Y[rows] != NONE)
top_idx = A.sort_values('e2', ascending=False, kind='stable').drop_duplicates('row').index
top_mask = np.zeros(len(A), bool)
top_mask[top_idx] = True
top_idxt = At.sort_values('e2', ascending=False, kind='stable').drop_duplicates('row').index
top_maskt = np.zeros(len(At), bool)
top_maskt[top_idxt] = True

def train_meta(name, trainrows, z2, X2, mask2, n):
    mask = np.isin(rows, trainrows) & (top_mask if name == 'Meta_top' else True)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=500, random_state=42))
    clf.fit(X[mask], yt[mask])
    use = mask2 if name == 'Meta_top' else np.ones(len(z2), bool)
    return top(z2.loc[use], clf.predict_proba(X2[use])[:, 1], n)

def fit(table, rr):
    """Select thresholds by the official exact-match F1, on calibration rows only."""
    q, p = table
    ans = {}
    for v in VERTICALS:
        idx = rr[V[rr] == v]
        take = (p[idx, None] >= grid) & (q[idx, None] != NONE)
        P = take.sum(0)
        C = (take & ((q[idx] == Y[idx]) & positive[idx])[:, None]).sum(0)
        T = positive[idx].sum()
        f = np.divide(2 * C, P + T, out=np.zeros(len(grid)), where=P + T > 0)
        j = max(range(len(grid)), key=lambda j: (f[j], -abs(grid[j] - 0.5)))
        ans[v] = float(grid[j])
    return ans

def pred(table, df, rr, th):
    q, p = table
    return np.where(p[rr] >= df.vertical.iloc[rr].map(th).to_numpy(), q[rr], NONE)

def meta_oof(name, rr, seed):
    q = np.full(len(val), NONE, dtype=object)
    p = np.zeros(len(val))
    for tr, va in StratifiedKFold(4, shuffle=True, random_state=seed).split(rr, strata.iloc[rr]):
        a, h = (rr[tr], rr[va])
        r, s = train_meta(name, a, A, X, top_mask, len(val))
        q[h] = r[h]
        p[h] = s[h]
    return (q, p)
NEW_WEIGHT = 0.25

def integrate(df, z, split):
    """Merge the candidate union and use a fixed 25% joint-span family weight."""
    q = pd.read_csv(OUT / f'v20_{split}_joint_scores.csv', dtype={'chat_id': str, 'price': str}, keep_default_na=False)
    assert list(q) == ['chat_id', 'price', 'prob', 'none_prob']
    assert not q.duplicated(['chat_id', 'price']).any() and np.isfinite(q[['prob', 'none_prob']]).all().all()
    assert ((q[['prob', 'none_prob']] >= 0) & (q[['prob', 'none_prob']] <= 1)).all().all()
    assert set(q.chat_id) <= set(df.loc[df.vertical.isin(WEAK), 'chat_id'])
    q['row'] = q.chat_id.map(pd.Series(np.arange(len(df)), index=df.chat_id)).astype(int)
    gg = q.groupby('row')
    assert gg.none_prob.nunique().eq(1).all() and np.allclose(gg.prob.sum() + gg.none_prob.first(), 1, atol=2e-05)
    required = z.loc[z.v.isin(WEAK), ['row', 'price']]
    assert set(map(tuple, required.to_numpy())) <= set(zip(q.row, q.price)), 'New model missed original candidate keys'
    d = z.merge(q[['row', 'price', 'prob', 'none_prob']].rename(columns={'prob': 'joint', 'none_prob': 'njoint'}), on=['row', 'price'], how='outer', validate='one_to_one', sort=False)
    d['v'] = df.vertical.to_numpy()[d.row]
    for p, n in [('p4', 'n4'), ('p6', 'n6'), ('b', 'nb'), ('q1', 'm1'), ('q2', 'm2'), ('e2', 'ne2'), ('mix', 'nmix'), ('joint', 'njoint')]:
        d[p] = d[p].fillna(0.0)
        d[n] = d[n].fillna(d.groupby('row')[n].transform('first')).fillna(1.0)
    assert not d.isna().any().any()
    weak = d.v.isin(WEAK)
    d['new_mix'] = np.where(weak, (1 - NEW_WEIGHT) * d.e2 + NEW_WEIGHT * d.joint, d.e2)
    d['new_none'] = np.where(weak, (1 - NEW_WEIGHT) * d.ne2 + NEW_WEIGHT * d.njoint, d.ne2)
    assert all((p and p != NONE and (p.strip() == p) and any((not m['side'] and p in m['text'] for m in json.loads(df.payload.iloc[i]))) for i, p in zip(d.row, d.price)))
    return d

def top_mask_for(z):
    ids = z.sort_values('new_mix', ascending=False, kind='stable').drop_duplicates('row').index
    m = np.zeros(len(z), bool)
    m[ids] = True
    return m

def joint_features(z):
    base = features(z)
    p = z.joint.to_numpy()
    n = z.njoint.to_numpy()
    mx = z.groupby('row').joint.transform('max').to_numpy()
    lp = np.log(np.clip(p, 1e-07, 1))
    add = np.column_stack([lp, np.log(np.clip(n, 1e-07, 1)), lp - np.log(np.clip(mx, 1e-07, 1)), (p == mx).astype(float), np.log(np.clip(z.new_mix.to_numpy(), 1e-07, 1)), np.log(np.clip(z.new_none.to_numpy(), 1e-07, 1))])
    add[~z.v.isin(WEAK).to_numpy()] = 0.0
    return np.column_stack([base, add])
J = integrate(val, A, 'val')
Jt = integrate(test, At, 'test')
Jmask = top_mask_for(J)
Jmaskt = top_mask_for(Jt)
XJ = joint_features(J)
XJt = joint_features(Jt)
rJ = J.row.to_numpy()
yJ = J.price.to_numpy() == Y[rJ]
yJ &= positive[rJ]
assert np.isfinite(XJ).all() and np.isfinite(XJt).all()

def meta_joint(tr, z, x, mask, n):
    take = np.isin(rJ, tr) & Jmask
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=500, random_state=42))
    clf.fit(XJ[take], yJ[take])
    return top(z.loc[mask], clf.predict_proba(x[mask])[:, 1], n)

def joint_oof(rr, seed):
    """Create cross-fitted calibration predictions on the outer training fold."""
    q = np.full(len(val), NONE, dtype=object)
    p = np.zeros(len(val))
    for tr, va in StratifiedKFold(4, shuffle=True, random_state=seed).split(rr, strata.iloc[rr]):
        a, h = (rr[tr], rr[va])
        r, s = meta_joint(a, J, XJ, Jmask, len(val))
        q[h] = r[h]
        p[h] = s[h]
    return (q, p)
for v in WEAK:
    m = V == v
    prior = np.isin(np.arange(len(val)), A.loc[yt, 'row'])
    extended = np.isin(np.arange(len(val)), J.loc[yJ, 'row'])
    print(v, 'gold coverage:', sum(m & positive & prior), '->', sum(m & positive & extended), '/', sum(m & positive))
records = []
for seed in seeds:
    predictions = {name: np.full(len(val), NONE, dtype=object) for name in ('V14', 'V20')}
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(val, strata)):
        base = pred(B['E2_75'], val, va, fit(B['E2_75'], tr))
        weak = np.isin(V[va], WEAK)
        old = meta_oof('Meta_top', tr, seed * 10 + fold)
        th = fit(old, tr)
        old_table = train_meta('Meta_top', tr, A, X, top_mask, len(val))
        predictions['V14'][va] = np.where(weak, pred(old_table, val, va, th), base)
        oo = joint_oof(tr, seed * 10 + fold)
        th_new = fit(oo, tr)
        new_table = meta_joint(tr, J, XJ, Jmask, len(val))
        predictions['V20'][va] = np.where(weak, pred(new_table, val, va, th_new), base)
    for k, pp in predictions.items():
        records.append({'seed': seed, 'strategy': k, **score(val, pp)})
    print('CV repeat', seed, flush=True)
cv = pd.DataFrame(records)
cv.to_csv(OUT / 'cv.csv', index=False)
mean = cv.groupby('strategy')[VERTICALS + ['macro_f1']].mean()
comp = cv.pivot(index='seed', columns='strategy', values='macro_f1')
print('Repeated nested CV:\n', mean.round(5).to_string())
print('Paired comparison:\n', comp.assign(gain=comp.V20 - comp.V14).round(5).to_string())
print('Fixed members: original V18 and seeds 20261220, 20261221; equal weights.')
gain = float(mean.loc['V20', 'macro_f1'] - mean.loc['V14', 'macro_f1'])
wins = int((comp.V20 > comp.V14).sum())
weak_delta = {v: float(mean.loc['V20', v] - mean.loc['V14', v]) for v in WEAK}
selected = 'V20' if gain >= 0.002 and wins >= 4 and (min(weak_delta.values()) >= -0.002) else 'V14'
allv = np.arange(len(val))
allt = np.arange(len(test))
baseline = pred(Bt['E2_75'], test, allt, fit(B['E2_75'], allv))
mask = test.vertical.isin(WEAK).to_numpy()
tables = {'V14': train_meta('Meta_top', allv, At, Xt, top_maskt, len(test)), 'V20': meta_joint(allv, Jt, XJt, Jmaskt, len(test))}
thresholds = {'V14': fit(meta_oof('Meta_top', allv, 20261219), allv), 'V20': fit(joint_oof(allv, 20261219), allv)}
outputs = {}
for name, table in tables.items():
    pp = pred(table, test, allt, thresholds[name])
    ans = pd.DataFrame({'chat_id': test.chat_id, 'target_price': np.where(mask, pp, baseline)})
    validate_answer(ans, test)
    outputs[name] = ans
changed = outputs['V20'].target_price.ne(outputs['V14'].target_price)
assert not (changed & ~mask).any()
report = {'selected': selected, 'cv_mean': mean.to_dict('index'), 'paired_gain': gain, 'wins': wins, 'weak_delta': weak_delta, 'thresholds': thresholds, 'new_weight': NEW_WEIGHT, 'changes_by_vertical': {v: int((changed & test.vertical.eq(v)).sum()) for v in VERTICALS}, 'note': 'Repeated CV on previously used val; not an untouched holdout. Test predictions do not inform selection.'}
(OUT / 'v20_config.json').write_text(json.dumps(report, indent=2))
answer = outputs['V20']
answer.to_csv(OUT / 'answer.csv', index=False, encoding='utf-8')
assert pd.read_csv(OUT / 'answer.csv', dtype=str, keep_default_na=False).equals(answer)
print('RESULT:', json.dumps(report, indent=2), flush=True)
print('Fixed V20 answer:', OUT / 'answer.csv', flush=True)
if selected == 'V14':
    print('On these regenerated scores V20 did not pass the historical gate; inspect the metrics.', flush=True)
else:
    print('V20 passed the stability gate. Review CV and changes before submitting.', flush=True)
