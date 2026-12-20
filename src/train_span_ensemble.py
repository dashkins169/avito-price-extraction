"""Train three joint span models and average their distributions."""
import gc
import hashlib
import json
import math
import random
import re
import time
import numpy as np
import pandas as pd
from common import WORK, VERTICALS, WEAK, NONE, CATEGORY, sha_file, load_data, data_hashes
from spans import spans_v2, WORD_RE, WORD_PREFIX
from bisect import bisect_right, bisect_left
SEED = 20261219
WORK.mkdir(exist_ok=True)
OUT = WORK / 'v18'
OUT.mkdir(exist_ok=True)
train, val, test = load_data()
DATA_HASHES = data_hashes()
SCORE_DIRS = {k: WORK / f'v{k}' for k in (4, 6)}
ROOT = WORK
from ensemble_data import assemble, top
A = assemble('val', val, SCORE_DIRS, ROOT)
At = assemble('test', test, SCORE_DIRS, ROOT)
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, AutoConfig, get_linear_schedule_with_warmup
from dataclasses import dataclass
from collections import Counter, defaultdict
from importlib.metadata import version
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.special import logsumexp
MODEL_NAME = 'MTSAIR/RuModernBertBase'
MODEL_REVISION = '0349fc55356f1de8db5ddc16e259048f881eab05'
MAX_LEN = 512
OVERLAP = 96
SPAN_LEN = 16
WINDOW_BUDGET = 10
TOKEN_BUDGET = 3072
EPOCHS = 2
LR = 2e-05
HEAD_LR = 0.0001
GRAD_ACCUM = 2
OPEN_WEIGHT = 0.4
PRESENCE_WEIGHT = 0.15
TEMP = 1.5
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU T4 in Settings / Accelerator.')
DEVICE = torch.device('cuda:0')

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
seed_all(SEED)
print('GPU:', torch.cuda.get_device_name(0))
sig_path = OUT / 'training_signature.json'
assert MODEL_REVISION
signature = {'model': MODEL_NAME, 'revision': MODEL_REVISION, 'seed': SEED, 'data_sha256': DATA_HASHES, 'max_len': MAX_LEN, 'overlap': OVERLAP, 'span_len': SPAN_LEN, 'epochs': EPOCHS, 'lr': LR, 'head_lr': HEAD_LR, 'accum': GRAD_ACCUM, 'window_budget': WINDOW_BUDGET, 'token_budget': TOKEN_BUDGET, 'open_weight': OPEN_WEIGHT, 'presence_weight': PRESENCE_WEIGHT, 'architecture': 'joint_bilinear_span_global_normalization_v1'}
if sig_path.exists():
    assert json.loads(sig_path.read_text()) == signature, 'Different V18 configuration; move previous outputs.'
else:
    sig_path.write_text(json.dumps(signature, indent=2))
(OUT / 'environment_versions.json').write_text(json.dumps({k: version(k) for k in ('torch', 'transformers', 'numpy', 'pandas', 'scikit-learn', 'safetensors')}, indent=2))
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_fast=True, trust_remote_code=False)
assert tokenizer.is_fast and all((x is not None for x in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)))
print('Encoder:', MODEL_NAME, MODEL_REVISION, flush=True)

@dataclass
class Candidate:
    a: int
    b: int
    price: str
    window: int = -1
    start: int = -1
    end: int = -1
    feat: tuple = ()
    gold: bool = False
    base: bool = True

@dataclass
class Window:
    ids: list
    types: list
    offsets: list
    buyer: list
    gold_pairs: list

@dataclass
class Dialogue:
    row: int
    text: str
    windows: list
    candidates: list
    target: str
    vertical: str

def boundary_features(raw, a, b, sa, sb, ea, eb, n_tokens):
    return (min(1.0, (a - sa) / max(1, sb - sa)), min(1.0, (eb - b) / max(1, eb - ea)), np.log1p(len(raw)) / 5.0, np.log1p(n_tokens) / 3.0, float(raw[0].isdigit()), float(raw[-1].isdigit()), float(raw[-1] == '.'), float(bool(re.search('[a-zа-яё₽€$]', raw, re.I))), float(bool(re.search('\\d[.,]\\d', raw))), float(bool(re.search('\\s', raw))))

def serialize(payload, target=NONE, training=False):
    """Keep raw character offsets; training-only gold injection covers missed regex spans."""
    parts = []
    pos = 0
    ranges = []
    candidates = []
    gold = []
    for message_index, m in enumerate(json.loads(payload)):
        prefix = 'Продавец: ' if m['side'] else 'Покупатель: '
        body = m['text']
        a = pos + len(prefix)
        b = a + len(body)
        parts.append(prefix + body + '\n')
        pos = b + 1
        if m['side']:
            continue
        ranges.append((a, b, message_index))
        base = spans_v2(body)
        for left, right in base:
            raw = body[left:right]
            candidates.append(Candidate(a + left, a + right, raw, gold=target != NONE and raw == target))
        if training and target != NONE and (target.strip() == target):
            start = 0
            while True:
                left = body.find(target, start)
                if left < 0:
                    break
                right = left + len(target)
                start = left + 1
                if left and (target[0].isdigit() and body[left - 1].isdigit() or (target[0].isalpha() and body[left - 1].isalpha())):
                    continue
                if right < len(body) and (target[-1].isdigit() and body[right].isdigit() or (target[-1].isalpha() and body[right].isalpha())):
                    continue
                gold.append((a + left, a + right))
    if training and target != NONE and (not any((c.gold for c in candidates))):
        for a, b in gold:
            candidates.append(Candidate(a, b, target, gold=True, base=False))
    return (''.join(parts), ranges, candidates, gold)

def make_dialogue(row, record, tokenizer, training=False):
    """Align original character spans to overlapping tokenizer windows."""
    target = getattr(record, 'target', NONE)
    text, ranges, cands, gold = serialize(record.payload, target, training)
    question = f'Категория: {CATEGORY[record.vertical]}. Какую максимальную цену покупатель готов заплатить?'
    q = tokenizer(question, add_special_tokens=False, return_attention_mask=False)['input_ids']
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False, truncation=False, verbose=False)
    ids = encoded['input_ids']
    offs = [tuple(z) for z in encoded['offset_mapping']]
    if len(offs) != len(ids):
        raise ValueError('Tokenizer offset length mismatch')
    buyer = [-1] * len(ids)
    j = 0
    for k, (a, b) in enumerate(offs):
        while j < len(ranges) and ranges[j][1] <= a:
            j += 1
        if j < len(ranges) and a < b and (ranges[j][0] <= a) and (b <= ranges[j][1]):
            buyer[k] = ranges[j][2]
    cap = MAX_LEN - len(q) - 3
    assert cap > OVERLAP
    starts = [0]
    while starts[-1] + cap < len(ids):
        starts.append(starts[-1] + cap - OVERLAP)
    windows = []
    prefix = [tokenizer.cls_token_id] + q + [tokenizer.sep_token_id]
    shift = len(prefix)
    for lo in starts:
        hi = min(lo + cap, len(ids))
        wids = prefix + ids[lo:hi] + [tokenizer.sep_token_id]
        windows.append(Window(wids, [0] * shift + [1] * (hi - lo + 1), [(-1, -1)] * shift + offs[lo:hi] + [(-1, -1)], [-1] * shift + buyer[lo:hi] + [-1], []))
    index = [i for i, (a, b) in enumerate(offs) if a < b]
    os = [offs[i][0] for i in index]
    oe = [offs[i][1] for i in index]
    monotonic = all((x <= y for x, y in zip(os, os[1:]))) and all((x <= y for x, y in zip(oe, oe[1:])))

    def locate(a, b):
        if not index or b <= a:
            return None
        if monotonic:
            left = bisect_right(oe, a)
            right = bisect_left(os, b) - 1
            if left >= len(index) or right < left:
                return None
            i, k = (index[left], index[right])
        else:
            begin = [i for i in index if offs[i][0] <= a < offs[i][1]]
            end = [i for i in index if offs[i][0] < b <= offs[i][1]]
            if not begin or not end or min(begin) > max(end):
                return None
            i, k = (min(begin), max(end))
        sa, sb = offs[i]
        ea, eb = offs[k]
        if not (sa <= a < sb and ea < b <= eb and (buyer[i] >= 0) and (buyer[k] == buyer[i])):
            return None
        return (i, k, sa, sb, ea, eb)
    for c in cands:
        loc = locate(c.a, c.b)
        if loc is None:
            continue
        i, k, sa, sb, ea, eb = loc
        valid = [w for w, lo in enumerate(starts) if lo <= i and k < lo + cap]
        if not valid:
            continue
        w = max(valid, key=lambda w: min(i - starts[w], min(starts[w] + cap, len(ids)) - 1 - k))
        c.window = w
        c.start = i - starts[w] + shift
        c.end = k - starts[w] + shift
        c.feat = boundary_features(c.price, c.a, c.b, sa, sb, ea, eb, k - i + 1)
        if training and c.gold:
            for wi in valid:
                windows[wi].gold_pairs.append((i - starts[wi] + shift, k - starts[wi] + shift))
        assert windows[w].buyer[c.start] == windows[w].buyer[c.end] >= 0
        assert text[c.a:c.b] == c.price
    return Dialogue(row, text, windows, cands, target, record.vertical)

def build_dialogues(df, training=False):
    items = [make_dialogue(i, r, tokenizer, training) for i, r in enumerate(df.itertuples(index=False))]
    print('Dialogs:', len(items), 'windows:', sum((len(d.windows) for d in items)), 'original occurrences:', sum((c.base for d in items for c in d.candidates)), 'unaligned original occurrences:', sum((c.base and c.window < 0 for d in items for c in d.candidates)), flush=True)
    return items

def candidate_coverage(ds):
    for v in VERTICALS:
        pos = [d for d in ds if d.vertical == v and d.target != NONE]
        hits = sum((any((c.gold and c.window >= 0 and c.base for c in d.candidates)) for d in pos))
        all_hits = sum((any((c.gold and c.window >= 0 for c in d.candidates)) for d in pos))
        print(v, 'positive:', len(pos), 'base aligned:', hits, 'with train gold injection:', all_hits)
Dtrain = build_dialogues(train, training=True)
unlabelled_val = val.drop(columns=['target'])
Dval = {int(i): make_dialogue(int(i), unlabelled_val.iloc[int(i)], tokenizer, False) for i in np.flatnonzero(val.vertical.isin(WEAK))}
Dtest = {int(i): make_dialogue(int(i), test.iloc[int(i)], tokenizer, False) for i in np.flatnonzero(test.vertical.isin(WEAK))}
assert not any((not c.base for ds in (Dval, Dtest) for d in ds.values() for c in d.candidates))
candidate_coverage(Dtrain)
for s, d in [('val', Dval), ('test', Dtest)]:
    print(s, 'weak dialogs', len(d), 'windows', sum((len(q.windows) for q in d.values())))

class JointPriceSpan(nn.Module):

    def __init__(self):
        super().__init__()
        cfg = AutoConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=False)
        if hasattr(cfg, 'reference_compile'):
            cfg.reference_compile = False
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, config=cfg, trust_remote_code=False, use_safetensors=True, attn_implementation='sdpa', torch_dtype=torch.float32)
        h = self.encoder.config.hidden_size
        self.start_proj = nn.Linear(h, 64)
        self.end_proj = nn.Linear(h, 64)
        self.unary = nn.Linear(h, 2)
        self.length_bias = nn.Embedding(SPAN_LEN, 1)
        self.null_head = nn.Linear(h, 1)
        self.boundary = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.length_bias.weight)
        nn.init.zeros_(self.boundary[-1].weight)
        nn.init.zeros_(self.boundary[-1].bias)

    def forward(self, input_ids, attention_mask, buyer):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        q = self.start_proj(h)
        k = self.end_proj(h)
        u = self.unary(h).float()
        L = h.shape[1]
        i = torch.arange(L, device=h.device)[:, None]
        delta = torch.arange(SPAN_LEN, device=h.device)[None, :]
        j = i + delta
        j_safe = j.clamp(max=L - 1)
        z = (q[:, :, None, :] * k[:, j_safe, :]).sum(-1).float() / 8.0
        z = z + u[:, :, 0, None] + u[:, j_safe, 1] + self.length_bias.weight[:, 0].float()[None, None, :]
        null = self.null_head(h[:, 0]).squeeze(-1).float()
        z = z - null[:, None, None]
        mask = (buyer[:, :, None] >= 0) & (buyer[:, :, None] == buyer[:, j_safe]) & (j < L)[None, :, :]
        return (z.masked_fill(~mask, -10000.0), mask, null)

    def raw_logits(self, z, wi, st, en, feat):
        return z[wi, st, en - st] + self.boundary(feat).reshape(-1).float()

def pack(windows):
    L = (max((len(w.ids) for w in windows)) + 7) // 8 * 8
    assert L <= MAX_LEN
    return {'input_ids': torch.tensor([w.ids + [tokenizer.pad_token_id] * (L - len(w.ids)) for w in windows], dtype=torch.long, device=DEVICE), 'attention_mask': torch.tensor([[1] * len(w.ids) + [0] * (L - len(w.ids)) for w in windows], dtype=torch.long, device=DEVICE), 'buyer': torch.tensor([w.buyer + [-1] * (L - len(w.ids)) for w in windows], dtype=torch.long, device=DEVICE)}

def usable(c):
    return c.window >= 0 and 0 <= c.end - c.start < SPAN_LEN

def usable_rows(ds, rr):
    kept = []
    bad = Counter()
    for i in rr:
        d = ds[int(i)]
        nw = len(d.windows)
        if nw > WINDOW_BUDGET or nw * max((len(w.ids) for w in d.windows)) > TOKEN_BUDGET:
            bad['long'] += 1
            continue
        if d.target != NONE and (not any((c.gold and usable(c) for c in d.candidates))):
            bad['gold_unaligned'] += 1
            continue
        kept.append(int(i))
    print('Train rows:', len(kept), 'skipped:', dict(bad), flush=True)
    return np.asarray(kept, dtype=int)

def batches(ds, rr, seed, shuffle=True):
    rng = np.random.default_rng(seed)
    indices = np.asarray(rr, dtype=int)
    if shuffle:
        indices = rng.permutation(indices)
    result = []
    for p in range(0, len(indices), 160 if shuffle else max(len(indices), 1)):
        order = sorted(indices[p:p + (160 if shuffle else len(indices))], key=lambda i: max((len(w.ids) for w in ds[int(i)].windows)))
        buf = []
        size = 0
        mx = 0
        for i in order:
            d = ds[int(i)]
            n = len(d.windows)
            L = (max((len(w.ids) for w in d.windows)) + 7) // 8 * 8
            if buf and (size + n > WINDOW_BUDGET or (size + n) * max(mx, L) > TOKEN_BUDGET):
                result.append(buf)
                buf = []
                size = 0
                mx = 0
            buf.append(int(i))
            size += n
            mx = max(mx, L)
        if buf:
            result.append(buf)
    if shuffle:
        rng.shuffle(result)
    return result

def loss_for_batch(model, rr):
    ds = [Dtrain[i] for i in rr]
    wins = []
    cs = []
    groups = []
    for d in ds:
        wa = len(wins)
        wins.extend(d.windows)
        a = len(cs)
        cs.extend(((wa + c.window, c) for c in d.candidates if usable(c)))
        groups.append((a, len(cs), wa, len(wins)))
    z, mask, null = model(**pack(wins))
    if cs:
        wi = torch.tensor([i for i, c in cs], device=DEVICE)
        st = torch.tensor([c.start for i, c in cs], device=DEVICE)
        en = torch.tensor([c.end for i, c in cs], device=DEVICE)
        ft = torch.tensor([c.feat for i, c in cs], device=DEVICE, dtype=torch.float32)
        raw = model.raw_logits(z, wi, st, en, ft)
    else:
        raw = z.new_empty(0)
    losses = []
    weights = []
    for d, (a, b, wa, wb) in zip(ds, groups):
        gold = [j for j, (_, c) in enumerate(cs[a:b]) if c.gold]
        zero = z.new_zeros(1)
        local = raw[a:b]
        den = torch.logsumexp(torch.cat([local, zero]), dim=0)
        num = torch.logsumexp(local[torch.tensor(gold, device=DEVICE)], dim=0) if gold else zero[0]
        oz = z[wa:wb]
        om = mask[wa:wb]
        all_open = oz[om]
        open_den = torch.logsumexp(torch.cat([all_open, zero]), dim=0)
        gp = []
        for j, w in enumerate(wins[wa:wb]):
            for st, en in set(w.gold_pairs):
                if 0 <= en - st < SPAN_LEN:
                    gp.append(oz[j, st, en - st])
        open_num = torch.logsumexp(torch.stack(gp), dim=0) if gp else zero[0]
        if d.target != NONE:
            assert gold and gp
        pres_y = torch.tensor([float(any((0 <= en - st < SPAN_LEN for st, en in w.gold_pairs))) for w in wins[wa:wb]], device=DEVICE)
        pres = F.binary_cross_entropy_with_logits(-null[wa:wb], pres_y)
        losses.append(den - num + OPEN_WEIGHT * (open_den - open_num) + PRESENCE_WEIGHT * pres)
        weights.append(1.5 if d.target != NONE and d.vertical == 'Services' else 1.2 if d.target != NONE and d.vertical == 'Realty' else 1.0)
    ww = torch.tensor(weights, device=DEVICE)
    return (torch.stack(losses) * ww).sum() / ww.sum()

def plausible(raw):
    return 0 < len(raw) <= 65 and raw.strip() == raw and (not raw.endswith('?')) and (len(raw.split()) <= 7) and bool(re.search('\\d', raw) or WORD_RE.search(raw) or WORD_PREFIX.search(raw))

@torch.inference_mode()
def infer_dialogues(model, ds, rr, free=True):
    model.eval()
    rr = list(map(int, rr))
    windows = []
    by_window = defaultdict(list)
    base_keys = defaultdict(set)
    original = []
    extra = []
    for i in rr:
        d = ds[i]
        windows.extend(((i, j, w) for j, w in enumerate(d.windows)))
        for c in d.candidates:
            if not c.base:
                continue
            base_keys[i].add((c.a, c.b))
            if usable(c):
                by_window[i, c.window].append(c)
            else:
                original.append((i, c.a, c.b, c.price, -30.0))
    windows.sort(key=lambda t: len(t[2].ids))
    batches_ = []
    curr = []
    mx = 0
    for item in windows:
        L = (len(item[2].ids) + 7) // 8 * 8
        if curr and (len(curr) >= WINDOW_BUDGET or max(mx, L) * (len(curr) + 1) > TOKEN_BUDGET):
            batches_.append(curr)
            curr = []
            mx = 0
        curr.append(item)
        mx = max(mx, L)
    if curr:
        batches_.append(curr)
    for k, batch in enumerate(batches_):
        with torch.autocast('cuda', dtype=torch.float16):
            z, mask, _ = model(**pack([w for _, _, w in batch]))
            pairs = []
            for j, (i, wid, w) in enumerate(batch):
                for c in by_window[i, wid]:
                    pairs.append((j, c.start, c.end, i, c.a, c.b, c.price, c.feat, True))
                if not free:
                    continue
                n = min(40, int(mask[j].sum().item()))
                if n == 0:
                    continue
                all_spans = torch.topk(z[j].reshape(-1), n).indices.cpu().tolist()
                for ind in all_spans:
                    s = ind // SPAN_LEN
                    e = s + ind % SPAN_LEN
                    if e >= len(w.offsets) or w.buyer[s] < 0 or w.buyer[s] != w.buyer[e]:
                        continue
                    a, sb = w.offsets[s]
                    ea, b = w.offsets[e]
                    raw = ds[i].text[a:b]
                    if (a, b) in base_keys[i] or not plausible(raw):
                        continue
                    feat = boundary_features(raw, a, b, a, sb, ea, b, e - s + 1)
                    pairs.append((j, s, e, i, a, b, raw, feat, False))
            if pairs:
                wi = torch.tensor([p[0] for p in pairs], device=DEVICE)
                st = torch.tensor([p[1] for p in pairs], device=DEVICE)
                en = torch.tensor([p[2] for p in pairs], device=DEVICE)
                ft = torch.tensor([p[7] for p in pairs], device=DEVICE, dtype=torch.float32)
                out = model.raw_logits(z, wi, st, en, ft).cpu().numpy()
                assert np.isfinite(out).all()
                for p, l in zip(pairs, out):
                    row = (p[3], p[4], p[5], p[6], float(l))
                    (original if p[-1] else extra).append(row)
        if (k + 1) % 100 == 0:
            print('Inference batches', k + 1, '/', len(batches_), flush=True)
    cols = ['row', 'a', 'b', 'price', 'logit']
    orig = pd.DataFrame(original, columns=cols).astype({'row': 'int64', 'a': 'int64', 'b': 'int64', 'price': 'object', 'logit': 'float64'})
    assert len(orig) == sum((c.base for i in rr for c in ds[i].candidates))
    assert not orig.duplicated(['row', 'a', 'b']).any()
    ex = pd.DataFrame(extra, columns=cols).astype({'row': 'int64', 'a': 'int64', 'b': 'int64', 'price': 'object', 'logit': 'float64'})
    ex = ex.sort_values('logit', ascending=False, kind='stable').drop_duplicates(['row', 'a', 'b']).groupby('row', sort=False).head(6)
    return pd.concat([orig, ex], ignore_index=True)

def aggregate_joint(x):
    a = x.groupby(['row', 'price'], sort=False).logit.agg(logsumexp).rename('logit').reset_index()
    v = a.logit / TEMP
    den = v.groupby(a.row).transform(lambda t: np.logaddexp(0.0, logsumexp(t.to_numpy())))
    a['prob'] = np.exp(v - den)
    a['none_prob'] = np.exp(-den)
    return a

def independent_top(x, n):
    return top(x, x.prob, n)

def dev_f1(x, df, rr):
    q, p = independent_top(x, len(df))
    grid = np.arange(0.1, 0.951, 0.025)
    result = {}
    for v in WEAK:
        ix = rr[df.vertical.to_numpy()[rr] == v]
        y = df.target.to_numpy()[ix]
        take = (p[ix, None] >= grid) & (q[ix, None] != NONE)
        P = take.sum(0)
        C = (take & ((q[ix] == y) & (y != NONE))[:, None]).sum(0)
        T = (y != NONE).sum()
        f = np.divide(2 * C, P + T, out=np.zeros(len(grid)), where=P + T > 0)
        result[v] = float(f.max())
    result['weak_macro_f1'] = float(np.mean(list(result.values())))
    return result
strata_train = train.vertical + '__' + train.target.ne(NONE).astype(str)
fit0, hold0 = next(StratifiedShuffleSplit(n_splits=1, test_size=0.13, random_state=SEED).split(train, strata_train))
assert not set(fit0) & set(hold0)
fit0 = usable_rows(Dtrain, fit0)
hold0 = hold0[train.vertical.iloc[hold0].isin(WEAK).to_numpy()]
assert len(hold0) > 0
best_path = OUT / 'joint_best.pt'
history_path = OUT / 'train_metrics.csv'
done_path = OUT / 'training_complete.json'
model18 = JointPriceSpan().to(DEVICE)
print('Parameters', sum((p.numel() for p in model18.parameters())), flush=True)
if done_path.exists():
    assert best_path.is_file() and history_path.is_file()
    model18.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    print('Restored best completed checkpoint', flush=True)
else:
    first = batches(Dtrain, fit0, SEED)[0]
    with torch.autocast('cuda', dtype=torch.float16):
        loss = loss_for_batch(model18, first[:2])
    assert torch.isfinite(loss)
    loss.backward()
    assert model18.start_proj.weight.grad is not None and torch.isfinite(model18.start_proj.weight.grad).all()
    model18.zero_grad(set_to_none=True)
    del loss
    torch.cuda.empty_cache()
    print('Joint-span real training smoke passed.', flush=True)
    steps = sum((math.ceil(len(batches(Dtrain, fit0, SEED + e)) / GRAD_ACCUM) for e in range(EPOCHS)))
    opt = torch.optim.AdamW([{'params': model18.encoder.parameters(), 'lr': LR}, {'params': [p for n, p in model18.named_parameters() if not n.startswith('encoder.')], 'lr': HEAD_LR}], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.06 * steps)), steps)
    scaler = torch.amp.GradScaler('cuda')
    records = []
    best = -1.0
    for e in range(EPOCHS):
        model18.train()
        groups = batches(Dtrain, fit0, SEED + e)
        chunks = [groups[i:i + GRAD_ACCUM] for i in range(0, len(groups), GRAD_ACCUM)]
        start = time.time()
        losses = []
        for step, block in enumerate(chunks, 1):
            opt.zero_grad(set_to_none=True)
            n = sum(map(len, block))
            for rr in block:
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = loss_for_batch(model18, rr)
                assert torch.isfinite(loss)
                scaler.scale(loss * len(rr) / n).backward()
                losses.append(float(loss.detach()))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model18.parameters(), 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                sched.step()
            if step % 50 == 0 or step == len(chunks):
                print(f'V18 epoch {e + 1} step {step}/{len(chunks)} loss {np.mean(losses[-100:]):.4f} seconds {time.time() - start:.0f}', flush=True)
        s = aggregate_joint(infer_dialogues(model18, Dtrain, hold0, free=True))
        quality = dev_f1(s, train, hold0)
        record = {'epoch': e + 1, 'loss': float(np.mean(losses)), **quality}
        records.append(record)
        print('Train-only dev:', record, flush=True)
        if quality['weak_macro_f1'] > best:
            best = quality['weak_macro_f1']
            tmp = best_path.with_suffix('.tmp')
            torch.save(model18.state_dict(), tmp)
            tmp.replace(best_path)
        pd.DataFrame(records).to_csv(history_path, index=False)
    del opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    model18.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    done_path.write_text(json.dumps({'best_dev': best, 'epochs': EPOCHS, 'best_checkpoint_sha256': sha_file(best_path)}, indent=2))
    print('Selected best epoch using train-only dev:', best)
model18.eval()
for split, df, ds in [('val', val, Dval), ('test', test, Dtest)]:
    path = OUT / f'v18_{split}_joint_scores.csv'
    mpath = path.with_suffix('.json')
    fingerprint = sha_file(best_path)
    if path.exists() and mpath.exists() and (json.loads(mpath.read_text()).get('checkpoint_sha256') == fingerprint):
        print('Reused', path)
        continue
    scores = aggregate_joint(infer_dialogues(model18, ds, sorted(ds), free=True))
    scores['chat_id'] = df.chat_id.to_numpy()[scores.row]
    result = scores[['chat_id', 'price', 'prob', 'none_prob']]
    assert not result.duplicated(['chat_id', 'price']).any() and np.isfinite(result[['prob', 'none_prob']]).all().all()
    result.to_csv(path, index=False, encoding='utf-8')
    mpath.write_text(json.dumps({'checkpoint_sha256': fingerprint, 'data_sha256': DATA_HASHES[split]}, indent=2))
    print(split, 'unique price candidates', len(result), flush=True)

def stable_forward(self, input_ids, attention_mask, buyer):
    """Calculate the joint endpoint head in FP32 to prevent FP16 overflow."""
    h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    with torch.autocast('cuda', enabled=False):
        h = h.float()
        q = self.start_proj(h)
        k = self.end_proj(h)
        u = self.unary(h)
        L = h.shape[1]
        i = torch.arange(L, device=h.device)[:, None]
        delta = torch.arange(SPAN_LEN, device=h.device)[None, :]
        j = i + delta
        j_safe = j.clamp(max=L - 1)
        z = (q[:, :, None, :] * k[:, j_safe, :]).sum(-1) / 8.0
        z = z + u[:, :, 0, None] + u[:, j_safe, 1] + self.length_bias.weight[:, 0][None, None, :]
        null = self.null_head(h[:, 0]).squeeze(-1)
        z = z - null[:, None, None]
        mask = (buyer[:, :, None] >= 0) & (buyer[:, :, None] == buyer[:, j_safe]) & (j < L)[None, :, :]
        return (z.masked_fill(~mask, -10000.0), mask, null)
JointPriceSpan.forward = stable_forward
_original_loss_v20 = loss_for_batch

def stable_loss_v20(model, rr):
    """Retry non-finite batches in FP32."""
    loss = _original_loss_v20(model, rr)
    if torch.isfinite(loss).item():
        return loss
    print('Non-finite FP16 loss. Retrying in FP32.')
    del loss
    with torch.autocast('cuda', enabled=False):
        loss = _original_loss_v20(model, rr)
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f'Non-finite FP32 loss. Batch rows: {rr}')
    return loss
loss_for_batch = stable_loss_v20
gc.collect()
torch.cuda.empty_cache()
print('Numerical stability fix applied')
assert len(Dtrain) == len(train)
assert torch.cuda.is_available()
V18_DIR = WORK / 'v18'
OUT = WORK / 'v20'
OUT.mkdir(parents=True, exist_ok=True)
RUN_SEEDS = (20261220, 20261221)
N_EPOCHS = 2
old_sig = json.loads((V18_DIR / 'training_signature.json').read_text())
assert old_sig['data_sha256'] == DATA_HASHES and old_sig['model'] == MODEL_NAME and (old_sig['revision'] == MODEL_REVISION)
assert old_sig['architecture'] == 'joint_bilinear_span_global_normalization_v1' and old_sig['epochs'] == 2
assert old_sig['max_len'] == MAX_LEN and old_sig['span_len'] == SPAN_LEN and (old_sig['overlap'] == OVERLAP)
assert old_sig['lr'] == LR and old_sig['head_lr'] == HEAD_LR and (old_sig['accum'] == GRAD_ACCUM)
assert old_sig['open_weight'] == OPEN_WEIGHT and old_sig['presence_weight'] == PRESENCE_WEIGHT
assert old_sig['token_budget'] == TOKEN_BUDGET and old_sig['window_budget'] == WINDOW_BUDGET
old_files = {s: V18_DIR / f'v18_{s}_joint_scores.csv' for s in ('val', 'test')}
assert all((p.is_file() for p in old_files.values())), 'Нет сохранённых оценок V18.'
sig = {'model': MODEL_NAME, 'revision': MODEL_REVISION, 'data_sha256': DATA_HASHES, 'v18_signature': old_sig, 'v18_score_sha256': {s: sha_file(p) for s, p in old_files.items()}, 'seeds': list(RUN_SEEDS), 'epochs': N_EPOCHS, 'member_weight': 'equal arithmetic', 'family_weight': 0.25}
sig_path = OUT / 'v20_training_signature.json'
if sig_path.exists():
    assert json.loads(sig_path.read_text()) == sig, 'Different V20 configuration; move previous outputs.'
else:
    sig_path.write_text(json.dumps(sig, indent=2))
del model18
gc.collect()
torch.cuda.empty_cache()
print('GPU free GiB:', round(torch.cuda.mem_get_info()[0] / 2 ** 30, 2), flush=True)

def validate_scores(df, split, path):
    q = pd.read_csv(path, dtype={'chat_id': str, 'price': str}, keep_default_na=False)
    assert list(q) == ['chat_id', 'price', 'prob', 'none_prob']
    assert not q.duplicated(['chat_id', 'price']).any() and np.isfinite(q[['prob', 'none_prob']]).all().all()
    assert ((q[['prob', 'none_prob']] >= 0) & (q[['prob', 'none_prob']] <= 1)).all().all()
    assert set(q.chat_id) <= set(df.loc[df.vertical.isin(WEAK), 'chat_id'])
    g = q.groupby('chat_id')
    assert g.none_prob.nunique().eq(1).all() and np.allclose(g.prob.sum() + g.none_prob.first(), 1, atol=2e-05)
    required = A if split == 'val' else At
    expected = {(df.chat_id.iloc[int(i)], p) for i, p in zip(required.loc[required.v.isin(WEAK), 'row'], required.loc[required.v.isin(WEAK), 'price'])}
    assert expected <= set(zip(q.chat_id, q.price))
    return q
for split, df in [('val', val), ('test', test)]:
    validate_scores(df, split, old_files[split])

def run_member(seed):
    """Train one seeded member using an internal train split and save its scores."""
    dest = OUT / f'seed_{seed}'
    dest.mkdir(exist_ok=True)
    done = dest / 'training_complete.json'
    history_path = dest / 'train_metrics.csv'
    best_path = dest / 'joint_best.pt'
    score_paths = {s: dest / f'{s}_joint_scores.csv' for s in ('val', 'test')}
    strata_train = train.vertical + '__' + train.target.ne(NONE).astype(str)
    tr, dev = next(StratifiedShuffleSplit(n_splits=1, test_size=0.13, random_state=seed).split(train, strata_train))
    assert not set(tr) & set(dev)
    tr = usable_rows(Dtrain, tr)
    dev = dev[train.vertical.iloc[dev].isin(WEAK).to_numpy()]
    assert len(dev) > 0 and (not set(tr) & set(dev))
    split_signature = {'seed': seed, 'fit_rows': len(tr), 'dev_weak_rows': len(dev), 'fit_hash': hashlib.sha256(np.asarray(tr, dtype='<i8').tobytes()).hexdigest(), 'dev_hash': hashlib.sha256(np.asarray(dev, dtype='<i8').tobytes()).hexdigest()}
    split_path = dest / 'split_signature.json'
    if split_path.exists():
        assert json.loads(split_path.read_text()) == split_signature
    else:
        split_path.write_text(json.dumps(split_signature, indent=2))
    if done.exists():
        info = json.loads(done.read_text())
        assert info['seed'] == seed
        if all((p.is_file() for p in score_paths.values())) and info.get('score_sha256'):
            assert all((sha_file(p) == info['score_sha256'][s] for s, p in score_paths.items()))
            for s, df in [('val', val), ('test', test)]:
                validate_scores(df, s, score_paths[s])
            print('Seed', seed, 'completed before; skipping training and inference.', flush=True)
            return info
        assert best_path.is_file() and sha_file(best_path) == info['checkpoint_sha256']
        print('Seed', seed, 'training complete; recover checkpoint for inference.', flush=True)
    seed_all(seed)
    model = JointPriceSpan().to(DEVICE)
    if done.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    else:
        first = batches(Dtrain, tr, seed)[0]
        with torch.autocast('cuda', dtype=torch.float16):
            loss = loss_for_batch(model, first[:2])
        assert torch.isfinite(loss)
        loss.backward()
        assert model.start_proj.weight.grad is not None and torch.isfinite(model.start_proj.weight.grad).all()
        model.zero_grad(set_to_none=True)
        del loss
        torch.cuda.empty_cache()
        nsteps = sum((math.ceil(len(batches(Dtrain, tr, seed + e)) / GRAD_ACCUM) for e in range(N_EPOCHS)))
        optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': LR}, {'params': [p for n, p in model.named_parameters() if not n.startswith('encoder.')], 'lr': HEAD_LR}], weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(0.06 * nsteps)), nsteps)
        grad_scaler = torch.amp.GradScaler('cuda')
        best = -1.0
        best_epoch = 0
        records = []
        for e in range(N_EPOCHS):
            model.train()
            groups = batches(Dtrain, tr, seed + e)
            chunks = [groups[i:i + GRAD_ACCUM] for i in range(0, len(groups), GRAD_ACCUM)]
            start = time.time()
            losses = []
            for step, block in enumerate(chunks, 1):
                optimizer.zero_grad(set_to_none=True)
                n = sum(map(len, block))
                for rr in block:
                    with torch.autocast('cuda', dtype=torch.float16):
                        loss = loss_for_batch(model, rr)
                    assert torch.isfinite(loss)
                    grad_scaler.scale(loss * len(rr) / n).backward()
                    losses.append(float(loss.detach()))
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prev = grad_scaler.get_scale()
                grad_scaler.step(optimizer)
                grad_scaler.update()
                if grad_scaler.get_scale() >= prev:
                    scheduler.step()
                if step % 100 == 0 or step == len(chunks):
                    print(f'V20 seed {seed} epoch {e + 1} {step}/{len(chunks)} loss {np.mean(losses[-100:]):.4f} seconds {time.time() - start:.0f}', flush=True)
            s = aggregate_joint(infer_dialogues(model, Dtrain, dev, free=True))
            quality = dev_f1(s, train, dev)
            record = {'seed': seed, 'epoch': e + 1, 'loss': float(np.mean(losses)), **quality}
            records.append(record)
            print('Train-only dev:', record, flush=True)
            if quality['weak_macro_f1'] > best:
                best = quality['weak_macro_f1']
                best_epoch = e + 1
                tmp = best_path.with_suffix('.tmp')
                torch.save(model.state_dict(), tmp)
                tmp.replace(best_path)
            pd.DataFrame(records).to_csv(history_path, index=False)
        del optimizer, scheduler, grad_scaler
        gc.collect()
        torch.cuda.empty_cache()
        fingerprint = sha_file(best_path)
        info = {'seed': seed, 'best_epoch': best_epoch, 'best_dev': best, 'checkpoint_sha256': fingerprint, 'epochs': N_EPOCHS}
        done.write_text(json.dumps(info, indent=2))
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
        print('Seed', seed, 'chosen epoch', best_epoch, 'weak dev F1', best, flush=True)
    model.eval()
    for split, df, ds in [('val', val, Dval), ('test', test, Dtest)]:
        path = score_paths[split]
        meta_path = path.with_suffix('.json')
        fingerprint = info['checkpoint_sha256']
        if path.exists() and meta_path.exists() and (json.loads(meta_path.read_text()).get('checkpoint_sha256') == fingerprint):
            validate_scores(df, split, path)
            print('Reused', path, flush=True)
            continue
        s = aggregate_joint(infer_dialogues(model, ds, sorted(ds), free=True))
        s['chat_id'] = df.chat_id.to_numpy()[s.row]
        x = s[['chat_id', 'price', 'prob', 'none_prob']]
        tmp = path.with_suffix('.tmp')
        x.to_csv(tmp, index=False, encoding='utf-8')
        tmp.replace(path)
        validate_scores(df, split, path)
        meta_path.write_text(json.dumps({'checkpoint_sha256': fingerprint, 'data_sha256': DATA_HASHES[split]}, indent=2))
        print(seed, split, 'candidates', len(x), flush=True)
    info['score_sha256'] = {s: sha_file(p) for s, p in score_paths.items()}
    done.write_text(json.dumps(info, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return info
member_info = [run_member(s) for s in RUN_SEEDS]
print('Members:', member_info, flush=True)

def blend_members(tables, expected_ids):
    """Average complete distributions, including the NONE probability."""
    expected_ids = pd.Index(expected_ids, dtype=object)
    assert expected_ids.is_unique and len(tables) == 3
    aligned = []
    for q in tables:
        assert not q.duplicated(['chat_id', 'price']).any()
        assert set(q.chat_id) <= set(expected_ids)
        g = q.groupby('chat_id')
        assert g.none_prob.nunique().eq(1).all()
        assert np.allclose(g.prob.sum() + g.none_prob.first(), 1, atol=2e-05)
        p = q.set_index(['chat_id', 'price']).prob
        n = g.none_prob.first().reindex(expected_ids).fillna(1.0)
        aligned.append((p, n))
    union = aligned[0][0].index
    for p, _ in aligned[1:]:
        union = union.union(p.index, sort=False)
    prob = sum((p.reindex(union, fill_value=0.0).to_numpy(float) for p, _ in aligned)) / 3
    none = sum((n.to_numpy(float) for _, n in aligned)) / 3
    result = pd.DataFrame({'chat_id': union.get_level_values(0), 'price': union.get_level_values(1), 'prob': prob})
    result['none_prob'] = result.chat_id.map(pd.Series(none, index=expected_ids))
    assert not result.duplicated(['chat_id', 'price']).any() and np.isfinite(result[['prob', 'none_prob']]).all().all()
    g = result.groupby('chat_id')
    assert np.allclose(g.prob.sum() + g.none_prob.first(), 1, atol=2e-05)
    assert np.allclose(none[~expected_ids.isin(result.chat_id)], 1.0, atol=2e-05)
    return result
for split, df in [('val', val), ('test', test)]:
    tables = [validate_scores(df, split, old_files[split])]
    tables.extend((validate_scores(df, split, OUT / f'seed_{seed}' / f'{split}_joint_scores.csv') for seed in RUN_SEEDS))
    result = blend_members(tables, df.loc[df.vertical.isin(WEAK), 'chat_id'])
    result.to_csv(OUT / f'v20_{split}_joint_scores.csv', index=False, encoding='utf-8')
    print(split, 'individual candidates', [len(t) for t in tables], 'union', len(result), flush=True)
