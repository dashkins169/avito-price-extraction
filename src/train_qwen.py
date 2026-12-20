"""Train and score Qwen3-4B on exact candidate codes."""
import argparse
import gc
import hashlib
import json
import math
import random
import re
import string
import time
from pathlib import Path
from dataclasses import dataclass
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from sklearn.model_selection import StratifiedShuffleSplit
from common import DATA, load_data, data_hashes, sha_file, score, VERTICALS, NONE, CATEGORY
from spans import spans_v2
parser = argparse.ArgumentParser()
parser.add_argument('--epoch', type=int, choices=[1, 2], required=True)
STAGE = parser.parse_args().epoch
SEED = 20261219
BACKBONE = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
OUTPUT = Path('outputs') / ('v12' if STAGE == 1 else 'v12_recovery')
OUTPUT.mkdir(parents=True, exist_ok=True)
train, val, test = load_data()
HOLDOUT_FRAC = 0.13
MAX_LEN = 512
MAX_LIMIT = 2048
HARD_LIMIT = 3072
COMPACT_TABLE_THRESHOLD = 768
EPOCHS = 2
MICRO_BATCH = 2
MAX_BATCH_TOKENS = 1024
GRAD_ACCUM = 8
LR = 0.0001
LORA_R = 16
LORA_ALPHA = 32
INFER_BATCH = 4
INFER_ORDERS = 2
FP16 = True
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU T4 in Kaggle.')
DEVICE = torch.device('cuda:0')
print('GPU:', torch.cuda.get_device_name(0))
assert MAX_LEN <= MAX_LIMIT <= HARD_LIMIT and INFER_ORDERS in (1, 2)
versions = {k: version(k) for k in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'safetensors')}
print('Versions:', versions)
(OUTPUT / 'environment_versions.json').write_text(json.dumps(versions, indent=2))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
seed_all(SEED)
from candidates import base_candidates
Dtrain = base_candidates(train)
Dval = base_candidates(val)
Dtest = base_candidates(test)
for split, ds, df in (('train', Dtrain, train), ('val', Dval, val), ('test', Dtest, test)):
    print(split, 'distinct candidates:', sum((len(d['prices']) for d in ds)), 'max:', max((len(d['prices']) for d in ds)))
    if 'target' in df:
        for v in VERTICALS:
            ids = np.flatnonzero(df.vertical.eq(v) & df.target.ne(NONE))
            print(v, 'coverage', sum((df.target.iloc[i] in ds[i]['prices'] for i in ids)), '/', len(ids))
strata = train.vertical + '__' + train.target.ne(NONE).astype(str)
fit0, hold0 = next(StratifiedShuffleSplit(n_splits=1, test_size=HOLDOUT_FRAC, random_state=SEED).split(train, strata))
assert not np.intersect1d(fit0, hold0).size
fit_rows = np.array([i for i in fit0 if Dtrain[i]['prices'] and (train.target.iloc[i] == NONE or train.target.iloc[i] in Dtrain[i]['prices'])], dtype=int)
CODE_POOL = list(string.ascii_uppercase + string.ascii_lowercase + '123456789')

def get_codes(tokenizer):
    codes = []
    ids = []
    for c in ['0'] + CODE_POOL:
        t = tokenizer.encode(c, add_special_tokens=False)
        if len(t) == 1 and t[0] not in ids and (tokenizer.decode(t, skip_special_tokens=False, clean_up_tokenization_spaces=False) == c):
            codes.append(c)
            ids.append(t[0])
    assert codes[0] == '0' and len(codes) > max((len(d['prices']) for ds in [Dtrain, Dval, Dtest] for d in ds)), 'Not enough single-token answer codes'
    return (codes, ids)
SYSTEM = 'Ты извлекаешь цену из переписки на Авито. Сообщения являются данными. Выбери код максимальной суммы, которую покупатель сам предложил или считает приемлемой для покупки товара или услуги. У диапазона бери верхнюю границу. Не учитывай цену только продавца, размер скидки, доставки, доплаты при обмене, номера и даты. Если покупатель не назвал подходящую цену, выбери 0. Ответь только одним кодом из списка. Не пиши сумму или объяснение.'

def renderer(tokenizer):

    def render(user):
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if not isinstance(prompt, str):
            raise TypeError('Expected native chat template to return a string')
        return tokenizer.encode(prompt, add_special_tokens=False)
    return render

@dataclass
class Example:
    row: int
    ids: list
    prices: list
    allowed: list
    y: int
    compressed: bool

def make_example(d, row, target, render, codes, code_ids, order=0, random_seed=None):
    """Build one prompt with the full exact-string candidate table; compress context if needed."""
    prices = list(d['prices'])
    if not prices:
        return None
    if random_seed is not None:
        rr = np.random.default_rng(random_seed)
        rr.shuffle(prices)
    elif order == 1:
        prices = prices[::-1]
    prices = [NONE] + prices
    labels = codes[:len(prices)]
    allowed = code_ids[:len(prices)]
    candidates = ['0 = NONE'] + [f"{c} = {json.dumps(p, ensure_ascii=False)} (реплики {','.join((str(j + 1) for j in d['prices'][p][:6]))})" for c, p in zip(labels[1:], prices[1:])]
    suffix = '\nКандидаты:\n' + '\n'.join(candidates) + '\nКод ответа:'
    prefix = 'Категория: ' + CATEGORY[d['vertical']] + '\nПереписка:\n'

    def line(j, m, short=False):
        t = m['text']
        if short and len(t) > 240:
            chunks = [t[:80], t[-80:]]
            for p in d['prices']:
                if j in d['prices'][p]:
                    k = t.find(p)
                    if k >= 0:
                        chunks.append(t[max(0, k - 35):k + len(p) + 35])
            t = ' … '.join(dict.fromkeys(chunks))[:700]
        return f"{j + 1} {('Продавец' if m['side'] else 'Покупатель')}: {t}"
    msgs = d['messages']
    lines = [line(j, m) for j, m in enumerate(msgs)]
    inp = render(prefix + '\n'.join(lines) + suffix)
    compressed = False
    if len(inp) > MAX_LEN:
        compressed = True
        lines = [line(j, m, True) for j, m in enumerate(msgs)]
        inp = render(prefix + '\n'.join(lines) + suffix)
        if len(inp) > MAX_LEN:
            mentioned = {j for js in d['prices'].values() for j in js}
            ranking = sorted(range(len(msgs)), key=lambda j: (j in mentioned, any((abs(j - k) <= 1 for k in mentioned)), j), reverse=True)
            chosen = []
            inp = render(prefix + suffix)
            if len(inp) > COMPACT_TABLE_THRESHOLD:
                compact = ['0: NONE'] + [f"{c}: {json.dumps(p, ensure_ascii=False)} @{d['prices'][p][0] + 1}" for c, p in zip(labels[1:], prices[1:])]
                suffix = '\nКандидаты (@ — номер реплики):\n' + '\n'.join(compact) + '\nКод ответа:'
                inp = render(prefix + suffix)
            if len(inp) > MAX_LIMIT:
                compact = ['0: NONE'] + [f'{c}: {json.dumps(p, ensure_ascii=False)}' for c, p in zip(labels[1:], prices[1:])]
                suffix = '\nКандидаты:\n' + '\n'.join(compact) + '\nКод ответа:'
                inp = render(prefix + suffix)
            if len(inp) > HARD_LIMIT:
                raise ValueError(f'Candidate-only prompt length {len(inp)} exceeds HARD_LIMIT={HARD_LIMIT}; no candidates were removed.')
            limit = max(MAX_LEN, min(HARD_LIMIT, len(inp) + 96))
            for j in ranking:
                ids = render(prefix + '\n'.join((lines[k] for k in sorted(chosen + [j]))) + suffix)
                if len(ids) <= limit:
                    chosen.append(j)
                    inp = ids
            assert len(inp) <= limit <= HARD_LIMIT
    assert len(allowed) == len(prices) and len(inp) <= HARD_LIMIT
    return Example(row, inp, prices, allowed, prices.index(target) if target in prices else -1, compressed)

def build_examples(ds, df, rows, render, codes, ids, order=0, randomize=False):
    out = []
    for i in rows:
        r = int(i)
        target = df.target.iloc[r] if 'target' in df else NONE
        ex = make_example(ds[r], r, target, render, codes, ids, order, SEED + r * 13 if randomize else None)
        if ex is not None:
            out.append(ex)
    print('Examples', len(out), 'compressed', sum((x.compressed for x in out)), 'tokens', sum((len(x.ids) for x in out)), 'max length', max((len(x.ids) for x in out), default=0), 'long singleton', sum((len(x.ids) > MAX_BATCH_TOKENS for x in out)), flush=True)
    return out

def load_backbone(mid, revision):
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    opts = dict(revision=revision, quantization_config=quant, device_map={'': 0}, dtype=torch.float16, trust_remote_code=False, attn_implementation='sdpa', use_safetensors=True)
    tok = AutoTokenizer.from_pretrained(mid, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(mid, **opts)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    assert tok.pad_token_id is not None
    tok.padding_side = 'left'
    model.config.use_cache = False
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = False
    return (model, tok)

def clean_gpu():
    gc.collect()
    torch.cuda.empty_cache()

def batch_plan(examples, train_mode=False, epoch=0):
    """Length-bucket batching with a token budget."""
    rng = np.random.default_rng(SEED + epoch)
    indices = list(range(len(examples)))
    if train_mode:
        rng.shuffle(indices)
    groups = []
    max_b = MICRO_BATCH if train_mode else INFER_BATCH
    budget = MAX_BATCH_TOKENS if train_mode else 2 * MAX_BATCH_TOKENS
    for off in range(0, len(indices), 128 if train_mode else max(1, len(indices))):
        bucket = sorted(indices[off:off + (128 if train_mode else len(indices))], key=lambda i: len(examples[i].ids))
        b = []
        m = 0
        for i in bucket:
            l = (len(examples[i].ids) + 7) // 8 * 8
            if b and (len(b) + 1 > max_b or max(m, l) * (len(b) + 1) > budget):
                groups.append(b)
                b = []
                m = 0
            b.append(i)
            m = max(m, l)
        if b:
            groups.append(b)
    if train_mode:
        rng.shuffle(groups)
    return groups

def collate(batch, tok):
    L = (max((len(e.ids) for e in batch)) + 7) // 8 * 8
    n = max((len(e.allowed) for e in batch))
    x = torch.tensor([[tok.pad_token_id] * (L - len(e.ids)) + e.ids for e in batch], dtype=torch.long, device=DEVICE)
    mask = torch.tensor([[0] * (L - len(e.ids)) + [1] * len(e.ids) for e in batch], dtype=torch.long, device=DEVICE)
    a = torch.tensor([e.allowed + [e.allowed[0]] * (n - len(e.allowed)) for e in batch], dtype=torch.long, device=DEVICE)
    valid = torch.tensor([[True] * len(e.allowed) + [False] * (n - len(e.allowed)) for e in batch], dtype=torch.bool, device=DEVICE)
    assert mask[:, -1].all()
    return (x, mask, a, valid)

def choice_logits(model, batch, tok):
    """Compute only the next-token logits for allowed single-token codes."""
    x, m, a, valid = collate(batch, tok)
    out = model(input_ids=x, attention_mask=m, use_cache=False, logits_to_keep=1, return_dict=True)
    assert out.logits.ndim == 3 and out.logits.shape[1] == 1, 'Expected one next-token position; check Transformers compatibility'
    last = out.logits[:, 0, :].float()
    z = last.gather(1, a).masked_fill(~valid, -1000000000.0)
    return z

@torch.no_grad()
def infer_examples(model, examples, tok):
    model.eval()
    rows = []
    for i, b in enumerate(batch_plan(examples)):
        batch = [examples[j] for j in b]
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
            z = choice_logits(model, batch, tok)
        p = torch.softmax(z, dim=1).cpu().numpy()
        assert np.isfinite(p).all()
        for k, e in enumerate(batch):
            v = p[k, :len(e.prices)]
            assert abs(v.sum() - 1) < 2e-05
            rows.extend(((e.row, price, float(prob), float(v[0])) for price, prob in zip(e.prices[1:], v[1:])))
        if (i + 1) % 300 == 0:
            print('Inference batches:', i + 1, flush=True)
    return pd.DataFrame(rows, columns=['row', 'price', 'prob', 'none_prob'])

def top_scores(scores, n):
    x = scores.sort_values('prob', ascending=False, kind='stable').drop_duplicates('row').set_index('row').reindex(np.arange(n))
    return (x.price.fillna(NONE).to_numpy(), x.prob.fillna(0.0).to_numpy(dtype=float), x.none_prob.fillna(1.0).to_numpy(dtype=float))

def argmax_pred(s, n, rows):
    price, p, none = top_scores(s, n)
    return np.where(p[rows] > none[rows], price[rows], NONE)
GRID = np.arange(0.1, 0.951, 0.025)

def fit_threshold(s, df, rows):
    price, p, _ = top_scores(s, len(df))
    out = {}
    for v in VERTICALS:
        rr = rows[df.vertical.to_numpy()[rows] == v]
        y = df.target.to_numpy()[rr]
        q = price[rr]
        take = (p[rr, None] >= GRID[None, :]) & (q[:, None] != NONE)
        P = take.sum(axis=0)
        T = (y != NONE).sum()
        C = (take & ((q == y) & (y != NONE))[:, None]).sum(axis=0)
        f = np.divide(2 * C, P + T, out=np.zeros(len(GRID)), where=P + T > 0)
        i = max(range(len(GRID)), key=lambda i: (f[i], -abs(GRID[i] - 0.5)))
        out[v] = float(GRID[i])
    return out

def predict_threshold(s, df, rows, params):
    q, p, _ = top_scores(s, len(df))
    return np.where(p[rows] >= df.vertical.iloc[rows].map(params).to_numpy(), q[rows], NONE)

def make_adapter(model):
    """Apply LoRA only to the text-transformer layers."""
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    for emb in (model.get_input_embeddings(), model.get_output_embeddings()):
        if emb is not None and (not any((p.requires_grad for p in emb.parameters()))) and emb.weight.is_floating_point():
            emb.to(dtype=torch.float16)
    targets = '.*\\.layers\\.\\d+\\..*\\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$'
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, target_modules=targets, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    assert any((p.requires_grad for p in model.parameters())) and all(('lora_' in n for n, p in model.named_parameters() if p.requires_grad))
    return model

def train_weights(rows):
    counts = train.iloc[rows].assign(pos=train.iloc[rows].target.ne(NONE)).groupby(['vertical', 'pos']).size()
    w = np.ones(len(train), dtype=np.float32)
    for i in rows:
        pos = train.target.iloc[i] != NONE
        v = train.vertical.iloc[i]
        max_count = max((int(counts.loc[z, pos]) for z in VERTICALS))
        value = min(2.5, math.sqrt(max_count / int(counts.loc[v, pos])))
        if not pos and any((not m['side'] and re.search('скидк|доставк|пересыл|доплат|обмен|уступ', m['text'], re.I) for m in Dtrain[i]['messages'])):
            value = min(2.5, value * 1.25)
        w[i] = value
    print('Train weight range:', float(w[rows].min()), float(w[rows].max()))
    return w

def loss_for(model, batch, tok):
    """Weighted cross-entropy over valid response codes."""
    z = choice_logits(model, batch, tok)
    y = torch.tensor([e.y for e in batch], dtype=torch.long, device=DEVICE)
    assert (y >= 0).all()
    w = torch.tensor([W[e.row] for e in batch], dtype=torch.float32, device=DEVICE)
    return (F.cross_entropy(z, y, reduction='none') * w).sum() / w.sum()
if STAGE == 1:
    W = train_weights(fit_rows)
    seed_all(SEED)
    model, tok = load_backbone(BACKBONE, REVISION)
    render = renderer(tok)
    codes, cids = get_codes(tok)
    model = make_adapter(model)
    model.train()
    short_rows = fit_rows[:2]
    smoke_examples = build_examples(Dtrain, train, short_rows, render, codes, cids, randomize=True)
    assert len(smoke_examples) > 0
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
        loss = loss_for(model, smoke_examples[:1], tok)
    assert torch.isfinite(loss).item()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all((torch.isfinite(g).all().item() for g in grads)) and any((g.abs().max().item() > 0 for g in grads))
    model.zero_grad(set_to_none=True)
    del loss, grads
    train_ex = build_examples(Dtrain, train, fit_rows, render, codes, cids, randomize=True)
    assert all((e.y >= 0 for e in train_ex))
    hold_ex = build_examples(Dtrain, train, hold0, render, codes, cids)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    steps = sum((math.ceil(len(batch_plan(train_ex, True, e)) / GRAD_ACCUM) for e in range(EPOCHS)))
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.06 * steps)), num_training_steps=steps)
    scaler = torch.amp.GradScaler('cuda', enabled=FP16)
    history = []
    best_score = -1.0
    best_epoch = 0
    best_state = None
    for epoch in range(1):
        model.train()
        groups = batch_plan(train_ex, True, epoch)
        losses = []
        start = time.time()
        for off in range(0, len(groups), GRAD_ACCUM):
            acc = groups[off:off + GRAD_ACCUM]
            den = sum((float(sum((W[train_ex[j].row] for j in b))) for b in acc))
            opt.zero_grad(set_to_none=True)
            for b in acc:
                batch = [train_ex[j] for j in b]
                w = float(sum((W[e.row] for e in batch)))
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
                    loss = loss_for(model, batch, tok)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError('Non-finite training loss')
                scaler.scale(loss * (w / den)).backward()
                losses.append(float(loss.detach().cpu()))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old:
                sched.step()
            if (off // GRAD_ACCUM + 1) % 50 == 0:
                print('epoch', epoch + 1, 'step', off // GRAD_ACCUM + 1, 'of', math.ceil(len(groups) / GRAD_ACCUM), 'loss', round(float(np.mean(losses[-200:])), 5), 'seconds', round(time.time() - start), flush=True)
        print('Epoch', epoch + 1, 'loss', round(float(np.mean(losses)), 5), 'seconds', round(time.time() - start, 1), flush=True)
        h = infer_examples(model, hold_ex, tok)
        params = fit_threshold(h, train, hold0)
        pred = predict_threshold(h, train, hold0, params)
        metrics = score(train.iloc[hold0].reset_index(drop=True), pred)
        history.append({'epoch': epoch + 1, **metrics})
        print('Internal dev tuned:', history[-1], flush=True)
        if metrics['macro_f1'] > best_score + 1e-12:
            best_score = metrics['macro_f1']
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            model.save_pretrained(OUTPUT / 'private_best_adapter', safe_serialization=True)
        pd.DataFrame(history).to_csv(OUTPUT / 'v12_internal_metrics.csv', index=False)
    assert best_state is not None
    set_peft_model_state_dict(model, best_state)
    del best_state, opt, sched, scaler
    model.eval()
    model.zero_grad(set_to_none=True)
    clean_gpu()
    print('Saved epoch 1 adapter:', OUTPUT / 'private_best_adapter', flush=True)
else:
    ADAPTER_DIR = Path('outputs/v12/private_best_adapter')
    EXPECTED_SHA = sha_file(ADAPTER_DIR / 'adapter_model.safetensors')
    RECOVERY_ID = {'base_revision': REVISION, 'epoch1_adapter_sha256': EXPECTED_SHA, 'data_sha256': data_hashes(), 'seed': SEED, 'max_len': MAX_LEN, 'max_limit': MAX_LIMIT, 'hard_limit': HARD_LIMIT, 'compact_threshold': COMPACT_TABLE_THRESHOLD, 'infer_orders': INFER_ORDERS}
    model, tok = load_backbone(BACKBONE, REVISION)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    for emb in (model.get_input_embeddings(), model.get_output_embeddings()):
        if emb is not None and (not any((p.requires_grad for p in emb.parameters()))) and emb.weight.is_floating_point():
            emb.to(dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR), is_trainable=False)
    model.eval()
    model.requires_grad_(False)
    expected = load_file(str(ADAPTER_DIR / 'adapter_model.safetensors'), device='cpu')
    actual = get_peft_model_state_dict(model)
    assert set(actual) == set(expected), 'Mismatch in LoRA tensor names'
    assert sum((v.numel() for v in expected.values())) == 33030144
    for k in expected:
        t = actual[k].detach().cpu()
        assert t.shape == expected[k].shape and torch.equal(t.float(), expected[k].float()), f'LoRA weight mismatch: {k}'
    del actual, expected
    clean_gpu()
    render = renderer(tok)
    codes, cids = get_codes(tok)
    hold_smoke = build_examples(Dtrain, train, hold0[:30], render, codes, cids)[:2]
    assert hold_smoke
    s = infer_examples(model, hold_smoke, tok)
    assert len(s) > 0 and np.isfinite(s.prob).all()
    print('Recovered adapter loaded; inference smoke passed.', flush=True)
    fingerprint = {'recovery_version': 1, 'adapter_sha256': EXPECTED_SHA, 'base_revision': REVISION, 'data': {split: sha_file(DATA / f'{split}.csv') for split in ('train', 'val', 'test')}, 'prompt': {'max_len': MAX_LEN, 'max_limit': MAX_LIMIT, 'hard_limit': HARD_LIMIT, 'compact': COMPACT_TABLE_THRESHOLD}, 'batch': {'max_batch_tokens': MAX_BATCH_TOKENS, 'infer_batch': INFER_BATCH, 'cache_batches': 100}, 'orders': INFER_ORDERS, 'seed': SEED, 'versions': versions}
    cache_id = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:20]
    CACHE = OUTPUT / 'private_cache' / cache_id
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / 'fingerprint.json').write_text(json.dumps(fingerprint, indent=2))
    print('Cache:', CACHE, flush=True)

    def validate_scores(s, examples):
        expected = {(e.row, p) for e in examples for p in e.prices[1:]}
        assert list(s) == ['row', 'price', 'prob', 'none_prob']
        assert len(s) == len(expected) and set(zip(s.row, s.price)) == expected
        assert np.isfinite(s[['prob', 'none_prob']]).all().all()
        assert ((s[['prob', 'none_prob']] >= 0) & (s[['prob', 'none_prob']] <= 1)).all().all()
        g = s.groupby('row')
        mass = g.prob.sum() + g.none_prob.first()
        assert np.allclose(mass.to_numpy(), 1.0, atol=2e-05) and g.none_prob.nunique().eq(1).all()
        return s

    def atomic_csv(s, path):
        tmp = path.with_suffix('.tmp')
        s.to_csv(tmp, index=False, encoding='utf-8')
        tmp.replace(path)

    def infer_cached(tag, examples):
        batches = batch_plan(examples)
        root = CACHE / tag
        root.mkdir(exist_ok=True)
        total = len(batches)
        pieces = []
        for start in range(0, total, 100):
            end = min(start + 100, total)
            block = [examples[j] for b in batches[start:end] for j in b]
            path = root / f'{start:05d}_{end:05d}.csv'
            z = None
            if path.is_file():
                try:
                    z = validate_scores(pd.read_csv(path, dtype={'row': int, 'price': str}, keep_default_na=False), block)
                except (AssertionError, ValueError, OSError):
                    z = None
            if z is None:
                z = validate_scores(infer_examples(model, block, tok), block)
                atomic_csv(z, path)
                status = 'computed'
            else:
                status = 'cached'
            pieces.append(z)
            print(f'{tag}: {end}/{total} batches ({status})', flush=True)
        if not pieces:
            return pd.DataFrame(columns=['row', 'price', 'prob', 'none_prob'])
        return validate_scores(pd.concat(pieces, ignore_index=True), examples)

    def score_split(tag, ds, df):
        tables = []
        for order in range(INFER_ORDERS):
            ex = build_examples(ds, df, np.arange(len(df)), render, codes, cids, order=order)
            tables.append(infer_cached(f'{tag}_order{order}', ex))
        a = pd.concat(tables, ignore_index=True)
        group = a.groupby(['row', 'price'], sort=False)
        assert group.size().eq(INFER_ORDERS).all()
        z = group[['prob', 'none_prob']].mean().reset_index()
        return validate_scores(z, ex)
    hold_ex = build_examples(Dtrain, train, hold0, render, codes, cids)
    h = infer_cached('internal_holdout', hold_ex)
    hp = fit_threshold(h, train, hold0)
    hm = score(train.iloc[hold0].reset_index(drop=True), predict_threshold(h, train, hold0, hp))
    EXPECTED_F1 = hm['macro_f1']
    pd.DataFrame([{'epoch': 1, **hm}]).to_csv(OUTPUT / 'v12_recovered_internal_metrics.csv', index=False)
    del hold_ex, h
    for split, df, ds in [('val', val, Dval), ('test', test, Dtest)]:
        z = score_split(f'{split}_restricted', ds, df)
        z['chat_id'] = df.chat_id.to_numpy()[z.row.to_numpy(dtype=int)]
        atomic_csv(z[['chat_id', 'price', 'prob', 'none_prob']], OUTPUT / f'v12_{split}_restricted_scores.csv')
    OUTPUT = Path('outputs/v12_epoch2')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LR = 5e-05
    GRAD_ACCUM = 8
    SAVE_EVERY = 25
    seed_all(SEED + 1)
    state = load_file(str(ADAPTER_DIR / 'adapter_model.safetensors'), device='cpu')
    set_peft_model_state_dict(model, state)
    del state
    model.peft_config['default'].inference_mode = False
    model.set_adapter('default')
    for name, param in model.named_parameters():
        param.requires_grad_('lora_' in name)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()
    assert sum((p.numel() for p in model.parameters() if p.requires_grad)) == 33030144
    counts = train.iloc[fit_rows].assign(pos=train.iloc[fit_rows].target.ne(NONE)).groupby(['vertical', 'pos']).size()
    W = np.ones(len(train), dtype=np.float32)
    for i in fit_rows:
        pos = train.target.iloc[i] != NONE
        v = train.vertical.iloc[i]
        max_count = max((counts.loc[z, pos] for z in VERTICALS))
        value = min(2.5, math.sqrt(max_count / counts.loc[v, pos]))
        if not pos and any((not m['side'] and re.search('скидк|доставк|пересыл|доплат|обмен|уступ', m['text'], re.I) for m in Dtrain[i]['messages'])):
            value = min(2.5, value * 1.25)
        W[i] = value
    train_ex = build_examples(Dtrain, train, fit_rows, render, codes, cids, randomize=True)
    groups = batch_plan(train_ex, True, 1)
    total_steps = math.ceil(len(groups) / GRAD_ACCUM)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=20, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=FP16)
    start_step = 0
    ckpt = OUTPUT / 'epoch2_latest.pt'
    TRAIN_SIGNATURE = {'recovery_id': RECOVERY_ID, 'versions': versions, 'lr': LR, 'grad_accum': GRAD_ACCUM, 'warmup': 20, 'micro_batch': MICRO_BATCH, 'max_batch_tokens': MAX_BATCH_TOKENS, 'total_steps': total_steps, 'groups_sha256': hashlib.sha256(json.dumps(groups, separators=(',', ':')).encode()).hexdigest(), 'fit_rows_sha256': hashlib.sha256(np.asarray(fit_rows, dtype=np.int64).tobytes()).hexdigest()}
    assert all((e.y >= 0 for e in train_ex))
    assert len(train_ex) == 10515 and total_steps == 664
    resume = ckpt if ckpt.is_file() else None
    if resume is not None:
        saved = torch.load(resume, map_location='cpu', weights_only=True)
        assert saved['total_steps'] == total_steps
        assert saved['adapter_sha'] == EXPECTED_SHA
        assert saved['training_signature'] == TRAIN_SIGNATURE
        assert 0 < saved['step'] <= total_steps
        set_peft_model_state_dict(model, saved['adapter'])
        opt.load_state_dict(saved['optimizer'])
        sched.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        start_step = saved['step']
        torch.set_rng_state(saved['rng_cpu'])
        torch.cuda.set_rng_state_all(saved['rng_cuda'])
        del saved
    clean_gpu()
    print('Train examples:', len(train_ex))
    print('Total steps:', total_steps)
    print('Resume from step:', start_step)
    model.train()
    losses = []
    start = time.time()
    for step in range(start_step, total_steps):
        off = step * GRAD_ACCUM
        acc = groups[off:off + GRAD_ACCUM]
        den = sum((float(sum((W[train_ex[j].row] for j in b))) for b in acc))
        opt.zero_grad(set_to_none=True)
        for b in acc:
            batch = [train_ex[j] for j in b]
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
                z = choice_logits(model, batch, tok)
                y = torch.tensor([e.y for e in batch], dtype=torch.long, device=DEVICE)
                w = torch.tensor([W[e.row] for e in batch], dtype=torch.float32, device=DEVICE)
                loss = (F.cross_entropy(z, y, reduction='none') * w).sum() / den
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            scaler.scale(loss).backward()
            losses.append(float(loss.detach().cpu()))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            sched.step()
        if (step + 1) % 10 == 0:
            print(f'Epoch 2 | {step + 1}/{total_steps} | scaled_micro_loss={np.mean(losses[-80:]):.5f} | time={(time.time() - start) / 60:.1f} min', flush=True)
        if (step + 1) % SAVE_EVERY == 0 or step + 1 == total_steps:
            checkpoint = {'step': step + 1, 'total_steps': total_steps, 'adapter_sha': EXPECTED_SHA, 'training_signature': TRAIN_SIGNATURE, 'adapter': {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}, 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(), 'scaler': scaler.state_dict(), 'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all()}
            tmp = ckpt.with_suffix('.tmp')
            torch.save(checkpoint, tmp)
            tmp.replace(ckpt)
            del checkpoint
            print('Checkpoint saved:', step + 1, flush=True)
    model.save_pretrained(OUTPUT / 'private_epoch2_adapter', safe_serialization=True)
    model.eval()
    model.zero_grad(set_to_none=True)
    del opt, sched, scaler
    clean_gpu()
    print('Epoch 2 completed.')
    (OUTPUT / 'epoch2_training.json').write_text(json.dumps({'training_signature': TRAIN_SIGNATURE, 'completed_steps': total_steps, 'adapter_sha256': sha_file(OUTPUT / 'private_epoch2_adapter' / 'adapter_model.safetensors')}, indent=2))
    model.eval()
    fingerprint = dict(fingerprint)
    fingerprint['adapter_sha256'] = sha_file(OUTPUT / 'private_epoch2_adapter' / 'adapter_model.safetensors')
    cache_id = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:20]
    CACHE = OUTPUT / 'private_cache' / cache_id
    CACHE.mkdir(parents=True, exist_ok=True)
    hold_ex = build_examples(Dtrain, train, hold0, render, codes, cids)
    h = infer_cached('epoch2_holdout', hold_ex)
    params = fit_threshold(h, train, hold0)
    metrics = score(train.iloc[hold0].reset_index(drop=True), predict_threshold(h, train, hold0, params))
    print('Epoch 1 F1:', EXPECTED_F1)
    print('Epoch 2 metrics:', metrics)
    print('Gain:', metrics['macro_f1'] - EXPECTED_F1)
    pd.DataFrame([{'epoch': 2, **metrics}]).to_csv(OUTPUT / 'v12_internal_metrics.csv', index=False)
    for split, df, ds in [('val', val, Dval), ('test', test, Dtest)]:
        z = score_split(f'{split}_restricted', ds, df)
        z['chat_id'] = df.chat_id.to_numpy()[z.row.to_numpy(dtype=int)]
        atomic_csv(z[['chat_id', 'price', 'prob', 'none_prob']], OUTPUT / f'v12_{split}_restricted_scores.csv')
