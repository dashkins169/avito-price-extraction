"""Train the two RuBERT candidate rankers."""
import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from common import load_data, score, VERTICALS
parser = argparse.ArgumentParser()
parser.add_argument('--version', type=int, choices=[4, 6], required=True)
VERSION = parser.parse_args().version
SEED = 42 if VERSION == 4 else 2026
train, val, test = load_data()
from candidates import candidates, coverage, MARK_START, MARK_END
c_train = candidates(train)
c_val = candidates(val)
c_test = candidates(test)
print('Candidates:', len(c_train), len(c_val), len(c_test))
print('Train coverage:', coverage(train, c_train))
print('Validation coverage:', coverage(val, c_val))
train_groups = {int(k): g.index.to_numpy(dtype=int) for k, g in c_train.groupby('row', sort=False)}
fit_rows = np.array([i for i, idx in train_groups.items() if train.target.iloc[i] == 'NONE' or c_train.y.iloc[idx].any()], dtype=int)
print('Training dialogues containing usable candidates:', len(fit_rows))
from sklearn.model_selection import train_test_split
from scipy.special import logsumexp
if VERSION == 4:
    strata = train.vertical + '__' + train.target.ne('NONE').astype(str)
    fit_chat, calibration_chat = train_test_split(np.arange(len(train)), test_size=0.12, random_state=SEED, stratify=strata)
    fit_chat = np.intersect1d(fit_chat, fit_rows)
    calibration_set = set(calibration_chat)
    calibration_indices = np.flatnonzero(c_train.row.isin(calibration_set).to_numpy())
    calibration_df = train.iloc[calibration_chat].reset_index(drop=True)
    print('Fit chats with candidates:', len(fit_chat), 'Internal calibration chats:', len(calibration_chat))
else:
    fit_chat = fit_rows.copy()
    print('Fit chats with candidates:', len(fit_chat))

def best_table(c, logits, n_dialogues):
    """Combine repeated occurrences using log-sum-exp; zero is the NONE logit."""
    p = np.full(n_dialogues, 'NONE', dtype=object)
    confidence = np.zeros(n_dialogues, dtype=float)
    null_prob = np.ones(n_dialogues, dtype=float)
    tmp = c[['row', 'price']].copy()
    tmp['logit'] = np.asarray(logits, dtype=float)
    assert np.isfinite(tmp.logit).all()
    for i, g in tmp.groupby('row', sort=False):
        mass = g.groupby('price', sort=False).logit.agg(lambda x: logsumexp(x.to_numpy()))
        raw = mass.idxmax()
        denominator = np.logaddexp(0.0, logsumexp(mass.to_numpy()))
        p[int(i)] = raw
        confidence[int(i)] = np.exp(float(mass.loc[raw]) - denominator)
        null_prob[int(i)] = np.exp(-denominator)
    return pd.DataFrame({'price': p, 'prob': confidence, 'none_prob': null_prob})

def predict(best, df, thresholds):
    return np.where(best.prob.to_numpy() >= df.vertical.map(thresholds).to_numpy(), best.price.to_numpy(), 'NONE')

def tune(best, df):
    thresholds = {}
    grid = np.arange(0.1, 0.951, 0.025)
    for v in VERTICALS:
        mask = df.vertical.eq(v).to_numpy()
        b = best.loc[mask]
        t = df.target.to_numpy()[mask]
        T = np.sum(t != 'NONE')
        values = []
        for th in grid:
            p = np.where(b.prob.to_numpy() >= th, b.price.to_numpy(), 'NONE')
            P = np.sum(p != 'NONE')
            C = np.sum((p == t) & (t != 'NONE'))
            values.append(2 * C / (T + P) if T + P else 0.0)
        thresholds[v] = float(grid[max(range(len(grid)), key=lambda i: (values[i], -abs(grid[i] - 0.5)))])
    return thresholds

def group_batches(chat_rows, epoch=0, budget=64, max_group=48):
    """Batch complete dialogue groups for listwise optimization."""
    rng = np.random.default_rng(SEED + epoch)
    batch = []
    size = 0
    for i in rng.permutation(chat_rows):
        idx = train_groups[int(i)]
        if len(idx) > max_group:
            labels = c_train.y.to_numpy()[idx]
            gold = idx[labels == 1]
            others = idx[labels == 0]
            if len(gold) > max_group:
                gold = rng.choice(gold, max_group, replace=False)
            keep = min(len(others), max_group - len(gold))
            idx = np.sort(np.concatenate([gold, rng.choice(others, keep, replace=False)]))
        if batch and size + len(idx) > budget:
            yield batch
            batch = []
            size = 0
        batch.append((int(i), idx))
        size += len(idx)
    if batch:
        yield batch
for batch in group_batches(fit_chat, 0):
    assert sum((len(idx) for _, idx in batch)) <= 64
    for i, idx in batch:
        if train.target.iloc[i] != 'NONE':
            assert c_train.y.iloc[idx].any()
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Kaggle: Settings / Accelerator / GPU T4, then Run All.')
torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda')
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__)
MODEL_NAME = 'cointegrated/rubert-base-cased-nli-threeway'
MODEL_REVISION = '920cbb52ef830e94461bf141ec2119979b6049e2'
MAX_LEN = 320
MAX_FIRST = 144
BATCH_CANDIDATES = 24
MAX_GROUP = 24
INFER_BATCH = 40
EPOCHS = 4 if VERSION == 4 else 2
PATIENCE = 2
LR = 2e-05
GRAD_ACCUM = 2
GRADIENT_CHECKPOINTING = False
FP16 = True
if MAX_GROUP > BATCH_CANDIDATES:
    raise ValueError('MAX_GROUP must not exceed BATCH_CANDIDATES.')
OUTPUT = Path('outputs') / f'v{VERSION}'
OUTPUT.mkdir(parents=True, exist_ok=True)
CHECKPOINT = OUTPUT / ('rubert_v4_best' if VERSION == 4 else 'rubert_v6_final')
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=False)
config = AutoConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=False)
config.num_labels = 1
if VERSION == 6:
    config.problem_type = 'regression'
config.id2label = {0: 'price_score'}
config.label2id = {'price_score': 0}
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, config=config, ignore_mismatched_sizes=True, use_safetensors=True, trust_remote_code=False)
tokenizer.add_special_tokens({'additional_special_tokens': [MARK_START, MARK_END]})
model.resize_token_embeddings(len(tokenizer))
if GRADIENT_CHECKPOINTING:
    model.gradient_checkpointing_enable()
model.to(DEVICE)
print('Model:', MODEL_NAME, 'revision:', getattr(model.config, '_commit_hash', None))
print('Parameters:', sum((p.numel() for p in model.parameters())))

def encode(c):
    """Keep the marked occurrence and prioritize its nearest context."""
    result = []
    extra = 3
    for start in range(0, len(c), 1024):
        chunk = c.iloc[start:start + 1024]
        first = tokenizer(chunk['query'].tolist(), add_special_tokens=False, truncation=True, max_length=MAX_FIRST, return_attention_mask=False)['input_ids']
        second = tokenizer(chunk['context'].tolist(), add_special_tokens=False, truncation=True, max_length=MAX_LEN - extra, return_attention_mask=False)['input_ids']
        for a, b in zip(first, second):
            a = a[:MAX_LEN - extra]
            b = b[:max(0, MAX_LEN - extra - len(a))]
            ids = [tokenizer.cls_token_id] + a + [tokenizer.sep_token_id] + b + [tokenizer.sep_token_id]
            item = {'input_ids': ids, 'attention_mask': [1] * len(ids)}
            if 'token_type_ids' in tokenizer.model_input_names:
                item['token_type_ids'] = [0] * (len(a) + 2) + [1] * (len(b) + 1)
            result.append(item)
    return result
enc_train = encode(c_train)
enc_val = encode(c_val)
enc_test = encode(c_test)
assert all((len(x['input_ids']) <= MAX_LEN for x in enc_train))
marker_id = tokenizer.convert_tokens_to_ids(MARK_START)
assert all((marker_id in x['input_ids'] for x in enc_train))
print('Tokenization finished:', len(enc_train), len(enc_val), len(enc_test))

def make_batch(enc, indices):
    items = [enc[int(i)] for i in indices]
    length = (max((len(x['input_ids']) for x in items)) + 7) // 8 * 8
    b = {}
    for k in items[0]:
        pad = tokenizer.pad_token_id if k == 'input_ids' else 0
        b[k] = torch.tensor([x[k] + [pad] * (length - len(x[k])) for x in items], dtype=torch.long, device=DEVICE)
    return b

@torch.no_grad()
def infer(enc, indices=None):
    if indices is None:
        indices = np.arange(len(enc))
    model.eval()
    preds = []
    for start in range(0, len(indices), INFER_BATCH):
        batch = make_batch(enc, indices[start:start + INFER_BATCH])
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
            logits = model(**batch).logits.reshape(-1)
        preds.append(logits.float().cpu().numpy())
    return np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)
y_train = c_train.y.to_numpy()
vertical_train = train.vertical.to_numpy()
positive_train = train.target.ne('NONE').to_numpy()
if VERSION == 6:
    pos_counts = train.loc[fit_chat].groupby('vertical').target.agg(lambda x: x.ne('NONE').sum()).reindex(VERTICALS)
    assert pos_counts.gt(0).all()
    positive_weights = np.sqrt(pos_counts.max() / pos_counts).clip(upper=2.0).to_dict()
    HARD_NEGATIVE = re.compile('скидк|скидоч|доставк|пересыл|доплат|обмен|уступ(?:и|к|ч)', re.I)
    row_weight = np.ones(len(train), dtype=np.float32)
    for i in fit_chat:
        if positive_train[i]:
            row_weight[i] = positive_weights[vertical_train[i]]
        elif any((not m['side'] and HARD_NEGATIVE.search(m['text']) for m in json.loads(train.payload.iloc[i]))):
            row_weight[i] = 1.25
    print('Positive weights:', positive_weights, 'hard-negative dialogues:', int(np.sum((row_weight == 1.25) & ~positive_train)))
else:
    row_weight = np.where((vertical_train == 'Services') & positive_train, 1.5, 1.0).astype(np.float32)

def listwise_loss(logits, groups):
    """Marginal likelihood of all occurrences of the labeled price, or NONE."""
    losses = []
    weights = []
    offset = 0
    for row, idx in groups:
        length = len(idx)
        s = logits[offset:offset + length].float()
        offset += length
        full = torch.cat([s, s.new_zeros(1)])
        denom = torch.logsumexp(full, dim=0)
        gold = np.flatnonzero(y_train[idx] == 1)
        if len(gold):
            loss = denom - torch.logsumexp(s[torch.as_tensor(gold, device=s.device)], dim=0)
        else:
            assert not positive_train[row], 'Positive chat without a gold candidate'
            loss = denom
        losses.append(loss)
        weights.append(float(row_weight[row]))
    w = logits.new_tensor(weights, dtype=torch.float32)
    return (torch.stack(losses) * w).sum() / w.sum()
smoke_groups = next(group_batches(fit_chat, 0, BATCH_CANDIDATES, MAX_GROUP))
smoke_idx = np.concatenate([idx for _, idx in smoke_groups])
model.train()
with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
    smoke_logits = model(**make_batch(enc_train, smoke_idx)).logits.reshape(-1)
    smoke_loss = listwise_loss(smoke_logits, smoke_groups)
assert torch.isfinite(smoke_loss).item()
print('Smoke loss:', float(smoke_loss.detach().cpu()))
del smoke_logits, smoke_loss
torch.cuda.empty_cache()
from itertools import islice

def group_weight(groups):
    return sum((float(row_weight[row]) for row, _ in groups))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = sum((math.ceil(sum((1 for _ in group_batches(fit_chat, e, BATCH_CANDIDATES, MAX_GROUP))) / GRAD_ACCUM) for e in range(EPOCHS)))
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(total_steps * 0.08)), num_training_steps=total_steps)
scaler = torch.amp.GradScaler('cuda', enabled=FP16) if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler') else torch.cuda.amp.GradScaler(enabled=FP16)
history = []
best_score = -1.0
best_epoch = 0
best_internal_thresholds = None
bad = 0
for epoch in range(EPOCHS):
    start = time.time()
    model.train()
    losses = []
    batches = iter(group_batches(fit_chat, epoch, BATCH_CANDIDATES, MAX_GROUP))
    step = 0
    while True:
        accumulation = list(islice(batches, GRAD_ACCUM))
        if not accumulation:
            break
        optimizer.zero_grad(set_to_none=True)
        total_weight = sum((group_weight(groups) for groups in accumulation))
        for groups in accumulation:
            ids = np.concatenate([idx for _, idx in groups])
            batch = make_batch(enc_train, ids)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
                logits = model(**batch).logits.reshape(-1)
                loss = listwise_loss(logits, groups)
                scaled_loss = loss * (group_weight(groups) / total_weight)
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Non-finite training loss')
            scaler.scale(scaled_loss).backward()
            losses.append(float(loss.detach().cpu()))
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        step += 1
        if step % 100 == 0:
            print(f'epoch={epoch + 1} optimizer_step={step} loss={np.mean(losses[-200:]):.4f}')
    if VERSION == 4:
        internal_logits = infer(enc_train, calibration_indices)
        internal_full = best_table(c_train.iloc[calibration_indices], internal_logits, len(train))
        internal_best = internal_full.iloc[calibration_chat].reset_index(drop=True)
        th = tune(internal_best, calibration_df)
        metrics = score(calibration_df, predict(internal_best, calibration_df, th))
        record = {'epoch': epoch + 1, 'loss': float(np.mean(losses)), 'seconds': round(time.time() - start, 1), **metrics}
        history.append(record)
        print(record)
        if metrics['macro_f1'] > best_score + 1e-05:
            best_score = metrics['macro_f1']
            best_epoch = epoch + 1
            best_internal_thresholds = th.copy()
            CHECKPOINT.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(CHECKPOINT, safe_serialization=True)
            tokenizer.save_pretrained(CHECKPOINT)
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    else:
        record = {'epoch': epoch + 1, 'loss': float(np.mean(losses)), 'seconds': round(time.time() - start, 1)}
        history.append(record)
        print(record)
    del accumulation, batch, logits, loss, scaled_loss
    torch.cuda.empty_cache()
if VERSION == 4:
    print('Best epoch:', best_epoch, 'internal F1:', best_score, 'thresholds:', best_internal_thresholds)
    pd.DataFrame(history).to_csv(OUTPUT / 'v4_training_history.csv', index=False)
    gc.collect()
    torch.cuda.empty_cache()
    del optimizer, scheduler, scaler, model
    gc.collect()
    torch.cuda.empty_cache()
    config_path = CHECKPOINT / 'config.json'
    saved_config = json.loads(config_path.read_text())
    saved_config['problem_type'] = 'regression'
    config_path.write_text(json.dumps(saved_config, indent=2))
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, use_safetensors=True, trust_remote_code=False).to(DEVICE)
else:
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CHECKPOINT, safe_serialization=True)
    tokenizer.save_pretrained(CHECKPOINT)
    pd.DataFrame(history).to_csv(OUTPUT / 'v6_training_history.csv', index=False)
    model.zero_grad(set_to_none=True)
    del optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
model.eval()
val_logits = infer(enc_val)
test_logits = infer(enc_test)
for split, c, df, logits in [('val', c_val, val, val_logits), ('test', c_test, test, test_logits)]:
    o = c[['row', 'price']].copy()
    o['chat_id'] = df.chat_id.to_numpy()[o.row.to_numpy()]
    o['logit'] = logits
    assert np.isfinite(logits).all()
    o[['chat_id', 'price', 'logit']].to_csv(OUTPUT / f'v{VERSION}_{split}_candidate_scores.csv', index=False)
print('Saved candidate scores:', OUTPUT)
