"""Build model inputs from unchanged buyer price spans."""
import json
import re
import numpy as np
import pandas as pd
from common import CATEGORY, VERTICALS
from spans import spans_v2
NEGOTIATION = re.compile('цен|торг|бюджет|максимум|минимум|предлож|отда|забер|куп|уступ|плачу|договор|дешев|дорого|ошиб|скин|сумм|готов|соглас|тыс|млн|руб|₽', re.I)
MARK_START, MARK_END = ('[PRICE]', '[/PRICE]')

def clean_text(s):
    return re.sub('\\s+', ' ', s).strip()

def context_text(msgs, j):
    """Rank nearby and negotiation-related messages by relevance."""
    choices = []
    for k, m in enumerate(msgs):
        if k == j:
            continue
        s = clean_text(m['text'])
        if not s or re.fullmatch('<(?:IMAGE|VIDEO|VOICE|STICKER)>', s):
            continue
        distance = abs(k - j)
        relevance = 4 * (distance <= 2) + 2 * bool(NEGOTIATION.search(s)) + 1 * bool(re.search('\\d', s)) + 1 * (not m['side'])
        choices.append((relevance, -distance, k, s))
    choices.sort(reverse=True)
    chosen = choices[:10]
    parts = []
    for _, _, k, s in chosen:
        role = 'Продавец' if msgs[k]['side'] else 'Покупатель'
        relative = 'до' if k < j else 'после'
        parts.append(f'{role} ({relative}, {abs(k - j)}): {s[:180]}')
    return ' | '.join(parts)

def candidates(df):
    """One row per buyer-side occurrence, preserving its original price string."""
    rows = []
    for row, r in enumerate(df.itertuples(index=False)):
        msgs = json.loads(r.payload)
        for j, m in enumerate(msgs):
            if m['side']:
                continue
            txt = m['text']
            found = spans_v2(txt)
            if not found:
                continue
            context = context_text(msgs, j)
            for a, b in found:
                raw = txt[a:b]
                local = clean_text(txt[max(0, a - 115):a]) + ' ' + MARK_START + ' ' + clean_text(raw) + ' ' + MARK_END + ' ' + clean_text(txt[b:b + 115])
                query = f'Категория: {CATEGORY[r.vertical]}. Кандидат: {MARK_START} {clean_text(raw)} {MARK_END}. Покупатель: {local}'
                label = int(getattr(r, 'target', 'NONE') != 'NONE' and raw == getattr(r, 'target', 'NONE'))
                rows.append((row, r.vertical, raw, query, context, label))
    return pd.DataFrame(rows, columns=['row', 'vertical', 'price', 'query', 'context', 'y'])

def coverage(df, c):
    found = set(c.loc[c.y == 1, 'row'])
    out = {}
    for v in VERTICALS:
        ids = np.flatnonzero((df.target.to_numpy() != 'NONE') & (df.vertical.to_numpy() == v))
        out[v] = sum((i in found for i in ids)) / len(ids)
    return out

def base_candidates(df):
    """Deduplicate candidate strings within each dialogue, retaining message indices."""
    dialogs = []
    for r in df.itertuples(index=False):
        msgs = json.loads(r.payload)
        prices = {}
        for j, m in enumerate(msgs):
            if m['side']:
                continue
            for a, b in spans_v2(m['text']):
                raw = m['text'][a:b]
                prices.setdefault(raw, []).append(j)
        dialogs.append({'messages': msgs, 'prices': prices, 'vertical': r.vertical})
    return dialogs
