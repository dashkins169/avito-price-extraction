"""Data loading, evaluation and validation shared by the training stages."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

DATA = Path("data")
WORK = Path("outputs")
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
WEAK = ("Realty", "Services")
NONE = "NONE"
CATEGORY = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}

def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_data():
    frames = {name: pd.read_csv(DATA / f"{name}.csv", dtype=str, keep_default_na=False)
              for name in ("train", "val", "test")}
    assert {name: len(df) for name, df in frames.items()} == {"train": 19876, "val": 3621, "test": 3349}
    for df in frames.values():
        assert {"chat_id", "vertical", "payload"} <= set(df)
        assert df.vertical.isin(VERTICALS).all()
    assert frames["val"].chat_id.is_unique and frames["test"].chat_id.is_unique
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(frames[a].chat_id) & set(frames[b].chat_id)
    raw = frames["train"]
    conflicts = raw.groupby("payload").target.nunique()
    bad = set(conflicts[conflicts > 1].index)
    held = set(frames["val"].payload) | set(frames["test"].payload)
    train = raw[~raw.payload.isin(bad | held)].drop_duplicates("payload").reset_index(drop=True)
    assert train.chat_id.is_unique
    val, test = frames["val"].reset_index(drop=True), frames["test"].reset_index(drop=True)
    print(f"Train: {len(train)}, val: {len(val)}, test: {len(test)}")
    return train, val, test

def data_hashes():
    return {s: sha_file(DATA / f"{s}.csv") for s in ("train", "val", "test")}

def score(df, predictions):
    result = {}
    p = np.asarray(predictions, dtype=object)
    y = df.target.to_numpy()
    for v in VERTICALS:
        m = df.vertical.to_numpy() == v
        P = ((p != NONE) & m).sum()
        T = ((y != NONE) & m).sum()
        C = ((p == y) & (y != NONE) & m).sum()
        result[v] = float(2 * C / (P + T)) if P + T else 0.
    result["macro_f1"] = float(np.mean(list(result.values())))
    return result

def validate_answer(answer, test):
    assert list(answer) == ["chat_id", "target_price"]
    assert len(answer) == len(test) == 3349 and answer.chat_id.is_unique
    assert answer.chat_id.equals(test.chat_id)
    assert answer.target_price.ne("").all()
    assert answer.target_price.str.strip().equals(answer.target_price)
    assert all(p == NONE or any(not m["side"] and p in m["text"] for m in json.loads(payload))
               for p, payload in zip(answer.target_price, test.payload))
