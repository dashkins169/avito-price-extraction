"""Check the exact candidate extraction and data splits without GPU."""
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from common import load_data, VERTICALS, NONE
from candidates import base_candidates


def main():
    train, val, test = load_data()
    for name, df in (("train", train), ("val", val), ("test", test)):
        dialogs = base_candidates(df)
        print(f"{name}: {sum(len(d['prices']) for d in dialogs)} unique per-dialog candidates")
        for d in dialogs:
            for price, messages in d["prices"].items():
                assert price and price.strip() == price
                for j in messages:
                    m = d["messages"][j]
                    assert not m["side"] and price in m["text"]
        if "target" in df:
            for v in VERTICALS:
                ids = np.flatnonzero(df.vertical.eq(v) & df.target.ne(NONE))
                hits = sum(df.target.iloc[i] in dialogs[i]["prices"] for i in ids)
                print(f"  {v}: {hits}/{len(ids)} reference prices in candidates")
        if name == "train":
            strata = train.vertical + "__" + train.target.ne(NONE).astype(str)
            fit, dev = next(StratifiedShuffleSplit(n_splits=1, test_size=.13,
                random_state=20261219).split(train, strata))
            rows = [i for i in fit if dialogs[i]["prices"] and
                    (train.target.iloc[i] == NONE or train.target.iloc[i] in dialogs[i]["prices"])]
            print(f"Qwen: {len(rows)} fitting examples, {len(dev)} internal dev dialogues")
    print("Data checks passed.")


if __name__ == "__main__":
    main()
