#!/usr/bin/env python3
"""GANDALF / ResNet members via masamlp (Masaya Kawamata's PyTorch tabular lib).

Second genuinely new family for the pool (skill M21: reduce covariance).
    python src/masamlp_run.py --name gandalf5 --model gandalf
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import s6e10_common as C
from masamlp import MasaClassifier

EXTRA_NUM = (["auxev_Inflight_wifi_service","auxev_Departure_Arrival_time_convenient","auxev_Ease_of_Online_booking",
              "auxev_Gate_location","auxev_Food_and_drink","auxev_Online_boarding","auxev_Seat_comfort",
              "auxev_Inflight_entertainment","auxev_On-board_service","auxev_Leg_room_service","auxev_Baggage_handling",
              "auxev_Checkin_service","auxev_Cleanliness","orig_logit","origb_logit","fd_count","route_count",
              "fd_rating_mean_mean","rating_mean","rating_zeros"])

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gandalf5")
    ap.add_argument("--model", default="gandalf")
    ap.add_argument("--folds", nargs="*", type=int, default=[0,1,2,3,4])
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-embedding", default="plr")
    ap.add_argument("--n-ens", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--full-features", action="store_true")
    args = ap.parse_args()

    tr = pd.read_csv(C.INPUT/"train.csv"); te = pd.read_csv(C.INPUT/"test.csv")
    ftr = pd.read_parquet(C.ROOT/"nn_features2_train.parquet"); fte = pd.read_parquet(C.ROOT/"nn_features2_test.parquet")
    y = tr["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT/args.fold_file)["fold"].to_numpy()
    cats = ["Gender","Customer Type","Type of Travel","Class"]
    def build(df, ff):
        X = df[[c for c in df.columns if c not in ("id","satisfaction")]].copy()
        if args.full_features:
            for c in ff.columns:
                if c in ("id","fold","satisfaction"): continue
                v = ff[c]
                if v.dtype == object or str(v.dtype).startswith(("string","category")):
                    X[c+"__codes"] = pd.Categorical(v.astype(str)).codes
                else:
                    X[c] = v.to_numpy()
        else:
            for c in EXTRA_NUM:
                if c in ff.columns and ff[c].dtype != object:
                    X[c] = ff[c].to_numpy()
        return X
    X, Xt = build(tr, ftr), build(te, fte)
    cat_mask = [c for c in cats if c in X.columns]
    oof = np.zeros(len(y)); test = np.zeros(len(te)); t0 = time.time()
    for k in args.folds:
        m, v = folds != k, folds == k
        clf = MasaClassifier(model=args.model, eval_metric="auc", early_stopping_rounds=15,
                             n_epochs=args.epochs, batch_size="auto", device="auto", amp="auto",
                             categorical_features=cat_mask, num_embedding=args.num_embedding,
                             n_ens=args.n_ens, learning_rate=args.lr, share_training_batches=True,
                             random_state=args.seed, verbose=0)
        clf.fit(X[m], y[m], eval_set=[(X[v], y[v])])
        oof[v] = clf.predict_proba(X[v])[:,1]
        test += clf.predict_proba(Xt)[:,1]/len(args.folds)
        print(f"   fold {k}: {roc_auc_score(y[v], oof[v]):.6f}  ({time.time()-t0:.0f}s)", flush=True)
    dm = np.isin(folds, args.folds)
    auc = roc_auc_score(y[dm], oof[dm])
    print(f"[result] {args.name} ({args.model}) partial OOF AUC = {auc:.6f}")
    pd.DataFrame({"id": tr["id"], "satisfaction": oof, "fold": folds}).to_csv(C.OOF/f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": te["id"], "satisfaction": test}).to_csv(C.SUBMISSIONS/f"{args.name}.csv", index=False)
    (C.LOGS/f"{args.name}.json").write_text(json.dumps(dict(name=args.name, model=args.model, oof_auc=float(auc)), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
