#!/usr/bin/env python3
"""RepLeafGBM (Masaya Kawamata's leaf-embedded GBDT) member for S6E10.

New model family: instead of a constant per leaf, each leaf fits a small
learned model on the leaf's samples (encoder + embedded linear). Added to the
pool for covariance-reducing diversity (skill M21).
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import s6e10_common as C
from repleafgbm import RepLeafClassifier

EXTRA = (["auxev_Inflight_wifi_service","auxev_Departure_Arrival_time_convenient","auxev_Ease_of_Online_booking",
          "auxev_Gate_location","auxev_Food_and_drink","auxev_Online_boarding","auxev_Seat_comfort",
          "auxev_Inflight_entertainment","auxev_On-board_service","auxev_Leg_room_service","auxev_Baggage_handling",
          "auxev_Checkin_service","auxev_Cleanliness"] +
         ["orig_logit","origb_logit","fd_count","route_count","fd_rating_mean_mean","rating_mean","rating_zeros",
          "wifi_na","boarding_na","class_travel"])

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="repleaf5")
    ap.add_argument("--trees", type=int, default=1500)
    ap.add_argument("--folds", nargs="*", type=int, default=[0,1,2,3,4])
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--leaves", type=int, default=64)
    ap.add_argument("--max-bins", type=int, default=256)
    ap.add_argument("--full-features", action="store_true")
    args = ap.parse_args()

    tr = pd.read_csv(C.INPUT/"train.csv"); te = pd.read_csv(C.INPUT/"test.csv")
    ftr = pd.read_parquet(C.ROOT/"nn_features2_train.parquet"); fte = pd.read_parquet(C.ROOT/"nn_features2_test.parquet")
    y = tr["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT/args.fold_file)["fold"].to_numpy()
    feats = [c for c in tr.columns if c not in ("id","satisfaction")]
    def build(df, ff):
        X = df[feats].copy()
        for c in ["Gender","Customer Type","Type of Travel","Class"]:
            X[c] = pd.Categorical(X[c]).codes
        X["Arrival Delay in Minutes"] = X["Arrival Delay in Minutes"].fillna(-1)
        extra = [c for c in ff.columns if c not in ("id","fold","satisfaction")] if args.full_features else EXTRA
        for c in extra:
            if c not in ff.columns: continue
            v = ff[c]
            if v.dtype == object or str(v.dtype).startswith(('string','category')):
                X[c] = pd.Categorical(v.astype(str)).codes
            else:
                X[c] = v.to_numpy()
        return X.astype(np.float32)
    X, Xt = build(tr, ftr), build(te, fte)
    oof = np.zeros(len(y)); test = np.zeros(len(te)); t0 = time.time()
    for k in args.folds:
        m, v = folds != k, folds == k
        clf = RepLeafClassifier(n_estimators=args.trees, learning_rate=0.05, num_leaves=args.leaves,
                                min_samples_leaf=50, leaf_model="embedded_linear", encoder="torch_plr",
                                encoder_params={"device":"cuda","random_state":42}, freeze_encoder=True,
                                max_leaf_emb_dim=args.emb, leaf_reduction="none", l2_leaf=5.0,
                                max_bins=256, split_backend="cuda", device="cuda", random_state=42,
                                verbose=0, eval_metric="auc", early_stopping_rounds=50)
        clf.fit(X[m], y[m], eval_set=[(X[v], y[v])])
        oof[v] = clf.predict_proba(X[v])[:,1]
        test += clf.predict_proba(Xt)[:,1]/len(args.folds)
        print(f"   fold {k}: {roc_auc_score(y[v], oof[v]):.6f}  ({time.time()-t0:.0f}s)", flush=True)
    donemask = np.isin(folds, args.folds)
    auc = roc_auc_score(y[donemask], oof[donemask])
    print(f"[result] {args.name} partial OOF AUC = {auc:.6f} on folds {args.folds}")
    pd.DataFrame({"id": tr["id"], "satisfaction": oof, "fold": folds}).to_csv(C.OOF/f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": te["id"], "satisfaction": test}).to_csv(C.SUBMISSIONS/f"{args.name}.csv", index=False)
    (C.LOGS/f"{args.name}.json").write_text(json.dumps(dict(name=args.name, oof_auc=float(auc), folds=args.folds), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
