"""Shared data loading and feature engineering for Playground S6E10.

Competition: Predicting Airline Satisfaction (binary, ROC AUC).
All feature engineering lives here so every experiment uses one code path.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
MODELS = ROOT / "models"
OOF = ROOT / "oof"
SUBMISSIONS = ROOT / "submissions"
LOGS = ROOT / "logs"

TARGET = "satisfaction"
ID = "id"
FOLD = "fold"

# 13 ordinal survey ratings (0-5). `Baggage handling` has no 0 in this data.
RATINGS = [
    "inflight_wifi_service",
    "departure_arrival_time_convenient",
    "ease_of_online_booking",
    "gate_location",
    "food_and_drink",
    "online_boarding",
    "seat_comfort",
    "inflight_entertainment",
    "on_board_service",
    "leg_room_service",
    "baggage_handling",
    "checkin_service",
    "cleanliness",
]

RAW_CATS = ["gender", "customer_type", "type_of_travel", "class"]
DERIVED_CATS = ["class_travel", "class_customer"]
CAT_COPIES = ["fd_cat", "age_cat", "dep_cat", "arr_cat"]
ALL_CATS = RAW_CATS + DERIVED_CATS + CAT_COPIES
# High-cardinality string keys that exist only as target-encoding sources;
# they are excluded from the model's own feature matrix.
KEY_ONLY = [
    "route", "disc_key", "dist_age_key",
    # TE-lattice keys (Playground S6E8: 2-way/3-way category x bin combos)
    "k_class_rating", "k_ob_ie", "k_zeros_class", "k_age_class",
    "k_delay_class", "k_fd_boarding", "k_comfort_digital",
    # GPT-2 token keys (used by golem's member j, the strongest public LGBM)
    "k_tk1_fd", "k_tkl_fd",
]
DELAYS = ["departure_delay_in_minutes", "arrival_delay_in_minutes"]


def slug(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[\s/\-]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(INPUT / "train.csv")
    test = pd.read_csv(INPUT / "test.csv")
    train.columns = [slug(c) for c in train.columns]
    test.columns = [slug(c) for c in test.columns]
    return train, test


def split_xy(train: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    y = train[TARGET].astype(str).str.lower().isin(["true", "1"]).astype(np.int8).to_numpy()
    x = train.drop(columns=[TARGET])
    return x, y


# --------------------------------------------------------------------------
# Feature blocks
# --------------------------------------------------------------------------
def add_basic(df: pd.DataFrame) -> pd.DataFrame:
    """Delays, missing-value handling, flight distance shape."""
    df = df.copy()
    dep, arr = df["departure_delay_in_minutes"], df["arrival_delay_in_minutes"]

    df["arrival_delay_missing"] = arr.isna().astype(np.int8)
    # Arrival delay is 0.84-correlated with departure delay; use it as the impute.
    df["arrival_delay_in_minutes"] = arr.fillna(dep)

    dep, arr = df["departure_delay_in_minutes"], df["arrival_delay_in_minutes"]
    df["total_delay"] = dep + arr
    df["delay_diff"] = dep - arr
    df["max_delay"] = np.maximum(dep, arr)
    df["log_dep_delay"] = np.log1p(dep.clip(lower=0))
    df["log_arr_delay"] = np.log1p(arr.clip(lower=0))
    df["any_delay"] = ((dep > 0) | (arr > 0)).astype(np.int8)
    df["delay_gt_10"] = ((dep > 10) | (arr > 10)).astype(np.int8)
    df["delay_gt_60"] = ((dep > 60) | (arr > 60)).astype(np.int8)

    dist = df["flight_distance"]
    df["log_flight_distance"] = np.log1p(dist)
    df["dist_digits"] = dist.astype(str).str.len().astype(np.int16)
    df["dist_first_digit"] = dist.astype(str).str[0].astype(np.int16)
    df["dist_last_digit"] = (dist % 10).astype(np.int16)
    df["dist_mod_100"] = (dist % 100).astype(np.int16)
    df["dist_div_100"] = (dist // 100).astype(np.int16)
    df["dist_is_round_100"] = (dist % 100 == 0).astype(np.int8)
    df["dist_is_round_500"] = (dist % 500 == 0).astype(np.int8)
    df["dist_x_age"] = dist / df["age"].clip(lower=1)
    return df


def add_service_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the 13 ordinal ratings into interpretable service blocks.

    The 0 value acts as a structural "not applicable" flag rather than "worst"
    (public intel, evidence level: self-reported), so zeros get their own counts.
    """
    df = df.copy()
    r = df[RATINGS]

    df["rating_mean"] = r.mean(axis=1)
    df["rating_std"] = r.std(axis=1)
    df["rating_min"] = r.min(axis=1)
    df["rating_max"] = r.max(axis=1)
    df["rating_sum"] = r.sum(axis=1)
    df["rating_zeros"] = (r == 0).sum(axis=1)
    df["rating_ones"] = (r == 1).sum(axis=1)
    df["rating_fives"] = (r == 5).sum(axis=1)
    df["rating_nonservice_zeros"] = df["rating_zeros"] - (df["inflight_wifi_service"] == 0).astype(int)

    digital = ["inflight_wifi_service", "online_boarding", "inflight_entertainment"]
    comfort = ["seat_comfort", "leg_room_service", "cleanliness", "food_and_drink"]
    staff = ["on_board_service", "baggage_handling", "checkin_service", "gate_location"]
    booking = ["ease_of_online_booking", "departure_arrival_time_convenient"]

    for name, cols in [
        ("block_digital", digital),
        ("block_comfort", comfort),
        ("block_staff", staff),
        ("block_booking", booking),
    ]:
        df[f"{name}_mean"] = df[cols].mean(axis=1)
        df[f"{name}_min"] = df[cols].min(axis=1)
        df[f"{name}_zeros"] = (df[cols] == 0).sum(axis=1)

    # key binary "not applicable" masks called out in public intel
    df["wifi_na"] = (df["inflight_wifi_service"] == 0).astype(np.int8)
    df["entertainment_na"] = (df["inflight_entertainment"] == 0).astype(np.int8)
    df["boarding_na"] = (df["online_boarding"] == 0).astype(np.int8)
    return df


def add_segment_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["class_travel"] = df["class"].astype(str) + "|" + df["type_of_travel"].astype(str)
    df["class_customer"] = df["class"].astype(str) + "|" + df["customer_type"].astype(str)
    df["is_business"] = (df["class"] == "Business").astype(np.int8)
    df["is_business_travel"] = (df["type_of_travel"] == "Business travel").astype(np.int8)
    df["is_loyal"] = (df["customer_type"] == "Loyal Customer").astype(np.int8)
    df["premium_segment"] = (df["is_business"] * df["is_business_travel"]).astype(np.int8)
    return df


def add_zero_flags_all(df: pd.DataFrame) -> pd.DataFrame:
    """Binary "not applicable" masks for every ordinal rating.

    A 0 in the survey columns reads as "the service was not offered", not
    "worst score" (public intel): wifi rated 1 -> 39% satisfaction, wifi rated
    0 -> 88%. Without these masks a tree assumes 0 < 1 and splits the wrong way.
    """
    df = df.copy()
    for c in RATINGS:
        df[f"z_{c}"] = (df[c] == 0).astype(np.int8)
    return df


def add_composite_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Composite keys that give target/count encoders something to bite on.

    Case evidence (Playground S5E11): on synthetic tabular AUC competitions the
    decisive investment was discretise -> target/count encode -> interact.
    These keys are the discrete handles for that step.
    """
    df = df.copy()
    df["route"] = (
        df["flight_distance"].astype(str) + "|" + df["class_travel"].astype(str)
    )
    df["disc_key"] = df[RATINGS + RAW_CATS].astype(str).agg("|".join, axis=1)
    df["rating_key"] = (df["rating_mean"] * 2).round().astype(np.int16)
    df["delay_bin"] = pd.cut(
        df["total_delay"].clip(upper=300), bins=list(range(0, 301, 15)), labels=False
    ).fillna(-1).astype(np.int16)
    df["age_bin5"] = (df["age"] // 5).astype(np.int16)
    df["dist_age_key"] = (
        df["flight_distance"].astype(str) + "|" + df["age_bin5"].astype(str)
    )
    return df


def add_binned_numerics(df: pd.DataFrame) -> pd.DataFrame:
    """Quantile bins for the two high-cardinality numerics.

    Trees need many axis-aligned splits to approximate a smooth high-cardinality
    effect; a binned key can instead be target/count encoded directly.
    """
    df = df.copy()
    for name, col, q in [
        ("dist_bin32", "flight_distance", 32),
        ("dist_bin128", "flight_distance", 128),
        ("age_bin16", "age", 16),
    ]:
        df[name] = pd.qcut(df[col], q, labels=False, duplicates="drop").astype(np.int16)

    df["dist_per_age"] = df["flight_distance"] / df["age"].clip(lower=1)
    df["dist_x_class"] = df["flight_distance"] * df["is_business"]
    # Operational stress: delay minutes per 100 km of flight range
    df["op_stress"] = df["total_delay"] / (df["flight_distance"].clip(lower=1) / 100.0)
    df["op_stress_log"] = np.log1p(df["op_stress"].clip(lower=0))
    df["op_stress_any"] = (df["op_stress"] > 0).astype(np.int8)
    return df


def add_te_lattice(df: pd.DataFrame) -> pd.DataFrame:
    """2-way / 3-way composite keys for a target-encoding lattice.

    Playground S6E8 (3531 teams, AUC) is the closest recent analogue: the 7th
    place took +0.00191 from fold-safe exact-value TE, and the 233rd used a
    multi-level TE lattice over 2- and 3-way category/bin combinations.
    """
    df = df.copy()
    s = lambda c: df[c].astype(str)
    df["k_class_rating"] = s("class_travel") + "|" + s("rating_key")
    df["k_ob_ie"] = s("online_boarding") + "|" + s("inflight_entertainment")
    df["k_zeros_class"] = df["rating_zeros"].astype(str) + "|" + s("class_travel")
    df["k_age_class"] = s("age_bin5") + "|" + s("class_travel")
    df["k_delay_class"] = s("delay_bin") + "|" + s("class_travel")
    df["k_fd_boarding"] = s("flight_distance") + "|" + s("online_boarding")
    df["k_comfort_digital"] = (
        (df["block_comfort_mean"] * 2).round().astype(int).astype(str) + "|"
        + (df["block_digital_mean"] * 2).round().astype(int).astype(str) + "|"
        + s("class_travel")
    )
    return df


def add_cat_copies(df: pd.DataFrame) -> pd.DataFrame:
    """Keep a categorical copy of each high-cardinality numeric.

    Playground S4E10's winner ("CatBoost All The Way Down", 174 votes) kept a
    categorical duplicate of every numeric column; the 2nd place called the
    all-categorical treatment a game-changer. Categorical splits let the tree
    group arbitrary values instead of cutting the number line, which suits
    generator-produced tables.
    """
    df = df.copy()
    df["fd_cat"] = df["flight_distance"].astype(np.int32)
    df["age_cat"] = df["age"].astype(np.int32)
    df["dep_cat"] = df["departure_delay_in_minutes"].astype(np.int32)
    df["arr_cat"] = df["arrival_delay_in_minutes"].round().astype(np.int32)
    return df


def add_gpt2_token_features(df: pd.DataFrame) -> pd.DataFrame:
    """GPT-2 BPE fingerprints of the numeric columns.

    The two strongest public solutions on this board (golem's member j at OOF
    0.961150 and megayak's library) both read generator fingerprints out of the
    tokenisation of the raw numbers: " 694" tokenises as " 6" + "94", so the
    first token, the last token and the token count expose how the generator
    emitted the value. This is the one feature family we had not built.
    """
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    df = df.copy()
    for c in ["flight_distance", "age", "departure_delay_in_minutes", "arrival_delay_in_minutes"]:
        if c not in df.columns:
            continue
        vals = df[c].fillna(-1).round().astype(np.int64)
        uniq = pd.unique(vals)
        toks = {int(v): enc.encode(" " + str(int(v))) for v in uniq}
        df[f"tk1_{c}"] = vals.map({k: t[0] for k, t in toks.items()}).astype(np.int32)
        df[f"tkl_{c}"] = vals.map({k: t[-1] for k, t in toks.items()}).astype(np.int32)
        df[f"tkn_{c}"] = vals.map({k: len(t) for k, t in toks.items()}).astype(np.int16)
    df["k_tk1_fd"] = df["tk1_flight_distance"].astype(str)
    df["k_tkl_fd"] = df["tkl_flight_distance"].astype(str)
    return df


FEATURE_SETS = {
    "raw": lambda d: d,
    "v1": lambda d: add_segment_features(add_service_blocks(add_basic(d))),
    "v2": lambda d: add_binned_numerics(
        add_zero_flags_all(add_segment_features(add_service_blocks(add_basic(d))))
    ),
    "v3": lambda d: add_composite_keys(add_segment_features(add_service_blocks(add_basic(d)))),
    "v4": lambda d: add_segment_features(add_service_blocks(add_basic(d))),
    "v5": lambda d: add_te_lattice(add_composite_keys(
        add_segment_features(add_service_blocks(add_basic(d)))
    )),
    "v6": lambda d: add_cat_copies(add_segment_features(add_service_blocks(add_basic(d)))),
    "v7": lambda d: add_gpt2_token_features(
        add_segment_features(add_service_blocks(add_basic(d)))
    ),
    "v9": lambda d: add_rating_crosses(add_segment_features(add_service_blocks(add_basic(d)))),
}


PROFILE_SETS = {"v4"}  # feature sets that also get label-free train+test profile stats


def add_rating_crosses(df: pd.DataFrame) -> pd.DataFrame:
    """Public-discussion idea (discussion 745892): 13 rating x 3 passenger
    categoricals as *categorical* crosses, plus rating==0 N/A masks
    (discussion 744809: zero means 'not applicable', not 'worst')."""
    df = df.copy()
    cross_cats = ["class", "type_of_travel", "customer_type"]
    for r in RATINGS:
        if r not in df.columns:
            continue
        df[f"{r}__zero"] = (df[r] == 0).astype(np.int8)
        df[f"{r}__cat"] = df[r].astype(str).astype("category")
        for c in cross_cats:
            if c in df.columns:
                df[f"{r[:14]}__x__{c[:5]}"] = (
                    df[r].astype(str) + "|" + df[c].astype(str)
                ).astype("category")
    return df


def add_profile_features(train_f: pd.DataFrame, test_f: pd.DataFrame):
    """Label-free aggregate statistics computed over train+test together.

    Only the feature distribution is used, never any label, so this stays
    inside the competition rules and cannot leak fold information. These are
    the "route profile" style features: how common a route is, and what the
    typical service profile on that route looks like.
    """
    keys = ["flight_distance", "class_travel"]
    stats = {
        "fd": ["flight_distance"],
        "route": ["flight_distance", "class_travel"],
    }
    tr, te = train_f.copy(), test_f.copy()
    combined = pd.concat([tr, te], ignore_index=True)

    for tag, cols in stats.items():
        key = combined[cols[0]].astype(str)
        for c in cols[1:]:
            key = key + "|" + combined[c].astype(str)
        counts = key.value_counts()

        def apply_key(frame):
            k = frame[cols[0]].astype(str)
            for c in cols[1:]:
                k = k + "|" + frame[c].astype(str)
            return k

        for frame in (tr, te):
            k = apply_key(frame)
            frame[f"{tag}_count"] = k.map(counts).astype(np.float32)
            frame[f"{tag}_count_log"] = np.log1p(frame[f"{tag}_count"])

        combined_key = key.to_numpy()
        for col in ["rating_mean", "online_boarding", "inflight_wifi_service"]:
            means = combined.groupby(combined_key)[col].mean()
            for frame in (tr, te):
                frame[f"{tag}_{col}_mean"] = apply_key(frame).map(means).astype(np.float32)

        biz = (combined["class"] == "Business").astype(float)
        share = biz.groupby(combined_key).mean()
        for frame in (tr, te):
            frame[f"{tag}_business_share"] = apply_key(frame).map(share).astype(np.float32)
    return tr, te


def build_features(train: pd.DataFrame, test: pd.DataFrame, feature_set: str):
    fn = FEATURE_SETS[feature_set]
    train_f = fn(train)
    test_f = fn(test)
    if feature_set in PROFILE_SETS:
        train_f, test_f = add_profile_features(train_f, test_f)
    feature_cols = [c for c in train_f.columns if c not in (TARGET, FOLD, ID, *KEY_ONLY)]
    for c in ALL_CATS:
        if c in feature_cols:
            # category dtype keeps the categorical semantics for LightGBM/CatBoost
            categories = pd.Index(sorted(set(train_f[c].astype(str)) | set(test_f[c].astype(str))))
            train_f[c] = pd.Categorical(train_f[c].astype(str), categories=categories)
            test_f[c] = pd.Categorical(test_f[c].astype(str), categories=categories)
    return train_f, test_f, feature_cols


# --------------------------------------------------------------------------
# Cross-fitted target encoding (no fold leakage)
# --------------------------------------------------------------------------
class CrossTargetEncoder:
    """Out-of-fold target encoding.

    Encoding for a validation fold is computed only from that fold's training
    rows, so no validation target ever touches its own encoding.
    """

    def __init__(self, cols, smoothing: float = 20.0):
        self.cols = list(cols)
        self.smoothing = smoothing
        self.prior_ = 0.0

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "CrossTargetEncoder":
        self.prior_ = float(np.mean(y))
        self.maps_ = {}
        for c in self.cols:
            key = x[c].astype(str)
            agg = pd.DataFrame({"k": key.to_numpy(), "y": y}).groupby("k")["y"].agg(["sum", "count"])
            self.maps_[c] = (agg["sum"] + self.prior_ * self.smoothing) / (agg["count"] + self.smoothing)
        return self

    def transform(self, x: pd.DataFrame, out: pd.DataFrame | None = None) -> pd.DataFrame:
        out = x.copy() if out is None else out
        for c in self.cols:
            out[f"te_{c}"] = x[c].astype(str).map(self.maps_[c]).astype(np.float32).fillna(self.prior_)
        return out


def add_te_columns(
    train_fold: pd.DataFrame,
    valid_fold: pd.DataFrame,
    test_f: pd.DataFrame,
    cols,
    y_train_fold: np.ndarray,
    smoothing: float = 20.0,
    n_inner: int = 5,
    seed: int = 0,
):
    """Cross-fitted target encoding with an inner split for the training rows.

    The training rows get inner out-of-fold encodings: each inner fold's
    encoding is built only from the other inner folds, so no training row ever
    sees its own label in its own feature. Validation and test rows use the
    full training-fold encoding. Skipping the inner split is the classic TE
    leak that inflates the fit and corrupts OOF-based decisions.
    """
    from sklearn.model_selection import StratifiedKFold

    new_cols = [f"te_{c}" for c in cols]
    te_values = {c: np.full(len(train_fold), np.nan, dtype=np.float64) for c in new_cols}

    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    for itr, iva in skf.split(np.zeros(len(train_fold)), y_train_fold):
        enc = CrossTargetEncoder(cols, smoothing=smoothing).fit(
            train_fold.iloc[itr], y_train_fold[itr]
        )
        sub = enc.transform(train_fold.iloc[iva])
        for c in new_cols:
            te_values[c][iva] = sub[c].to_numpy()

    tr = train_fold.copy()
    for c in new_cols:
        tr[c] = te_values[c]

    enc_full = CrossTargetEncoder(cols, smoothing=smoothing).fit(train_fold, y_train_fold)
    va = enc_full.transform(valid_fold)
    te = enc_full.transform(test_f)
    return tr, va, te, new_cols
