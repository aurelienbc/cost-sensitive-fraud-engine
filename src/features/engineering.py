from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _clean_id_series(series: pd.Series) -> pd.Series:
    """Format an identifier column cleanly as strings ('321' instead of '321.0')."""
    if pd.api.types.is_numeric_dtype(series):
        return series.round().astype("Int64").astype("string").fillna("missing")
    return series.astype("string").fillna("missing")


def _extract_device_family(device_info: pd.Series) -> np.ndarray:
    """Group high-cardinality raw DeviceInfo strings into clean platform families."""
    s = device_info.astype("string").str.lower()
    is_missing = s.isna().to_numpy()
    s_filled = s.fillna("")

    conditions = [
        is_missing,
        s_filled.str.contains(r"ios|iphone|ipad", regex=True).to_numpy(),
        s_filled.str.contains(r"windows|trident|rv:", regex=True).to_numpy(),
        s_filled.str.contains(r"macos|mac os", regex=True).to_numpy(),
        s_filled.str.contains(r"sm-|samsung|gt-", regex=True).to_numpy(),
        s_filled.str.contains(r"lg-|lgus|lgl", regex=True).to_numpy(),
        s_filled.str.contains(r"moto|xt1", regex=True).to_numpy(),
        s_filled.str.contains(r"huawei|ale-|pra-", regex=True).to_numpy(),
    ]
    choices = [
        "missing",
        "ios",
        "windows",
        "macos",
        "samsung",
        "lg",
        "motorola",
        "huawei",
    ]
    return np.select(conditions, choices, default="other")


def add_stateless_features(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    amount_col: str = "TransactionAmt",
    target_col: str = "isFraud",
) -> pd.DataFrame:
    """Layer A: Row-wise domain features (zero cross-row dependency, API-safe)."""
    new_cols: dict[str, Any] = {}

    # Count raw missingness BEFORE appending engineered columns (never include target)
    raw_feature_cols = [c for c in df.columns if c != target_col]
    new_cols["row_nan_count"] = df[raw_feature_cols].isna().sum(axis=1).astype(np.int16)

    # Structural identity presence (MNAR signal from EDA)
    if "has_identity" not in df.columns:
        id_cols = [c for c in df.columns if c.startswith("id_") or c in ("DeviceType", "DeviceInfo")]
        if id_cols:
            new_cols["has_identity"] = df[id_cols].notna().any(axis=1).astype(np.int8)

    # Cyclical time signals (relative hour of day & day of week)
    ts = df[time_col].to_numpy(dtype=np.int64)
    new_cols["tx_hour"] = ((ts // 3600) % 24).astype(np.int8)
    new_cols["tx_dow"] = ((ts // 86400) % 7).astype(np.int8)

    # Amount geometry: log scale, card-testing flag (< $15), fractional cents
    amt = df[amount_col].to_numpy(dtype=np.float64)
    new_cols["amt_log"] = np.log1p(np.maximum(amt, 0.0)).astype(np.float32)
    new_cols["is_micro_tx"] = (amt < 15.0).astype(np.int8)
    new_cols["amt_decimal"] = np.round(amt - np.floor(amt), 4).astype(np.float32)

    # Proxy entity identifier: card1 + card2 + addr1
    if "card1" in df.columns:
        c1 = _clean_id_series(df["card1"])
        c2 = _clean_id_series(df["card2"]) if "card2" in df.columns else pd.Series("missing", index=df.index, dtype="string")
        a1 = _clean_id_series(df["addr1"]) if "addr1" in df.columns else pd.Series("missing", index=df.index, dtype="string")
        new_cols["card_uid"] = (c1 + "_" + c2 + "_" + a1).astype(object)

    # Email domain parsing & purchaser/recipient consistency
    if "P_emaildomain" in df.columns:
        p_mail = df["P_emaildomain"].astype("string")
        split_parts = p_mail.str.split(".")
        new_cols["p_email_provider"] = split_parts.str[0].fillna("missing").astype(object)
        new_cols["p_email_tld"] = split_parts.str[-1].fillna("missing").astype(object)

        if "R_emaildomain" in df.columns:
            r_mail = df["R_emaildomain"].astype("string")
            new_cols["has_recipient_email"] = r_mail.notna().astype(np.int8)
            new_cols["email_domain_match"] = (
                p_mail.notna() & r_mail.notna() & (p_mail == r_mail)
            ).astype(np.int8)

    # Normalized device family
    if "DeviceInfo" in df.columns:
        new_cols["device_family"] = _extract_device_family(df["DeviceInfo"])

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def _compute_group_causal_stats(
    codes: np.ndarray,
    ts_all: np.ndarray,
    amt_all: np.ndarray,
    compute_amt_ratio: bool,
) -> dict[str, np.ndarray]:
    """Compute strictly causal (t' < t) velocity and past-amount statistics per entity."""
    n = len(ts_all)
    c1h_sorted = np.full(n, np.nan, dtype=np.float32)
    c24h_sorted = np.full(n, np.nan, dtype=np.float32)
    tsp_sorted = np.full(n, np.nan, dtype=np.float32)
    amt_ratio_sorted = np.full(n, np.nan, dtype=np.float32) if compute_amt_ratio else None

    if n > 0:
        order = np.lexsort((ts_all, codes))
        sorted_codes = codes[order]
        sorted_ts = ts_all[order]
        sorted_amt = amt_all[order]

        change = np.flatnonzero(np.diff(sorted_codes)) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n]))

        for s, e in zip(starts, ends):
            if sorted_codes[s] == -1:
                continue  # Never pool missing entity keys together

            t = sorted_ts[s:e]
            # side='left' guarantees strictly earlier timestamps (t' < t), zero tie leakage
            end_idx = np.searchsorted(t, t, side="left")
            start_1h = np.searchsorted(t, t - 3600.0, side="left")
            start_24h = np.searchsorted(t, t - 86400.0, side="left")

            c1h_sorted[s:e] = (end_idx - start_1h).astype(np.float32)
            c24h_sorted[s:e] = (end_idx - start_24h).astype(np.float32)

            has_prev = end_idx > 0
            if np.any(has_prev):
                prev_pos = end_idx[has_prev] - 1
                tsp_slice = tsp_sorted[s:e]
                tsp_slice[has_prev] = (t[has_prev] - t[prev_pos]).astype(np.float32)

                if compute_amt_ratio and amt_ratio_sorted is not None:
                    a = sorted_amt[s:e]
                    csum = np.empty(len(a) + 1, dtype=np.float64)
                    csum[0] = 0.0
                    np.cumsum(a, out=csum[1:])
                    past_mean = csum[end_idx[has_prev]] / end_idx[has_prev]
                    ratio_slice = amt_ratio_sorted[s:e]
                    ratio_slice[has_prev] = (a[has_prev] / np.maximum(past_mean, 1e-6)).astype(np.float32)

        def _unsort(arr: np.ndarray) -> np.ndarray:
            out = np.empty_like(arr)
            out[order] = arr
            return out

        res = {
            "tx_count_1h": _unsort(c1h_sorted),
            "tx_count_24h": _unsort(c24h_sorted),
            "time_since_prev": _unsort(tsp_sorted),
        }
        if compute_amt_ratio and amt_ratio_sorted is not None:
            res["amt_to_past_mean"] = _unsort(amt_ratio_sorted)
        return res

    res = {
        "tx_count_1h": c1h_sorted,
        "tx_count_24h": c24h_sorted,
        "time_since_prev": tsp_sorted,
    }
    if compute_amt_ratio and amt_ratio_sorted is not None:
        res["amt_to_past_mean"] = amt_ratio_sorted
    return res


def add_causal_velocity_features(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    amount_col: str = "TransactionAmt",
) -> pd.DataFrame:
    """Layer B: Strictly causal (t' < t) velocity and amount-habit features on X only.

    Uses only past timestamps and amounts (never labels), simulating a real-time
    Feature Store / Redis lookup. Safe to compute chronologically before splitting.
    """
    ts_all = df[time_col].to_numpy(dtype=np.float64)
    amt_all = df[amount_col].to_numpy(dtype=np.float64)
    new_cols: dict[str, np.ndarray] = {}

    # Micro level (proxy holder: card1 + card2 + addr1) + Macro level (BIN proxy: card1)
    entity_specs = [
        ("card_uid", True),
        ("card1", False),
    ]
    for key_col, with_amt_ratio in entity_specs:
        if key_col not in df.columns:
            continue
        codes, _ = pd.factorize(df[key_col], sort=False)
        stats = _compute_group_causal_stats(
            codes=codes,
            ts_all=ts_all,
            amt_all=amt_all,
            compute_amt_ratio=with_amt_ratio,
        )
        new_cols[f"{key_col}_tx_count_1h"] = stats["tx_count_1h"]
        new_cols[f"{key_col}_tx_count_24h"] = stats["tx_count_24h"]
        new_cols[f"{key_col}_time_since_prev"] = stats["time_since_prev"]
        if with_amt_ratio:
            new_cols[f"amt_to_{key_col}_past_mean"] = stats["amt_to_past_mean"]

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


class FraudFeaturePreprocessor:
    """Layer C: Train-only stateful preprocessor preparing features for LightGBM.

    Learns frequency encodings, low-information column drops, and fixed categorical
    vocabularies strictly on the training split to guarantee zero distribution leakage.
    """

    def __init__(
        self,
        target_col: str = "isFraud",
        time_col: str = "TransactionDT",
        id_cols: tuple[str, ...] = ("TransactionID", "card_uid"),
        freq_cols: tuple[str, ...] = ("card1", "card_uid", "P_emaildomain", "DeviceInfo"),
        max_missing_ratio: float = 0.99,
    ) -> None:
        self.target_col = target_col
        self.time_col = time_col
        self.id_cols = id_cols
        self.freq_cols = freq_cols
        self.max_missing_ratio = max_missing_ratio

        self.freq_maps_: dict[str, dict[Any, int]] = {}
        self.dropped_cols_: list[str] = []
        self.kept_base_cols_: list[str] = []
        self.cat_categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> FraudFeaturePreprocessor:
        """Fit frequency maps, drop rules, and categorical vocabularies on Train only."""
        excluded = {self.target_col, self.time_col, *self.id_cols}

        self.freq_maps_ = {}
        for col in self.freq_cols:
            if col in train_df.columns:
                self.freq_maps_[col] = train_df[col].value_counts(dropna=True).to_dict()

        self.dropped_cols_ = []
        self.kept_base_cols_ = []
        self.cat_categories_ = {}

        for col in train_df.columns:
            if col in excluded:
                continue
            missing_ratio = float(train_df[col].isna().mean())
            if missing_ratio > self.max_missing_ratio or train_df[col].nunique(dropna=False) <= 1:
                self.dropped_cols_.append(col)
                continue

            self.kept_base_cols_.append(col)
            if (
                pd.api.types.is_object_dtype(train_df[col])
                or pd.api.types.is_string_dtype(train_df[col])
                or isinstance(train_df[col].dtype, pd.CategoricalDtype)
            ):
                cats = sorted(train_df[col].dropna().astype(str).unique().tolist())
                self.cat_categories_[col] = cats

        freq_feature_names = [f"{col}_freq" for col in self.freq_maps_]
        self.feature_names_ = self.kept_base_cols_ + freq_feature_names
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply train-fitted transformations cleanly to Train, Val, Test, or API rows."""
        if not self.is_fitted_:
            raise RuntimeError("FraudFeaturePreprocessor must be fitted before calling transform().")

        out_cols: dict[str, Any] = {}

        for col in self.kept_base_cols_:
            if col not in df.columns:
                if col in self.cat_categories_:
                    out_cols[col] = pd.Categorical([np.nan] * len(df), categories=self.cat_categories_[col])
                else:
                    out_cols[col] = np.full(len(df), np.nan, dtype=np.float32)
                continue

            if col in self.cat_categories_:
                raw_s = df[col]
                str_s = raw_s.where(raw_s.isna(), raw_s.astype(str))
                out_cols[col] = pd.Categorical(str_s, categories=self.cat_categories_[col])
            else:
                out_cols[col] = df[col].to_numpy()

        for col, freq_map in self.freq_maps_.items():
            if col in df.columns:
                out_cols[f"{col}_freq"] = df[col].map(freq_map).fillna(0).to_numpy(dtype=np.float32)
            else:
                out_cols[f"{col}_freq"] = np.zeros(len(df), dtype=np.float32)

        return pd.DataFrame(out_cols, index=df.index)[self.feature_names_]

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train_df and return the transformed feature matrix."""
        return self.fit(train_df).transform(train_df)