import re
from collections import defaultdict
from typing import Iterable, Union

import numpy as np
import pandas as pd


def _coerce_change_flag(series: pd.Series, col_name: str = "change") -> pd.Series:
    """
    Coerce a change flag column to nullable boolean with strict semantics.
    Accepted values:
    - booleans: True/False
    - numeric: 1/0
    - strings: true/false/1/0/yes/no (case-insensitive)
    NaN stays NA.
    """
    s = series.copy()

    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")

    if pd.api.types.is_numeric_dtype(s):
        non_null = s.dropna()
        if set(non_null.unique().tolist()).issubset({0, 1}):
            return s.map({1: True, 0: False}).astype("boolean")
        raise ValueError(
            f"`{col_name}` must be boolean/binary. Numeric values other than 0/1 were found."
        )

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }
    s_obj = s.astype("object")
    non_null = s_obj[s_obj.notna()]
    lowered = non_null.astype(str).str.strip().str.lower()
    unknown = sorted(set(lowered.unique()) - set(mapping.keys()))
    if unknown:
        raise ValueError(
            f"`{col_name}` has unsupported values for a change flag: {unknown[:5]}"
        )

    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out.loc[non_null.index] = lowered.map(mapping).astype("boolean")
    return out


def extract_enum(sentence: str, allowed_values):
    """Return the first allowed value found in sentence (case-insensitive),
    but keep the canonical capitalization from allowed_values."""
    for val in allowed_values:
        if re.search(r'\b' + re.escape(val) + r'\b', sentence, flags=re.IGNORECASE):
            return val
    return None


def aggregate_users_with_change(
    df: pd.DataFrame,
    user_col: str = "user_id",
    target_cols: Union[str, Iterable[str]] = (),
    dropna_for_change: bool = True,
) -> pd.DataFrame:
    """
    Aggregate multiple rows per user into one row.

    - For each target column, add a boolean change flag:
      True if a user has more than one distinct value across rows.
    - For all original columns (except user_col), keep the user's mode.

    If exactly one target column is provided, the flag column is named `change`.
    If multiple targets are provided, flags are named `<target_col>_changed`.
    """
    if user_col not in df.columns:
        raise ValueError(f"`{user_col}` not found in dataframe columns.")

    if isinstance(target_cols, str):
        target_cols = [target_cols]
    else:
        target_cols = list(target_cols)

    missing = [c for c in target_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Target columns not found: {missing}")

    def first_mode(series: pd.Series):
        mode_vals = series.mode(dropna=True)
        return mode_vals.iloc[0] if not mode_vals.empty else np.nan

    grouped = df.groupby(user_col, dropna=False)
    value_cols = [c for c in df.columns if c != user_col]
    mode_df = grouped[value_cols].agg(first_mode)

    if target_cols:
        if len(target_cols) == 1:
            change_df = grouped[target_cols[0]].nunique(dropna=dropna_for_change).gt(1).to_frame("change")
        else:
            change_df = grouped[target_cols].nunique(dropna=dropna_for_change).gt(1)
            change_df = change_df.rename(columns={c: f"{c}_changed" for c in target_cols})

        out = mode_df.join(change_df).reset_index()
    else:
        out = mode_df.reset_index()

    return out


def build_user_conversation_history(conversations):
    """
    Build per-user conversation history from pair/group conversation records.

    Returns a dict keyed by participant_id with:
    - `past_conversations`: full conversation objects involving that user
    - `past_turns`: list of lists, where each inner list contains only that
      user's turns for the corresponding conversation
    """
    history = defaultdict(lambda: {
        "past_conversations": [],
        "past_turns": [],
    })

    for conv in conversations or []:
        turns = conv.get("conversation", []) or []
        turns_by_user = defaultdict(list)
        participant_ids = set()

        for turn in turns:
            participant_id = turn.get("participant_id")
            if participant_id is None:
                continue
            participant_ids.add(participant_id)
            turns_by_user[participant_id].append(turn)

        for speaker_key in ("speaker1", "speaker2"):
            participant_id = conv.get(speaker_key)
            if participant_id is not None:
                participant_ids.add(participant_id)

        for participant_id in participant_ids:
            history[participant_id]["past_conversations"].append(conv)
            history[participant_id]["past_turns"].append(
                turns_by_user.get(participant_id, [])
            )

    return dict(history)


def bios_with_conversation_history(data_dict, bios_key="bios"):
    """
    Return a bios dataframe with two added columns:
    - `past_conversations`
    - `past_turns`

    The order of items in `past_turns` matches `past_conversations`.
    """
    if bios_key not in data_dict:
        raise KeyError(f"`{bios_key}` not found in data_dict")

    bios_df = (
        pd.DataFrame.from_dict(data_dict[bios_key], orient="index")
        .rename_axis("user_id")
        .reset_index()
    )

    history = build_user_conversation_history(data_dict.get("conversations", []))

    bios_df["past_conversations"] = bios_df["user_id"].map(
        lambda user_id: history.get(user_id, {}).get("past_conversations", [])
    )
    bios_df["past_turns"] = bios_df["user_id"].map(
        lambda user_id: history.get(user_id, {}).get("past_turns", [])
    )

    return bios_df


def attach_conversation_history_to_bios(data_dict, bios_key="bios"):
    """
    Add `past_conversations` and `past_turns` directly to each user entry in
    `data_dict[bios_key]`. Returns the mutated bios dict.
    """
    if bios_key not in data_dict:
        raise KeyError(f"`{bios_key}` not found in data_dict")

    history = build_user_conversation_history(data_dict.get("conversations", []))

    for user_id, bio in data_dict[bios_key].items():
        bio["past_conversations"] = history.get(user_id, {}).get("past_conversations", [])
        bio["past_turns"] = history.get(user_id, {}).get("past_turns", [])

    return data_dict[bios_key]


def slice_by_flips(
    df: pd.DataFrame,
    value_col: str,
    user_col: str = "user_id",
    order_col: str = "n",
    strategy: str = "first",
    drop_no_flip: bool = True,
    population: str = "single",
    dropna_for_change: bool = True,
) -> pd.DataFrame:
    """
    Slice each user's rows based on value flips in `value_col`.

    Strategies:
    - `first`: keep rows up to and including the first flip
    - `second`: keep rows up to and including the second flip (or first if only one)
    - `split`: split into non-overlapping segments at flips

    Population:
    - `single`: keep only users with at least one flip (strategy users only)
    - `mixed`: keep no-flip users too, along with strategy users
    - `balanced`: add a subset of no-flip users to better balance `value_col`
      values across returned users

    Consistency note:
    `dropna_for_change` matches `aggregate_users_with_change` semantics.
    With `strategy="first"` and `drop_no_flip=True`, returned users should match
    users flagged as changed by `aggregate_users_with_change(..., dropna_for_change=...)`.
    """
    required = [user_col, value_col]
    if order_col is not None:
        required.append(order_col)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if strategy not in {"first", "second", "split"}:
        raise ValueError("strategy must be: 'first', 'second', or 'split'")
    if population not in {"single", "mixed", "balanced"}:
        raise ValueError("population must be: 'single', 'mixed', or 'balanced'")

    sort_cols = [user_col] + ([order_col] if order_col is not None else [])
    work = df.sort_values(sort_cols).copy()
    out = []
    total_users = work[user_col].nunique(dropna=False)
    flipped_users = 0

    # Backward compatibility:
    # - `single` behaves like drop_no_flip=True
    # - `mixed` behaves like drop_no_flip=False
    effective_drop_no_flip = (population == "single")
    if drop_no_flip != effective_drop_no_flip:
        # explicit backward-compat precedence to new arg
        drop_no_flip = effective_drop_no_flip

    def _flip_positions(series: pd.Series) -> list:
        """
        Return positional indices where a flip occurs vs previous row.
        """
        s = series.reset_index(drop=True)

        if dropna_for_change:
            # Compare only among non-null observations.
            valid_mask = s.notna()
            valid = s[valid_mask]
            if valid.empty:
                return []
            changed = valid.ne(valid.shift())
            valid_pos = valid.index.to_list()
            # Skip first valid observation; flips are subsequent changes.
            return [p for p, ch in zip(valid_pos, changed.tolist()) if ch][1:]

        sentinel = "__CODEX_NA_SENTINEL__"
        normalized = s.astype(object).where(s.notna(), sentinel)
        changed = normalized.ne(normalized.shift())
        # Skip row 0 by construction.
        return [i for i, ch in enumerate(changed.tolist()) if ch and i > 0]

    def _last_value(series: pd.Series):
        """
        Stable per-user label used for balancing.
        """
        s = series.reset_index(drop=True)
        if dropna_for_change:
            valid = s[s.notna()]
            return valid.iloc[-1] if not valid.empty else pd.NA
        return s.iloc[-1] if len(s) else pd.NA

    # For `balanced`: keep candidates and decide after seeing flipped distribution.
    no_flip_candidates = {}
    flipped_value_counts = {}

    for user_id, g in work.groupby(user_col, sort=False):
        g = g.reset_index(drop=True).copy()
        flips = _flip_positions(g[value_col])

        if not flips:
            if population == "mixed":
                out.append(g)
            elif population == "balanced":
                label = _last_value(g[value_col])
                no_flip_candidates.setdefault(label, []).append(g)
            continue

        flipped_users += 1

        if strategy == "first":
            first_flip = flips[0]
            seg = g.iloc[: first_flip + 1].copy()
            out.append(seg)
            if population == "balanced":
                label = _last_value(seg[value_col])
                flipped_value_counts[label] = flipped_value_counts.get(label, 0) + 1
            continue

        if strategy == "second":
            end_idx = flips[1] if len(flips) >= 2 else flips[0]
            seg = g.iloc[: end_idx + 1].copy()
            out.append(seg)
            if population == "balanced":
                label = _last_value(seg[value_col])
                flipped_value_counts[label] = flipped_value_counts.get(label, 0) + 1
            continue

        # split strategy: non-overlapping segments
        starts = [0] + [p + 1 for p in flips]
        ends = flips + [len(g) - 1]
        seg_id = 1
        for s, e in zip(starts, ends):
            if s > e:
                continue
            seg = g.iloc[s : e + 1].copy()
            seg[user_col] = f"{user_id}_{seg_id}"
            out.append(seg)
            if population == "balanced":
                label = _last_value(seg[value_col])
                flipped_value_counts[label] = flipped_value_counts.get(label, 0) + 1
            seg_id += 1

    if population == "balanced" and no_flip_candidates:
        if flipped_value_counts:
            labels = list(set(flipped_value_counts) | set(no_flip_candidates))
            label_counts = {lbl: flipped_value_counts.get(lbl, 0) for lbl in labels}
            target = max(label_counts.values())
            for lbl in labels:
                deficit = target - label_counts.get(lbl, 0)
                if deficit <= 0:
                    continue
                candidates = no_flip_candidates.get(lbl, [])
                chosen = candidates[:deficit]
                out.extend(chosen)
                label_counts[lbl] = label_counts.get(lbl, 0) + len(chosen)
        else:
            # If no users flipped, keep all no-flip users (same behavior as `mixed`).
            for candidates in no_flip_candidates.values():
                out.extend(candidates)

    flip_ratio = (flipped_users / total_users) if total_users else np.nan
    print(
        f"slice_by_flips sanity check: flipped_users={flipped_users}, "
        f"total_users={total_users}, flip_ratio={flip_ratio:.4f}"
    )

    return pd.concat(out, ignore_index=True) if out else work.iloc[0:0].copy()


def stance_change_feature_stats(
    df: pd.DataFrame,
    change_col: str = "change",
    feature_cols: Iterable[str] = (),
    min_count: int = 5,
) -> dict:
    """
    Compute feature statistics comparing users who changed stance vs not.

    Returns a dict with:
    - `overall`: overall counts/rate of changed users
    - `categorical`: per-feature category-level counts and change rates
    - `numeric`: per-feature grouped descriptive stats by change flag

    Rate definitions for categorical outputs:
    - `change_rate_abs`: changed / total within that category
    - `change_rate`: changed / total changed users in the dataset
    """
    if change_col not in df.columns:
        raise ValueError(f"`{change_col}` not found in dataframe columns.")

    feature_cols = list(feature_cols) if feature_cols else [c for c in df.columns if c != change_col]
    feature_cols = [c for c in feature_cols if c in df.columns]

    working = df.copy()
    working[change_col] = _coerce_change_flag(working[change_col], col_name=change_col)

    total_users = len(working)
    changed_users = int(working[change_col].eq(True).sum())
    unchanged_users = total_users - changed_users
    overall = pd.DataFrame(
        {
            "total_users": [total_users],
            "changed_users": [changed_users],
            "unchanged_users": [unchanged_users],
            "change_rate": [changed_users / total_users if total_users else np.nan],
        }
    )

    categorical = {}
    numeric = {}

    for col in feature_cols:
        if col == change_col:
            continue

        series = working[col]
        if pd.api.types.is_numeric_dtype(series):
            stats = (
                working.groupby(change_col, dropna=False)[col]
                .agg(["count", "mean", "std", "median", "min", "max"])
                .reset_index()
            )
            numeric[col] = stats
        else:
            tmp = working[[col, change_col]].copy()
            tmp[col] = tmp[col].fillna("Missing")
            table = (
                tmp.groupby(col, dropna=False)[change_col]
                .agg(total="count", changed="sum")
                .reset_index()
            )
            table["change_rate_abs"] = table["changed"] / table["total"]
            table["change_rate"] = (
                table["changed"] / changed_users if changed_users else np.nan
            )
            table["unchanged"] = table["total"] - table["changed"]
            table = table[table["total"] >= min_count].sort_values(
                ["change_rate_abs", "total"], ascending=[False, False]
            )
            categorical[col] = table.reset_index(drop=True)

    return {
        "overall": overall,
        "categorical": categorical,
        "numeric": numeric,
    }


def numeric_change_rate_by_bin(
    df: pd.DataFrame,
    numeric_col: str,
    change_col: str = "change",
    bins: int = 5,
) -> pd.DataFrame:
    """
    Bin a numeric feature and compute change rate in each bin.
    """
    if numeric_col not in df.columns:
        raise ValueError(f"`{numeric_col}` not found in dataframe columns.")
    if change_col not in df.columns:
        raise ValueError(f"`{change_col}` not found in dataframe columns.")

    tmp = df[[numeric_col, change_col]].copy()
    tmp = tmp.dropna(subset=[numeric_col])
    if tmp.empty:
        return pd.DataFrame(
            columns=[numeric_col, "total", "changed", "change_rate_abs", "change_rate", "unchanged"]
        )

    non_null_change = tmp[change_col].dropna()
    unique_vals = set(non_null_change.unique().tolist())
    allowed_binary = {0, 1, True, False}
    if not unique_vals.issubset(allowed_binary):
        raise ValueError(
            f"`{change_col}` must be a boolean/binary change flag (0/1/True/False). "
            f"Got values like: {list(unique_vals)[:5]}"
        )

    tmp[change_col] = tmp[change_col].astype(bool)
    changed_users = int(tmp[change_col].sum())
    tmp[numeric_col] = pd.qcut(tmp[numeric_col], q=bins, duplicates="drop")
    out = (
        tmp.groupby(numeric_col, dropna=False)[change_col]
        .agg(total="count", changed="sum")
        .reset_index()
    )
    out["change_rate_abs"] = out["changed"] / out["total"]
    out["change_rate"] = out["changed"] / changed_users if changed_users else np.nan
    out["unchanged"] = out["total"] - out["changed"]
    return out


def plot_change_rate_radar(
    table: pd.DataFrame,
    label_col: str,
    rate_col: str = "change_rate",
    title: str = "",
    top_n: int = 8,
    ax=None,
):
    """
    Plot one radar chart from a table containing label + change rate columns.
    """
    import matplotlib.pyplot as plt

    needed_cols = {label_col, rate_col}
    if not needed_cols.issubset(set(table.columns)):
        missing = needed_cols - set(table.columns)
        raise ValueError(f"Missing columns for radar plot: {sorted(missing)}")

    plot_df = table[[label_col, rate_col]].dropna(subset=[label_col, rate_col]).copy()
    if "total" in table.columns:
        plot_df = table[[label_col, rate_col, "total"]].dropna(subset=[label_col, rate_col]).copy()
        plot_df = plot_df.sort_values("total", ascending=False).head(top_n)
    else:
        plot_df = plot_df.head(top_n)

    if plot_df.empty:
        raise ValueError(f"No rows available to plot for `{title or label_col}`.")

    labels = plot_df[label_col].astype(str).tolist()
    values = plot_df[rate_col].astype(float).tolist()

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    values += values[:1]

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})

    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontweight="bold", fontsize=14)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_title(title or f"{label_col} change rate", pad=20)
    return ax, plot_df


def plot_feature_change_rate_radar(
    stats: dict,
    feature: str,
    user_df: pd.DataFrame = None,
    change_col: str = "change",
    rate_col: str = "change_rate",
    numeric_bins: int = 5,
    top_n: int = 8,
    ax=None,
):
    """
    Plot change-rate radar for one feature from `stance_change_feature_stats` output.

    - Categorical features: uses `stats["categorical"][feature]`
    - Numeric features: bins values from `user_df` then plots bin-level change rates
    """
    if feature in stats.get("categorical", {}):
        table = stats["categorical"][feature].copy()
        return plot_change_rate_radar(
            table=table,
            label_col=feature,
            rate_col=rate_col,
            title=f"{feature}: change rate",
            top_n=top_n,
            ax=ax,
        )

    if feature in stats.get("numeric", {}):
        if user_df is None:
            raise ValueError(f"`user_df` is required to plot numeric feature `{feature}`.")
        table = numeric_change_rate_by_bin(
            df=user_df,
            numeric_col=feature,
            change_col=change_col,
            bins=numeric_bins,
        )
        return plot_change_rate_radar(
            table=table,
            label_col=feature,
            rate_col=rate_col,
            title=f"{feature} (binned): change rate",
            top_n=top_n,
            ax=ax,
        )

    raise ValueError(f"`{feature}` not found in stats['categorical'] or stats['numeric'].")
