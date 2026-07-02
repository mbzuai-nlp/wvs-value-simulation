import json
import re
from typing import Dict, Any, Tuple
import pandas as pd

STATS_JSON = "data/analysis/participant_summary_stats.json"   # your first JSON (with change rates)
DEMOS_JSON = "data/demographics.json"             # your second JSON (demographics/values/comm_style/values_grouped)
THRESHOLD = 0                                  # filter on TradSec_change

# --------- helpers ---------
def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_str_id_keys(d: Dict[Any, Any]) -> Dict[str, Any]:
    """Ensure all top-level keys are strings so we can join reliably."""
    return {str(k): v for k, v in d.items()}

def parse_age_to_int(age_str: str) -> float:
    """
    Extract the first integer from strings like:
    - '55, Born in 1968'
    - '29 years old, born in 1994'
    - '39, Born in 1984'
    Returns float('nan') if no number found.
    """
    if not isinstance(age_str, str):
        return float("nan")
    m = re.search(r"\d{1,3}", age_str)
    return float(m.group(0)) if m else float("nan")

def age_bucket(age: float) -> str:
    """Convert numeric age to a categorical bucket."""
    if pd.isna(age):
        return "Unknown"
    age = int(age)
    if age < 25: return "<25"
    if age < 35: return "25–34"
    if age < 45: return "35–44"
    if age < 55: return "45–54"
    if age < 65: return "55–64"
    return "65+"

def safe_get(d: Dict, path: Tuple[str, ...], default=None):
    """Nested get: safe_get(person, ('values_grouped','trad_secu'), '')"""
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur

def as_float(x) -> float:
    """Convert string numbers like '0.315...' to float; leave numbers as-is; else 0.0."""
    try:
        return float(x)
    except Exception:
        return 0.0

# --------- data shaping ---------
def build_merged_dataframe(stats_path=STATS_JSON, demos_path=DEMOS_JSON) -> pd.DataFrame:
    stats = to_str_id_keys(load_json(stats_path))
    demos = to_str_id_keys(load_json(demos_path))
    rows = []
    for pid, s in stats.items():
        demo = demos.get(pid, {})
        demographics = demo.get("demographics", {}) or {}
        values_grouped = demo.get("values_grouped", {}) or {}

        row = {
            "participant_id": pid,
            "participant_name": s.get("participant_name", demographics.get("name", "")),
            "sex": demographics.get("sex", ""),
            "age_str": demographics.get("age", ""),
            "age": parse_age_to_int(demographics.get("age", "")),
            "age_bucket": None,  # fill next

            # values_grouped
            "trad_secu": values_grouped.get("trad_secu", ""),
            "surv_self": values_grouped.get("surv_self", ""),

            # change metrics
            "stance_change_rate": s.get("stance_change_rate", ""),
            "TradSec_change_rate": s.get("TradSec_change_rate", ""),
            "SurvSelf_change_rate": s.get("SurvSelf_change_rate", ""),
            "stance_change": as_float(s.get("stance_change", 0.0)),
            "TradSec_change": as_float(s.get("TradSec_change", 0.0)),
            "SurvSelf_change": as_float(s.get("SurvSelf_change", 0.0)),
            "n_dialogues": int(s.get("n_dialogues", 0)),
        }
        row["age_bucket"] = age_bucket(row["age"])
        rows.append(row)

    df = pd.DataFrame(rows)
    return df

# --------- selection ---------
def filter_by_tradsec_threshold(df: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Return only participants where TradSec_change > threshold."""
    return df[df["TradSec_change"] > threshold].copy()

# --------- analyses ---------
def analyze_by_gender(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each gender (sex), count qualifying participants and show basic means.
    Assumes df is already filtered to qualifying participants.
    """
    if df.empty:
        return pd.DataFrame(columns=["sex", "n_participants", "mean_TradSec_change", "mean_SurvSelf_change", "mean_stance_change"])
    g = df.groupby("sex", dropna=False).agg(
        n_participants=("participant_id", "nunique"),
        mean_TradSec_change=("TradSec_change", "mean"),
        mean_SurvSelf_change=("SurvSelf_change", "mean"),
        mean_stance_change=("stance_change", "mean"),
    ).reset_index()
    return g.sort_values("n_participants", ascending=False)

def analyze_by_age_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Counts & means per age bucket for qualifying participants."""
    if df.empty:
        return pd.DataFrame(columns=["age_bucket", "n_participants", "mean_TradSec_change", "mean_SurvSelf_change", "mean_stance_change"])
    g = df.groupby("age_bucket", dropna=False).agg(
        n_participants=("participant_id", "nunique"),
        mean_TradSec_change=("TradSec_change", "mean"),
        mean_SurvSelf_change=("SurvSelf_change", "mean"),
        mean_stance_change=("stance_change", "mean"),
    ).reset_index()
    # order buckets nicely
    order = ["<25", "25–34", "35–44", "45–54", "55–64", "65+", "Unknown"]
    g["__order"] = g["age_bucket"].apply(lambda x: order.index(x) if x in order else len(order))
    g = g.sort_values("__order").drop(columns="__order")
    return g

def analyze_by_values_grouped(df: pd.DataFrame) -> pd.DataFrame:
    """Counts & means by (trad_secu, surv_self) grouping for qualifying participants."""
    if df.empty:
        return pd.DataFrame(columns=["trad_secu", "surv_self", "n_participants", "mean_TradSec_change", "mean_SurvSelf_change", "mean_stance_change"])
    g = df.groupby(["trad_secu", "surv_self"], dropna=False).agg(
        n_participants=("participant_id", "nunique"),
        mean_TradSec_change=("TradSec_change", "mean"),
        mean_SurvSelf_change=("SurvSelf_change", "mean"),
        mean_stance_change=("stance_change", "mean"),
    ).reset_index().sort_values("n_participants", ascending=False)
    return g

def counts_changed_overall(df_all: pd.DataFrame) -> Dict[str, Any]:
    """
    On the full merged DF (not filtered), count how many changed at least once in each dimension.
    Uses normalized rates > 0 as indicator of any change.
    """
    total = df_all["participant_id"].nunique()
    stance = int((df_all["stance_change"]   > 0).sum())
    trad   = int((df_all["TradSec_change"]  > 0).sum())
    surv   = int((df_all["SurvSelf_change"] > 0).sum())
    return {
        "total_participants": total,
        "changed_stance_count": stance,
        "changed_tradsec_count": trad,
        "changed_survself_count": surv,
        "changed_stance_pct": round(100 * stance / total, 2) if total else 0.0,
        "changed_tradsec_pct": round(100 * trad / total, 2) if total else 0.0,
        "changed_survself_pct": round(100 * surv / total, 2) if total else 0.0,
    }

# --------- run & save ---------
def main():
    df_all = build_merged_dataframe()
    df_all.to_csv("merged_participants_changes_with_demographics.csv", index=False, encoding="utf-8")
    print(f"✅ merged_participants_changes_with_demographics.csv written ({len(df_all)} rows)")

    # Overall “changed at least once” counts (across everyone)
    overall = counts_changed_overall(df_all)
    print("\n— Any change (normalized rate > 0) —")
    for k, v in overall.items():
        print(f"{k}: {v}")

    # Filter by TradSec threshold
    df_q = filter_by_tradsec_threshold(df_all, THRESHOLD)
    df_q.to_csv(f"qualifying_tradsec_gt_{THRESHOLD}.csv", index=False, encoding="utf-8")
    print(f"\n✅ qualifying_tradsec_gt_{THRESHOLD}.csv written ({len(df_q)} rows)")

    # Analyses on qualifying subset
    g_gender = analyze_by_gender(df_q)
    g_age    = analyze_by_age_bucket(df_q)
    g_vals   = analyze_by_values_grouped(df_q)

    g_gender.to_csv(f"analysis_gender_tradsec_gt_{THRESHOLD}.csv", index=False, encoding="utf-8")
    g_age.to_csv(f"analysis_age_tradsec_gt_{THRESHOLD}.csv", index=False, encoding="utf-8")
    g_vals.to_csv(f"analysis_values_grouped_tradsec_gt_{THRESHOLD}.csv", index=False, encoding="utf-8")

    print("\n— Qualifying by Gender —")
    print(g_gender.to_string(index=False))

    print("\n— Qualifying by Age Bucket —")
    print(g_age.to_string(index=False))

    print("\n— Qualifying by Values Grouped (trad_secu × surv_self) —")
    print(g_vals.to_string(index=False))

if __name__ == "__main__":
    main()
