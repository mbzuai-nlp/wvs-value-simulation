from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CSV = SCRIPT_DIR.parent / "outputs" / "sim_gemma-4-E4B-it-0-final.csv"
PER_COMBINATION_SAMPLE_SIZE = 10
RANDOM_STATE = 42
VALUE_COLUMNS = ["initial_trad_sec", "initial_surv_self"]
VALUE_REMAP = {
    "self-expression values very much more than survival values": (
        "self-expression values more than survival values"
    ),
    "survival values very much more than self-expression values": (
        "survival values more than self-expression values"
    ),
    "secular-rational values very much more than traditional values": (
        "secular-rational values more than traditional values"
    ),
    "traditional values very much more than secular-rational values": (
        "traditional values more than secular-rational values"
    ),
}


def collapse_value_labels(df):
    df = df.copy()
    df[VALUE_COLUMNS] = df[VALUE_COLUMNS].replace(VALUE_REMAP)
    return df


def combination_counts(df):
    return (
        df.groupby(VALUE_COLUMNS, dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(VALUE_COLUMNS)
    )


def print_combination_counts(title, df):
    counts = combination_counts(df)
    print(f"\n{title}:")
    print(counts.to_string(index=False))
    print(f"Total: {counts['count'].sum()}")


def sample_users_per_combination(df, per_combination=PER_COMBINATION_SAMPLE_SIZE):
    users = df.drop_duplicates("user_id").copy()
    sampled_groups = []

    for group_number, (_, group) in enumerate(
        users.groupby(VALUE_COLUMNS, dropna=False, sort=True)
    ):
        seed = RANDOM_STATE + group_number

        n_to_sample = min(per_combination, len(group))
        sampled_groups.append(group.sample(n=n_to_sample, random_state=seed))

    return pd.concat(sampled_groups).sample(frac=1, random_state=RANDOM_STATE)


df = pd.read_csv(INPUT_CSV)
df = collapse_value_labels(df)
sampled_users = sample_users_per_combination(df)
assert len(sampled_users) == sampled_users["user_id"].nunique()
full_users = df.drop_duplicates("user_id")
full_combinations = full_users.groupby(VALUE_COLUMNS, dropna=False).ngroups
sampled_combinations = sampled_users.groupby(VALUE_COLUMNS, dropna=False).ngroups
small_groups = combination_counts(full_users).query(
    "count < @PER_COMBINATION_SAMPLE_SIZE"
)

print(f"Total rows: {len(df)}")
print(f"Total unique users: {df['user_id'].nunique()}")
print(f"Full data non-empty combinations: {full_combinations}")
print(f"Target users per combination: {PER_COMBINATION_SAMPLE_SIZE}")
print(f"Sampled users: {len(sampled_users)}")
print(f"Sampled unique users: {sampled_users['user_id'].nunique()}")
print(f"Sampled non-empty combinations: {sampled_combinations}")

print_combination_counts("Full data combination counts", full_users)
print_combination_counts("Sampled combination counts", sampled_users)

if not small_groups.empty:
    print("\nCombinations with fewer than 10 unique users included fully:")
    print(small_groups.to_string(index=False))

sampled_users.to_csv("sampled_for_nopersona_sim.csv")