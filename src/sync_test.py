# Synchronization test: do matching twins drawn from 2022 respondents ("stale") predict 2024 answers
# as well as twins drawn from other 2024 respondents ("fresh")? Three questions asked in both years.
# Saves results/sync_test.csv and results/sync_test_summary.md. Run from the repo root: python src/sync_test.py

import sys

import numpy as np
import pandas as pd
import pyreadstat

FILES = {2022: "data/raw/GSS2022.dta", 2024: "data/raw/GSS2024.dta"}
OVERSAMPLE = {2022: 12, 2024: 14}

FIELDS = ["sex", "degree", "polviews", "born", "notmarried", "relig", "race", "age_bracket"]
MUST_MATCH = ["sex", "relig", "polviews", "age_bracket"]
MIN_MATCHES = 6

# for the combined questions, the first column with a valid code wins
QUESTIONS = {
    "abany": (["abany", "abanyg"], [1, 2]),
    "natfare": (["natfare"], [1, 2, 3]),
    "grass": (["grass", "grassv", "grassnv"], [1, 2]),
}

# gains over the naive guess from the team's earlier run of this rule on the full 2024 file
EXPECTED_GAINS = {"abany": 8.7, "natfare": 6.1, "grass": 2.3}

N_BOOT = 1000
SEED = 435


def load(year):
    columns = ["id", "sample", "sex", "degree", "polviews", "born", "marital", "relig", "race", "age"]
    for parts, _ in QUESTIONS.values():
        columns += parts
    data, _ = pyreadstat.read_dta(FILES[year], user_missing=True, usecols=columns)
    # missing codes come in as letters, so anything non-numeric becomes NaN
    data = data.apply(pd.to_numeric, errors="coerce")
    # 0 if married, 1 otherwise. a missing marital status stays missing, so that person is dropped
    data["notmarried"] = (data["marital"] != 1).astype(int).where(data["marital"].notna())
    # 33 or under, 34 to 59, 60 and over
    data["age_bracket"] = pd.cut(data["age"], [0, 33, 59, 200], labels=False)
    for question, (parts, codes) in QUESTIONS.items():
        answer = pd.Series(np.nan, index=data.index)
        for part in parts:
            answer = answer.fillna(data[part].where(data[part].isin(codes)))
        data[question] = answer
    # only people with all 8 matching fields
    return data.dropna(subset=FIELDS).reset_index(drop=True)


def twin_predictions(people, pool, question, codes, leave_one_out):
    """Most common answer among each person's twins in the pool, NaN if they have no twin."""
    people_fields = people[FIELDS].to_numpy()
    pool_fields = pool[FIELDS].to_numpy()
    same = people_fields[:, None, :] == pool_fields[None, :, :]
    must = same[:, :, [FIELDS.index(field) for field in MUST_MATCH]].all(axis=2)
    twins = must & (same.sum(axis=2) >= MIN_MATCHES)
    if leave_one_out:
        # people and pool are the same rows here, and a person is never their own twin
        np.fill_diagonal(twins, False)

    pool_answers = np.stack([pool[question].to_numpy() == code for code in codes], axis=1).astype(int)
    votes = twins.astype(int) @ pool_answers
    overall = pool_answers.sum(axis=0)
    predictions = np.full(len(people), np.nan)
    for i, row in enumerate(votes):
        if row.sum() == 0:
            continue
        tied = np.flatnonzero(row == row.max())
        # ties go to the code more people in the pool gave overall (then the lowest code)
        predictions[i] = codes[max(tied, key=lambda index: overall[index])]
    return predictions


def naive_guess(answers, codes):
    """Most common answer among everyone else (leave-one-out). Ties go to the lowest code."""
    counts = {code: (answers == code).sum() for code in codes}
    guesses = []
    for answer in answers:
        others = dict(counts)
        others[answer] -= 1
        guesses.append(max(codes, key=lambda code: others[code]))
    return np.array(guesses)


def score(predictions, naive, real):
    # accuracy for both the twins and the naive guess only counts people with a prediction
    covered = ~np.isnan(predictions)
    hit = covered & (predictions == real)
    naive_hit = covered & (naive == real)
    return {
        "n": len(real),
        "covered": covered.sum(),
        "hits": hit.sum(),
        "naive_hits": naive_hit.sum(),
        "flags": pd.DataFrame({"covered": covered, "hit": hit, "naive_hit": naive_hit}),
    }


def pct(part, whole):
    return 100 * part / whole if whole else np.nan


def shares(answers, codes):
    return {code: 100 * (answers == code).mean() for code in codes}


def share_kept_band(share):
    # 90% or more = 5, under 25% = 1, and 25 to 90 split evenly into 2, 3 and 4
    share = round(share, 6)
    if share >= 90:
        return 5
    if share < 25:
        return 1
    step = (90 - 25) / 3
    return 2 + int((share - 25) // step)


# check first: the rule on the full 2024 file, oversample included, should give the team's numbers
full_2024 = load(2024)
print(f"Check on the full 2024 file: {len(full_2024)} people with all 8 fields")
mismatch = False
for question, (_, codes) in QUESTIONS.items():
    answered = full_2024[full_2024[question].notna()].reset_index(drop=True)
    real = answered[question].to_numpy()
    result = score(twin_predictions(answered, answered, question, codes, leave_one_out=True),
                   naive_guess(real, codes), real)
    gain = pct(result["hits"] - result["naive_hits"], result["covered"])
    print(f"  {question}: gain {gain:+.1f} (expected {EXPECTED_GAINS[question]:+.1f}), "
          f"coverage {pct(result['covered'], result['n']):.1f}%")
    if round(gain, 1) != EXPECTED_GAINS[question]:
        mismatch = True
if mismatch:
    print("The check does not reproduce the expected gains, stopping.")
    sys.exit(1)

# the real test: 2024 main sample only, and 2022 without its own AmeriSpeak oversample (sample 12)
# so both years are drawn the same way
people_2024 = full_2024[full_2024["sample"] != OVERSAMPLE[2024]].reset_index(drop=True)
all_2022 = load(2022)
people_2022 = all_2022[all_2022["sample"] != OVERSAMPLE[2022]].reset_index(drop=True)
print(f"\n2024 main sample: {len(people_2024)} people. 2022 main sample: {len(people_2022)} people "
      f"({len(all_2022)} with the oversample)")

METHODS = ["fresh", "stale", "stale_with_oversample"]
rows = []
totals = {}
per_person = []
for question, (_, codes) in QUESTIONS.items():
    people = people_2024[people_2024[question].notna()].reset_index(drop=True)
    pool_2022 = people_2022[people_2022[question].notna()].reset_index(drop=True)
    # sensitivity only: the 2022 pool with its oversample left in
    pool_2022_all = all_2022[all_2022[question].notna()].reset_index(drop=True)
    real = people[question].to_numpy()
    naive = naive_guess(real, codes)

    results = {
        "fresh": score(twin_predictions(people, people, question, codes, leave_one_out=True), naive, real),
        "stale": score(twin_predictions(people, pool_2022, question, codes, leave_one_out=False), naive, real),
        "stale_with_oversample": score(
            twin_predictions(people, pool_2022_all, question, codes, leave_one_out=False), naive, real),
    }
    results["naive"] = {"n": len(real), "hits": (naive == real).sum()}

    # one row per person for the bootstrap
    flags = pd.DataFrame({"id": people["id"]})
    for method in ["fresh", "stale"]:
        for column in ["covered", "hit", "naive_hit"]:
            flags[f"{method}_{column}"] = results[method]["flags"][column].to_numpy()
    per_person.append(flags)

    share_2022 = shares(pool_2022[question].to_numpy(), codes)
    share_2024 = shares(real, codes)
    tvd = 0.5 * sum(abs(share_2022[code] - share_2024[code]) for code in codes)

    rows.append((question, results, len(pool_2022), share_2022, share_2024, tvd))
    for method, result in results.items():
        for key, value in result.items():
            if key != "flags":
                totals.setdefault(method, {}).setdefault(key, 0)
                totals[method][key] += value


def gain(hits, naive_hits, covered):
    return pct(hits - naive_hits, covered)


def table_row(question, results, n_2022=None, share_2022=None, share_2024=None, tvd=None):
    row = {"question": question, "n_2024": results["fresh"]["n"], "n_2022": n_2022}
    for method in METHODS:
        result = results[method]
        row[f"{method}_coverage"] = pct(result["covered"], result["n"])
        row[f"{method}_accuracy"] = pct(result["hits"], result["covered"])
        row[f"{method}_naive_accuracy"] = pct(result["naive_hits"], result["covered"])
        row[f"{method}_gain"] = gain(result["hits"], result["naive_hits"], result["covered"])
    row["naive_accuracy_all"] = pct(results["naive"]["hits"], results["naive"]["n"])
    for method in ["stale", "stale_with_oversample"]:
        name = "share_kept" if method == "stale" else "share_kept_with_oversample"
        row[name] = 100 * row[f"{method}_gain"] / row["fresh_gain"] if row["fresh_gain"] > 0 else np.nan
    if share_2022 is not None:
        row["shares_2022"] = "; ".join(f"{code}={value:.1f}" for code, value in share_2022.items())
        row["shares_2024"] = "; ".join(f"{code}={value:.1f}" for code, value in share_2024.items())
    row["tvd"] = tvd
    return row


table = [table_row(*row) for row in rows]
pooled = table_row("pooled", totals)
# pooled drift is the average of the three questions' distances
pooled["tvd"] = np.mean([row[5] for row in rows])
pooled["n_2022"] = sum(row[2] for row in rows)
pooled["score"] = share_kept_band(pooled["share_kept"])

# person-level bootstrap of the pooled share kept: resample 2024 respondents with replacement and
# add up their pairs across the three questions. predictions stay fixed, only who is scored changes
people_flags = pd.concat(per_person).groupby("id").sum()
rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOT):
    draw = people_flags.iloc[rng.integers(0, len(people_flags), len(people_flags))].sum()
    fresh = gain(draw["fresh_hit"], draw["fresh_naive_hit"], draw["fresh_covered"])
    stale = gain(draw["stale_hit"], draw["stale_naive_hit"], draw["stale_covered"])
    boot.append(100 * stale / fresh)
low, high = np.percentile(boot, [2.5, 97.5])
bands = list(range(share_kept_band(low), share_kept_band(high) + 1))
pooled["ci_low"] = low
pooled["ci_high"] = high
pooled["bands_covered"] = " ".join(str(band) for band in bands)
table.append(pooled)

table = pd.DataFrame(table).round(2)
table.to_csv("results/sync_test.csv", index=False)

lines = [
    "# Synchronization test",
    "",
    "Matching twins for abany, natfare and grass. Fresh twins come from other 2024 main-sample respondents, "
    "stale twins from 2022 main-sample respondents (the AmeriSpeak oversamples, sample 14 in 2024 and sample 12 "
    "in 2022, are left out of both years). Accuracy and gain count only people with at least one twin. Unweighted.",
    "",
    "| Question | Fresh acc | Stale acc | Naive (all) | Fresh gain | Stale gain | Share kept | Coverage fresh / stale | Drift (TVD) |",
    "|---|---|---|---|---|---|---|---|---|",
]
for _, row in table.iterrows():
    lines.append(
        f"| {row['question']} | {row['fresh_accuracy']} | {row['stale_accuracy']} | {row['naive_accuracy_all']} "
        f"| {row['fresh_gain']:+} | {row['stale_gain']:+} | {row['share_kept']}% "
        f"| {row['fresh_coverage']} / {row['stale_coverage']} | {row['tvd']} |"
    )
lines += [
    "",
    f"Pooled share of the gain kept: {pooled['share_kept']:.1f}%, score {pooled['score']} "
    "(90% or more = 5, under 25% = 1, evenly between).",
    f"Person-level bootstrap 95% interval ({N_BOOT} resamples of 2024 respondents, seed {SEED}): "
    f"{low:.1f}% to {high:.1f}%, which spans score bands {', '.join(str(band) for band in bands)}.",
    "",
    "Answer shares (percent by code), 2022 vs 2024, main samples:",
    "",
]
for _, row in table[table["question"] != "pooled"].iterrows():
    lines.append(f"- {row['question']}: 2022 {row['shares_2022']}; 2024 {row['shares_2024']}")
lines += [
    "",
    f"Sensitivity, not scored: with the 2022 oversample (sample 12) left in the stale pool, "
    f"the pooled share kept is {pooled['share_kept_with_oversample']:.1f}%.",
    "",
    "2022 and 2024 are different people, so this tests whether the link between demographics and opinions "
    "stays stable, not whether a twin tracks one person's own change.",
]
with open("results/sync_test_summary.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
