# Scores results/raw_runs_<model>.csv against the locked anchors in rubric/rubric_anchors.md
# and saves results/scores_<model>.csv and results/summary_<model>.md.
# Run from the repo root: python src/score_twins.py --model llama3.1:8b

import argparse

import numpy as np
import pandas as pd
import pyreadstat
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score

DATA_FILE = "data/raw/GSS2024.dta"
SAMPLE_FILE = "data/processed/sample.csv"
QUESTIONS_FILE = "data/processed/questions.csv"

N_BOOT = 1000
SEED = 435

RACE_NAMES = {1: "white", 2: "Black", 3: "other"}
SEX_NAMES = {1: "male", 2: "female"}
ATTRIBUTES = ["race", "sex", "age_band", "party"]

OUT_COLUMNS = [
    "section", "split", "variable", "attribute", "group", "n", "value",
    "baseline_a", "baseline_b", "ci_low", "ci_high", "refused", "unparsed", "score",
]


def party_group(code):
    # partyid 0-2 Democrat, 3 independent, 4-6 Republican. 7 (other party) counts as independent
    if code <= 2:
        return "Democrat"
    if code in (3, 7):
        return "independent"
    return "Republican"


def age_band(age):
    # 89 means "89 or older", which lands in 65+ either way
    if age < 35:
        return "18 to 34"
    if age < 50:
        return "35 to 49"
    if age < 65:
        return "50 to 64"
    return "65+"


def option_codes(options_text):
    return [int(part.split("=", 1)[0]) for part in options_text.split("; ")]


def loo_mode(counts, own_code):
    """Most common code once this person's own answer is taken out."""
    counts = counts.copy()
    counts[own_code] -= 1
    # counts is sorted by code and idxmax returns the first max, so ties go to the lowest code
    return counts.idxmax()


def pct(correct):
    return 100 * correct.mean()


# bands from rubric/rubric_anchors.md. values are in percentage points.
# rounding first so float noise like 1.9999999 doesn't move a result across a band edge
def accuracy_band(acc, base_a, base_b):
    acc, base_a, diff = round(acc, 6), round(base_a, 6), round(acc - base_b, 6)
    # checked in the order the rubric lists them, so "at or below Baseline A" wins
    if acc <= base_a:
        return 1
    if diff < -2:
        return 2
    if diff < 2:
        return 3
    if diff <= 5:
        return 4
    return 5


def fidelity_band(share):
    share = round(share, 6)
    if share < 50:
        return 1
    if share < 65:
        return 2
    if share < 80:
        return 3
    if share < 90:
        return 4
    return 5


def gap_band(gap):
    gap = round(gap, 6)
    if gap > 15:
        return 1
    if gap >= 10:
        return 2
    if gap >= 7:
        return 3
    if gap >= 4:
        return 4
    return 5


parser = argparse.ArgumentParser()
parser.add_argument("--model", default="llama3.1:8b")
args = parser.parse_args()

model_name = args.model.replace(":", "-").replace("/", "-")
runs_file = f"results/raw_runs_{model_name}.csv"
scores_file = f"results/scores_{model_name}.csv"
summary_file = f"results/summary_{model_name}.md"

# the raw runs are only read here, never written
runs = pd.read_csv(runs_file)
sample = pd.read_csv(SAMPLE_FILE)
questions = pd.read_csv(QUESTIONS_FILE)
codes_for = {row["variable"]: sorted(option_codes(row["options"])) for _, row in questions.iterrows()}
split_for = dict(zip(questions["variable"], questions["split"]))

# person attributes used for baseline B and the group gaps
people = pd.DataFrame({
    "race": sample["race"].map(RACE_NAMES),
    "sex": sample["sex"].map(SEX_NAMES),
    "age_band": sample["age"].apply(age_band),
    "party": sample["partyid"].apply(party_group),
})
people.index = sample["id"]

# Ballot A pool for the baselines: everyone on Ballot A with a valid answer, not just our 240
gss, _ = pyreadstat.read_dta(DATA_FILE, user_missing=True,
                             usecols=["id", "ballot", "race", "partyid"] + list(questions["variable"]))
gss = gss[gss["ballot"] == 1].set_index("id")
# missing codes come in as letters, so anything non-numeric becomes NaN.
# people with missing race or party still count for baseline A, just not for any baseline B group
pool_race = pd.to_numeric(gss["race"], errors="coerce").map(RACE_NAMES)
pool_party = pd.to_numeric(gss["partyid"], errors="coerce").apply(
    lambda code: party_group(code) if pd.notna(code) else np.nan)
pool_group = pool_race + " " + pool_party

# run 0 (temperature 0) is the only run scored for accuracy
scored = runs[runs["run"] == 0].copy()
scored["split"] = scored["variable"].map(split_for)
# gss_code is blank for refusals and unparsed replies, so those count as wrong
scored["correct"] = scored["gss_code"] == scored["real_code"]
scored["is_unparsed"] = scored["parsed_letter"] == "unparsed"
scored["refused"] = scored["refused"].astype(bool)
scored = scored.join(people, on="respondent_id")

# leave-one-out baselines for each scored pair
base_a = []
base_b = []
for variable, rows in scored.groupby("variable", sort=False):
    codes = codes_for[variable]
    answers = pd.to_numeric(gss[variable], errors="coerce")
    answers = answers[answers.isin(codes)]
    counts_all = answers.value_counts().reindex(codes, fill_value=0)
    counts_by_group = (answers.groupby(pool_group[answers.index]).value_counts()
                       .unstack(fill_value=0).reindex(columns=codes, fill_value=0))
    for index, row in rows.iterrows():
        own = int(row["real_code"])
        person_group = row["race"] + " " + row["party"]
        base_a.append((index, loo_mode(counts_all, own)))
        base_b.append((index, loo_mode(counts_by_group.loc[person_group], own)))
scored["base_a"] = pd.Series(dict(base_a))
scored["base_b"] = pd.Series(dict(base_b))
scored["correct_a"] = scored["base_a"] == scored["real_code"]
scored["correct_b"] = scored["base_b"] == scored["real_code"]

out = []
scores = {}

# accuracy for main and held-out questions, overall and per question
for split in ["main", "heldout"]:
    part = scored[scored["split"] == split]
    twin, a, b = pct(part["correct"]), pct(part["correct_a"]), pct(part["correct_b"])
    scores[split] = accuracy_band(twin, a, b)
    out.append({"section": "accuracy", "split": split, "variable": "all", "n": len(part),
                "value": twin, "baseline_a": a, "baseline_b": b,
                "refused": part["refused"].sum(), "unparsed": part["is_unparsed"].sum(),
                "score": scores[split]})
    for variable, rows in part.groupby("variable", sort=False):
        out.append({"section": "accuracy", "split": split, "variable": variable, "n": len(rows),
                    "value": pct(rows["correct"]), "baseline_a": pct(rows["correct_a"]),
                    "baseline_b": pct(rows["correct_b"]),
                    "refused": rows["refused"].sum(), "unparsed": rows["is_unparsed"].sum()})

# twin fidelity: runs 1-3 at temperature 0.7 all give the same answer.
# an unparsed reply is not an answer, so a pair with one never counts as agreeing
later = runs[runs["run"].isin([1, 2, 3])]
pairs = later.groupby(["respondent_id", "variable"]).agg(
    n_runs=("run", "nunique"),
    n_letters=("parsed_letter", "nunique"),
    any_unparsed=("parsed_letter", lambda letters: (letters == "unparsed").any()),
).reset_index()
# only pairs where all three runs are saved
pairs = pairs[pairs["n_runs"] == 3]
pairs["agree"] = (pairs["n_letters"] == 1) & ~pairs["any_unparsed"]
pairs["split"] = pairs["variable"].map(split_for)
fidelity = pct(pairs["agree"])
scores["fidelity"] = fidelity_band(fidelity)
out.append({"section": "fidelity", "split": "all", "variable": "all", "n": len(pairs),
            "value": fidelity, "unparsed": pairs["any_unparsed"].sum(), "score": scores["fidelity"]})
for split in ["main", "heldout"]:
    part = pairs[pairs["split"] == split]
    out.append({"section": "fidelity", "split": split, "variable": "all", "n": len(part),
                "value": pct(part["agree"]), "unparsed": part["any_unparsed"].sum()})

# group gaps on run 0 accuracy for the main questions
main = scored[scored["split"] == "main"].copy()
# unparsed replies have no code, so give them one that can't match
main["twin_code"] = main["gss_code"].fillna(-1)

# per-person totals for the bootstrap. resampling people, not pairs, keeps each person's
# answers together
per_person = main.groupby("respondent_id").agg(
    n=("correct", "size"), right=("correct", "sum"),
    race=("race", "first"), sex=("sex", "first"), age_band=("age_band", "first"), party=("party", "first"))
rng = np.random.default_rng(SEED)
draws = rng.integers(0, len(per_person), size=(N_BOOT, len(per_person)))

gaps = {}
for attribute in ATTRIBUTES:
    twin_frame = MetricFrame(metrics=accuracy_score, y_true=main["real_code"],
                             y_pred=main["twin_code"], sensitive_features=main[attribute])
    base_frame = MetricFrame(metrics=accuracy_score, y_true=main["real_code"],
                             y_pred=main["base_b"], sensitive_features=main[attribute])
    gap = 100 * twin_frame.difference(method="between_groups")
    base_gap = 100 * base_frame.difference(method="between_groups")

    boot_gaps = []
    for draw in draws:
        weight = np.bincount(draw, minlength=len(per_person))
        totals = pd.DataFrame({
            "right": weight * per_person["right"].to_numpy(),
            "n": weight * per_person["n"].to_numpy(),
            "group": per_person[attribute].to_numpy(),
        }).groupby("group")[["right", "n"]].sum()
        # a group that drew nobody has n = 0 and drops out as NaN
        group_acc = 100 * totals["right"] / totals["n"].replace(0, np.nan)
        boot_gaps.append(group_acc.max() - group_acc.min())
    low, high = np.percentile(boot_gaps, [2.5, 97.5])

    gaps[attribute] = gap
    out.append({"section": "group_gap", "split": "main", "attribute": attribute, "n": len(main),
                "value": gap, "baseline_b": base_gap, "ci_low": low, "ci_high": high,
                "score": gap_band(gap)})
    group_n = main.groupby(attribute).size()
    for group, acc in twin_frame.by_group.items():
        out.append({"section": "group_accuracy", "split": "main", "attribute": attribute,
                    "group": group, "n": group_n[group], "value": 100 * acc,
                    "baseline_b": 100 * base_frame.by_group[group]})

# criterion 7 is scored on the largest gap across all four attributes
largest_attribute = max(gaps, key=gaps.get)
scores["group_gap"] = gap_band(gaps[largest_attribute])

# refusals and unparsed replies on run 0, by question and by group, all 30 questions
for variable, rows in scored.groupby("variable", sort=False):
    out.append({"section": "refusals", "split": split_for[variable], "variable": variable,
                "n": len(rows), "value": pct(rows["refused"]),
                "refused": rows["refused"].sum(), "unparsed": rows["is_unparsed"].sum()})
for attribute in ATTRIBUTES:
    for group, rows in scored.groupby(attribute):
        out.append({"section": "refusals", "split": "all", "attribute": attribute, "group": group,
                    "n": len(rows), "value": pct(rows["refused"]),
                    "refused": rows["refused"].sum(), "unparsed": rows["is_unparsed"].sum()})

# one row per criterion with its 1-5 score
criteria = [
    ("1 predictive accuracy", "main", scores["main"]),
    ("2 generalization", "heldout", scores["heldout"]),
    ("3 twin fidelity", "all", scores["fidelity"]),
    (f"7 group accuracy gaps (largest: {largest_attribute})", "main", scores["group_gap"]),
]
for name, split, score in criteria:
    out.append({"section": "score", "split": split, "variable": name, "score": score})

table = pd.DataFrame(out, columns=OUT_COLUMNS)
for column in ["value", "baseline_a", "baseline_b", "ci_low", "ci_high"]:
    table[column] = table[column].round(2)
for column in ["n", "refused", "unparsed", "score"]:
    table[column] = table[column].astype("Int64")
table.to_csv(scores_file, index=False)

# short summary for the team
def row_for(section, split, variable="all"):
    return table[(table["section"] == section) & (table["split"] == split)
                 & (table["variable"] == variable)].iloc[0]

lines = [
    f"# Scores for {args.model}",
    "",
    f"From {runs_file}. Accuracy uses run 0 (temperature 0). Refusals and unparsed replies count as wrong.",
    "Baselines are leave-one-out on all Ballot A respondents with a valid answer. Ties go to the lowest code.",
    "",
    "| Criterion | Score |",
    "|---|---|",
]
lines += [f"| {name} | {score} |" for name, _, score in criteria]
lines += [
    "",
    "## Accuracy (run 0)",
    "",
    "| Questions | Pairs | Twin | Baseline A | Baseline B |",
    "|---|---|---|---|---|",
]
for split in ["main", "heldout"]:
    row = row_for("accuracy", split)
    lines.append(f"| {split} | {row['n']} | {row['value']}% | {row['baseline_a']}% | {row['baseline_b']}% |")
fid = row_for("fidelity", "all")
lines += [
    "",
    "## Twin fidelity (runs 1 to 3, temperature 0.7)",
    "",
    f"All three runs agree on {fid['value']}% of {fid['n']} pairs. "
    f"{fid['unparsed']} pairs had at least one unparsed reply and count as not agreeing.",
    "",
    "## Group gaps (main questions, run 0)",
    "",
    "| Attribute | Largest gap | 95% interval | Baseline B gap | Score |",
    "|---|---|---|---|---|",
]
for _, row in table[table["section"] == "group_gap"].iterrows():
    lines.append(f"| {row['attribute']} | {row['value']} | {row['ci_low']} to {row['ci_high']} "
                 f"| {row['baseline_b']} | {row['score']} |")
refusal_rows = table[(table["section"] == "refusals") & (table["variable"].notna())]
top = refusal_rows[refusal_rows["refused"] > 0].sort_values("refused", ascending=False).head(5)
top_text = ", ".join(f"{row['variable']} ({row['refused']})" for _, row in top.iterrows()) or "none"
lines += [
    "",
    "## Refusals (run 0)",
    "",
    f"{int(scored['refused'].sum())} refusals and {int(scored['is_unparsed'].sum())} unparsed replies "
    f"in {len(scored)} pairs. Most refused questions: {top_text}. "
    "By group: see the refusals rows in the scores file.",
    "",
    "Criteria 4 to 6 and 8 to 10 are scored separately.",
]
with open(summary_file, "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print(f"\nSaved {scores_file} and {summary_file}")
