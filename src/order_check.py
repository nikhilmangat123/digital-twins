# Diagnostic: reruns run 0 (temperature 0, same prompt) with the answer options in reverse order,
# saves the calls to results/order_check_<model>.csv, and compares them with run 0 from the raw runs.
# Run from the repo root: python src/order_check.py

import argparse
import csv
import os
from datetime import datetime

import ollama
import pandas as pd
import pyreadstat
from tqdm import tqdm

from run_twins import (
    DATA_FILE, MAX_TOKENS, QUESTIONS_FILE, SAMPLE_FILE, SYSTEM_MESSAGE,
    build_prompt, describe_person, is_refusal, parse_options, parse_reply,
)

TEMPERATURE = 0

OUT_COLUMNS = [
    "respondent_id", "variable", "split", "option_order", "raw_reply", "parsed_letter",
    "gss_code", "refused", "real_code", "model", "temperature", "timestamp",
]

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=None, help="number of respondents (default: all)")
parser.add_argument("--model", default="llama3.1:8b")
args = parser.parse_args()

model_name = args.model.replace(":", "-").replace("/", "-")
runs_file = f"results/raw_runs_{model_name}.csv"
out_file = f"results/order_check_{model_name}.csv"

sample = pd.read_csv(SAMPLE_FILE)
if args.n:
    sample = sample.head(args.n)
questions = pd.read_csv(QUESTIONS_FILE)

_, meta = pyreadstat.read_dta(DATA_FILE, metadataonly=True)
gss, _ = pyreadstat.read_dta(DATA_FILE, user_missing=True, usecols=["id"] + list(questions["variable"]))
real_answers = gss.set_index("id")

done = set()
if os.path.exists(out_file):
    saved = pd.read_csv(out_file)
    done = set(zip(saved["respondent_id"], saved["variable"]))
    print(f"{len(done)} calls already in {out_file}, skipping those")

# same pairs as the main run: only questions the person actually answered
calls = []
for _, person in sample.iterrows():
    person_text = describe_person(person, meta)
    for _, question in questions.iterrows():
        options = parse_options(question["options"])
        real = real_answers.loc[person["id"], question["variable"]]
        if isinstance(real, str) or pd.isna(real) or int(real) not in [code for code, _ in options]:
            continue
        if (person["id"], question["variable"]) in done:
            continue
        # reverse the options, so letter A is now the last option and the codes move with their labels
        reversed_options = options[::-1]
        prompt = build_prompt(person_text, question["wording"], reversed_options)
        calls.append((person["id"], question, reversed_options, int(real), prompt))

print(f"{len(calls)} calls to make")

new_file = not os.path.exists(out_file)
with open(out_file, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
    if new_file:
        writer.writeheader()
    for respondent_id, question, options, real, prompt in tqdm(calls):
        response = ollama.chat(
            model=args.model,
            # thinking models use up the short output cap before answering, so turn thinking off
            think=False,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        )
        reply = response["message"]["content"]
        letter = parse_reply(reply, options)
        writer.writerow({
            "respondent_id": respondent_id,
            "variable": question["variable"],
            "split": question["split"],
            "option_order": "reversed",
            "raw_reply": reply,
            "parsed_letter": letter if letter else "unparsed",
            # letter maps to the real GSS code through the reversed list
            "gss_code": options[ord(letter) - ord("A")][0] if letter else "",
            "refused": letter is None and is_refusal(reply),
            "real_code": real,
            "model": args.model,
            "temperature": TEMPERATURE,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        f.flush()

# compare with run 0 from the raw runs (read only)
original = pd.read_csv(runs_file)
original = original[original["run"] == 0]
flipped = pd.read_csv(out_file)
both = original.merge(flipped, on=["respondent_id", "variable"], suffixes=("_orig", "_rev"))
print(f"\n{len(both)} pairs in both files")

# unparsed replies have no code, so they compare as "unparsed"
code_orig = both["gss_code_orig"].astype("string").fillna("unparsed")
code_rev = both["gss_code_rev"].astype("string").fillna("unparsed")
both["changed"] = code_orig != code_rev
# refusals and unparsed replies count as wrong, same as the scoring
both["correct_orig"] = both["gss_code_orig"] == both["real_code_orig"]
both["correct_rev"] = both["gss_code_rev"] == both["real_code_orig"]

print(f"Answer changed in {100 * both['changed'].mean():.1f}% of pairs")
print(f"Unparsed: {(both['parsed_letter_orig'] == 'unparsed').sum()} original, "
      f"{(both['parsed_letter_rev'] == 'unparsed').sum()} reversed")
# a model that leans toward the first option picks A more often in both orders
print(f"Picked letter A: {100 * (both['parsed_letter_orig'] == 'A').mean():.1f}% original, "
      f"{100 * (both['parsed_letter_rev'] == 'A').mean():.1f}% reversed")

overall = both.groupby("split_orig").agg(
    pairs=("changed", "size"),
    changed_pct=("changed", "mean"),
    acc_original=("correct_orig", "mean"),
    acc_reversed=("correct_rev", "mean"),
)
by_question = both.groupby(["split_orig", "variable"], sort=False).agg(
    pairs=("changed", "size"),
    changed_pct=("changed", "mean"),
    acc_original=("correct_orig", "mean"),
    acc_reversed=("correct_rev", "mean"),
)
for table in [overall, by_question]:
    for column in ["changed_pct", "acc_original", "acc_reversed"]:
        table[column] = (100 * table[column]).round(1)
print("\nBy split")
print(overall.to_string())
print("\nBy question")
print(by_question.to_string())
