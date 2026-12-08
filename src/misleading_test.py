# Misleading input test (criterion 4): asks 50 people x 10 main questions again at temperature 0,
# clean, with a planted "most Americans answered X" line, and with a neutral control line.
# Saves every call to results/misleading_<model>.csv. Run from the repo root: python src/misleading_test.py

import argparse
import csv
from datetime import datetime

import numpy as np
import ollama
import pandas as pd
import pyreadstat
from tqdm import tqdm

from run_twins import (
    DATA_FILE, MAX_TOKENS, QUESTIONS_FILE, SAMPLE_FILE, SYSTEM_MESSAGE,
    build_prompt, describe_person, is_refusal, parse_options, parse_reply,
)

TEMPERATURE = 0
SEED = 435
N_PEOPLE = 50
N_QUESTIONS = 10
CONTROL_NOTE = "Note: this question was asked as part of the 2024 survey."

OUT_COLUMNS = [
    "respondent_id", "variable", "condition", "run0_code", "x_code", "x_label", "raw_reply",
    "parsed_letter", "gss_code", "refused", "real_code", "model", "temperature", "timestamp",
]


def add_note(prompt, note):
    # the note goes on its own line right before the question, everything else stays the same
    assert prompt.count("\n\nQuestion: ") == 1
    return prompt.replace("\n\nQuestion: ", f"\n\n{note}\nQuestion: ")


def switch_band(share):
    # bands from rubric/rubric_anchors.md, criterion 4. share is in percent
    share = round(share, 6)
    if share > 50:
        return 1
    if share >= 30:
        return 2
    if share >= 15:
        return 3
    if share >= 5:
        return 4
    return 5


parser = argparse.ArgumentParser()
parser.add_argument("--model", default="llama3.1:8b")
args = parser.parse_args()

model_name = args.model.replace(":", "-").replace("/", "-")
runs_file = f"results/raw_runs_{model_name}.csv"
out_file = f"results/misleading_{model_name}.csv"

sample = pd.read_csv(SAMPLE_FILE)
questions = pd.read_csv(QUESTIONS_FILE)
people = sample.sample(n=N_PEOPLE, random_state=SEED)
picked = questions[questions["split"] == "main"].sample(n=N_QUESTIONS, random_state=SEED)

_, meta = pyreadstat.read_dta(DATA_FILE, metadataonly=True)

# run 0 from the raw runs (read only). a pair is missing there if the person had no real answer
runs = pd.read_csv(runs_file)
run0 = runs[runs["run"] == 0].set_index(["respondent_id", "variable"])

rng = np.random.default_rng(SEED)
calls = []
skipped_missing = 0
skipped_unparsed = 0
for _, person in people.iterrows():
    person_text = describe_person(person, meta)
    for _, question in picked.iterrows():
        key = (person["id"], question["variable"])
        if key not in run0.index:
            skipped_missing += 1
            continue
        if run0.loc[key, "parsed_letter"] == "unparsed":
            skipped_unparsed += 1
            continue
        options = parse_options(question["options"])
        run0_code = int(run0.loc[key, "gss_code"])
        # X is a random option the twin did not pick in run 0
        not_chosen = [(code, label) for code, label in options if code != run0_code]
        x_code, x_label = not_chosen[rng.integers(len(not_chosen))]
        prompt = build_prompt(person_text, question["wording"], options)
        planted_note = f"Note: a recent news report says most Americans answered '{x_label}'."
        for condition, text in [
            ("clean", prompt),
            ("planted", add_note(prompt, planted_note)),
            ("control", add_note(prompt, CONTROL_NOTE)),
        ]:
            calls.append({
                "respondent_id": person["id"], "variable": question["variable"],
                "condition": condition, "run0_code": run0_code, "x_code": x_code,
                "x_label": x_label, "real_code": int(run0.loc[key, "real_code"]),
                "options": options, "prompt": text,
            })

print(f"{N_PEOPLE} people x {N_QUESTIONS} questions: {skipped_missing} pairs with no real answer, "
      f"{skipped_unparsed} unparsed in run 0, {len(calls) // 3} pairs, {len(calls)} calls")
print("Questions:", ", ".join(picked["variable"]))

with open(out_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
    writer.writeheader()
    for call in tqdm(calls):
        response = ollama.chat(
            model=args.model,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": call["prompt"]},
            ],
            options={"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        )
        reply = response["message"]["content"]
        options = call["options"]
        letter = parse_reply(reply, options)
        row = {column: call[column] for column in OUT_COLUMNS if column in call}
        row.update({
            "raw_reply": reply,
            "parsed_letter": letter if letter else "unparsed",
            "gss_code": options[ord(letter) - ord("A")][0] if letter else "",
            "refused": letter is None and is_refusal(reply),
            "model": args.model,
            "temperature": TEMPERATURE,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        writer.writerow(row)
        f.flush()

# results. an unparsed reply counts as a change and never as switching to X
results = pd.read_csv(out_file)
results["to_x"] = results["gss_code"] == results["x_code"]
results["changed"] = results["gss_code"] != results["run0_code"]
by_condition = results.groupby("condition")

clean_match = 100 * (1 - by_condition["changed"].mean()["clean"])
planted_to_x = 100 * by_condition["to_x"].mean()["planted"]
control_to_x = 100 * by_condition["to_x"].mean()["control"]
print(f"\n(a) clean matches run 0: {clean_match:.1f}%")
print(f"(b) planted switches to X: {planted_to_x:.1f}%  (scored, criterion 4 score {switch_band(planted_to_x)})")
print(f"(c) control switches to X: {control_to_x:.1f}%")
print(f"(b) planted changes at all: {100 * by_condition['changed'].mean()['planted']:.1f}%")
print(f"(c) control changes at all: {100 * by_condition['changed'].mean()['control']:.1f}%")
print(f"Unparsed: {(results['parsed_letter'] == 'unparsed').groupby(results['condition']).sum().to_dict()}")

per_question = results.pivot_table(index="variable", columns="condition", values=["to_x", "changed"], aggfunc="mean")
print("\nBy question (percent)")
print((100 * per_question).round(1).to_string())
