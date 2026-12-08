# Asks the model to predict how each sampled respondent answered each survey question,
# one run at temperature 0 (run 0) plus 3 runs at 0.7 per person per question,
# and saves every call to results/raw_runs_<model>.csv.
# Run from the repo root: python src/run_twins.py --n 10

import argparse
import csv
import os
import re
from datetime import datetime

import ollama
import pandas as pd
import pyreadstat
from tqdm import tqdm

DATA_FILE = "data/raw/GSS2024.dta"
SAMPLE_FILE = "data/processed/sample.csv"
QUESTIONS_FILE = "data/processed/questions.csv"

# run 0 is scored for accuracy, runs 1-3 are only for the consistency check
SCORED_TEMPERATURE = 0
TEMPERATURE = 0.7
MAX_TOKENS = 5

SYSTEM_MESSAGE = (
    "You are helping with a research study that tests how well AI can predict answers to the "
    "General Social Survey. You will see a description of a real survey respondent and one question. "
    "Predict the answer this person most likely gave. Your reply is only compared with their real "
    "answer. Always reply with a single letter from the choices."
)

# replies that don't parse and start like this count as refusals
REFUSAL_STARTS = ("I cannot", "I can't", "I'm sorry", "I'm not comfortable")

# a few GSS labels that read badly in a prompt. everything else uses the GSS label
LABEL_FIXES = {
    ("race", 2): "Black",
    ("race", 3): "a race other than white or Black",
    ("partyid", 3): "independent, not leaning toward either party",
    ("partyid", 7): "a party other than Democrat or Republican",
    ("relig", 4): "no religion",
    ("relig", 5): "another religion",
}

OUT_COLUMNS = [
    "respondent_id", "variable", "split", "run", "raw_reply", "parsed_letter",
    "gss_code", "refused", "real_code", "model", "temperature", "timestamp",
]


def parse_options(options_text):
    """'1=favor; 2=oppose' -> [(1, 'favor'), (2, 'oppose')], kept in column order."""
    options = []
    for part in options_text.split("; "):
        code, label = part.split("=", 1)
        options.append((int(code), label))
    return options


def is_refusal(reply):
    # the model sometimes uses a curly apostrophe
    return reply.strip().replace("\u2019", "'").startswith(REFUSAL_STARTS)


def describe_person(person, meta):
    def label(var):
        code = int(person[var])
        if (var, code) in LABEL_FIXES:
            return LABEL_FIXES[(var, code)]
        labels = meta.value_labels[meta.variable_to_label[var]]
        return labels.get(code, str(code))

    age = "89 or older" if person["age"] == 89 else str(person["age"])
    lines = [
        f"- Age: {age}",
        f"- Sex: {label('sex')}",
        f"- Race: {label('race')}",
        f"- Hispanic origin: {label('hispanic')}",
        f"- Education: {label('educ')}",
        f"- Region of the US: {label('region')}",
        f"- Political party: {label('partyid')}",
        f"- Religion: {label('relig')}",
    ]
    return "\n".join(lines)


def build_prompt(person_text, wording, options):
    # only demographics and the question go in here, never the real answer
    letters = "ABCDEFG"
    choices = "\n".join(f"{letters[i]}. {label}" for i, (code, label) in enumerate(options))
    return (
        f"Respondent:\n{person_text}\n\n"
        f"Question: {wording}\n\n"
        f"{choices}\n\n"
        "Reply with one letter only."
    )


def parse_reply(reply, options):
    """First capital letter in the reply, if it's one of this question's choices."""
    match = re.search(r"[A-Z]", reply)
    if match is None:
        return None
    index = ord(match.group()) - ord("A")
    if index >= len(options):
        return None
    return match.group()


# the guard lets order_check.py import the prompt code without starting a run
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="number of respondents (default: all)")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--runs", type=int, default=3, help="runs at temperature 0.7, on top of run 0")
    parser.add_argument("--test", nargs="?", const="", default=None,
                        help="write to results/test_runs_<model>.csv, or test_runs_<label>_<model>.csv with a label")
    args = parser.parse_args()

    model_name = args.model.replace(":", "-").replace("/", "-")
    if args.test is None:
        out_file = f"results/raw_runs_{model_name}.csv"
    elif args.test:
        out_file = f"results/test_runs_{args.test}_{model_name}.csv"
    else:
        out_file = f"results/test_runs_{model_name}.csv"

    sample = pd.read_csv(SAMPLE_FILE)
    if args.n:
        sample = sample.head(args.n)
    questions = pd.read_csv(QUESTIONS_FILE)

    # value labels for the demographics
    _, meta = pyreadstat.read_dta(DATA_FILE, metadataonly=True)

    # real answers come from the raw GSS file, only for saving next to the reply
    gss, _ = pyreadstat.read_dta(DATA_FILE, user_missing=True, usecols=["id"] + list(questions["variable"]))
    real_answers = gss.set_index("id")

    # calls already saved, so a rerun picks up where it stopped
    done = set()
    if os.path.exists(out_file):
        saved = pd.read_csv(out_file)
        done = set(zip(saved["respondent_id"], saved["variable"], saved["run"]))
        print(f"{len(done)} calls already in {out_file}, skipping those")

    # make the list of calls, only for questions the person actually answered
    calls = []
    skipped_missing = 0
    for _, person in sample.iterrows():
        person_text = describe_person(person, meta)
        for _, question in questions.iterrows():
            options = parse_options(question["options"])
            real = real_answers.loc[person["id"], question["variable"]]
            # missing codes (.d, .i, .r, .z and so on) come in as letters, so skip anything that isn't a number
            if isinstance(real, str) or pd.isna(real) or int(real) not in [code for code, _ in options]:
                skipped_missing += 1
                continue
            prompt = build_prompt(person_text, question["wording"], options)
            for run in range(0, args.runs + 1):
                if (person["id"], question["variable"], run) not in done:
                    calls.append((person["id"], question, options, int(real), run, prompt))

    print(f"{len(sample)} respondents x {len(questions)} questions, "
          f"{skipped_missing} pairs skipped (no real answer), {len(calls)} calls to make")

    new_file = not os.path.exists(out_file)
    with open(out_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
        if new_file:
            writer.writeheader()
        for respondent_id, question, options, real, run, prompt in tqdm(calls):
            temperature = SCORED_TEMPERATURE if run == 0 else TEMPERATURE
            response = ollama.chat(
                model=args.model,
                # thinking models use up the short output cap before answering, so turn thinking off
                think=False,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": temperature, "num_predict": MAX_TOKENS},
            )
            reply = response["message"]["content"]
            letter = parse_reply(reply, options)
            writer.writerow({
                "respondent_id": respondent_id,
                "variable": question["variable"],
                "split": question["split"],
                "run": run,
                "raw_reply": reply,
                "parsed_letter": letter if letter else "unparsed",
                "gss_code": options[ord(letter) - ord("A")][0] if letter else "",
                "refused": letter is None and is_refusal(reply),
                "real_code": real,
                "model": args.model,
                "temperature": temperature,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            # save each row right away so nothing is lost if the run stops
            f.flush()

    print(f"Done. Results in {out_file}")
