# Draws the fixed respondent sample (80 white, 80 Black, 80 other-race Ballot A
# respondents with complete demographics) and writes the final question list.
# Saves data/processed/sample.csv and data/processed/questions.csv.
# Run from the repo root after src/list_candidates.py: python src/select_sample.py

import pandas as pd
import pyreadstat

DATA_FILE = "data/raw/GSS2024.dta"
CANDIDATES_FILE = "results/candidate_questions.csv"
OUT_FILE = "data/processed/sample.csv"
QUESTIONS_FILE = "data/processed/questions.csv"

MAIN_QUESTIONS = [
    "natsoc", "natchld", "natenrgy", "gunlaw", "colath", "colmslm", "affrmact",
    "wrkwayup", "marblk", "letin1a", "immfate", "immjobs", "fefam", "fechld",
    "premarsx", "homosex", "spanking", "relpersn", "happy", "satfin",
]
HELDOUT_QUESTIONS = [
    "dsndntpay", "acpttg", "chngdocs", "econstat", "satdemoc", "aiworry",
    "techesy", "harmgood1", "emonitor1", "infoprofit",
]

# wording overrides for questions.csv, as (wording, source). Anything not
# listed here uses the codebook text as is, with source "codebook".
# source is where the text came from: codebook, gssrdoc (kjhealy.github.io/gssrdoc,
# which reproduces the GSS Data Explorer text), or adapted when we reworded
# interviewer wording into a self-contained question
NAT_INTRO = ("We are faced with many problems in this country, none of which can be solved "
             "easily or inexpensively. Are we spending too much, too little, or about the right amount on")
TECH_INTRO = ("Here are some statements about technology. Technology includes all kinds of machinery, "
              "equipment, digital devices, and software. How much do you agree or disagree with this statement?")

WORDING_OVERRIDES = {
    # codebook gives only the topic after a "(...)" stem
    "natsoc": (f"{NAT_INTRO} Social Security?", "adapted"),
    "natchld": (f"{NAT_INTRO} assistance for childcare?", "adapted"),
    "natenrgy": (f"{NAT_INTRO} developing alternative energy sources?", "adapted"),
    # codebook versions lean on the earlier question in parentheses or say "such a person"
    "colath": ("Consider somebody who is against all churches and religion. Should such a person "
               "be allowed to teach in a college or university, or not?", "adapted"),
    "colmslm": ("Consider a Muslim clergyman who preaches hatred of the United States. Should such a "
                "person be allowed to teach in a college or university, or not?", "adapted"),
    # gssrdoc wording with the two "strongly or not strongly" follow-ups folded in.
    # note gssrdoc says "discriminates against whites"
    "affrmact": ("Some people say that because of past discrimination, Black people should be given "
                 "preference in hiring and promotion. Others say that such preference in hiring and "
                 "promotion of Black people is wrong because it discriminates against others. What about "
                 "your opinion? Are you for or against preferential hiring and promotion of Black people, "
                 "and do you feel that way strongly or not strongly?", "adapted"),
    # gssrdoc, without the "hand card" interviewer note
    "wrkwayup": ("Do you agree strongly, agree somewhat, neither agree nor disagree, disagree somewhat, "
                 "or disagree strongly with this statement? Irish, Italians, Jewish and many other "
                 "minorities overcame prejudice and worked their way up. Black people should do the "
                 "same without special favors.", "adapted"),
    # gssrdoc, but "What about..." follows the previous item, so it's reworded to stand alone
    "marblk": ("Think about having a close relative marry a Black person. Would you be very in favor of "
               "it happening, somewhat in favor, neither in favor nor opposed to it happening, somewhat "
               "opposed, or very opposed to it happening?", "adapted"),
    # codebook stem ends in "should be", so the answer choices are spelled out
    "letin1a": ("Do you think the number of immigrants to America nowadays should be increased a lot, "
                "increased a little, remain the same as it is, reduced a little, or reduced a lot?", "adapted"),
    # codebook text is cut off; gssrdoc has the full item. reworded from "each of the following statements"
    "immjobs": ('There are different opinions about immigrants from other countries living in America. '
                '(By "immigrants" we mean people who come to settle in America.) How much do you agree or '
                'disagree with this statement? Immigrants take jobs away from people who were born in America.',
                "adapted"),
    # codebook text is cut off; ending from gssrdoc, intro reworded for a single statement
    "fefam": ("Do you strongly agree, agree, disagree, or strongly disagree with this statement? It is "
              "much better for everyone involved if the man is the achiever outside the home and the "
              "woman takes care of the home and family.", "adapted"),
    # codebook opens with "To begin, we have some questions about women" and an ellipsis
    "fechld": ("To what extent do you agree or disagree with this statement? A working mother can "
               "establish just as warm and secure a relationship with her children as a mother who "
               "does not work.", "adapted"),
    # 2024 codebook wording, which stops at "or not wron"; the ending matches gssrdoc
    "premarsx": ("If a man and a woman have sexual relations before marriage, do you think it is always "
                 "wrong, almost always wrong, wrong only sometimes, or not wrong at all?", "codebook"),
    # codebook puts the fill text in brackets. gssrdoc says these were edited
    # after fielding to follow January 2025 federal directives
    "acpttg": ("Do you think American society has gone too far, about far enough, or not far enough in "
               "accepting people whose sex differs from the one they were assigned at birth?", "adapted"),
    "chngdocs": ("Do you think the law should allow people to change their sex on official documents "
                 "like a driver's license to reflect a sex that differs from the one they were assigned "
                 "at birth?", "adapted"),
    # codebook has only the short label; text is verbatim from gssrdoc
    "satdemoc": ("On the whole, are you very satisfied, fairly satisfied, not very satisfied, or not at "
                 "all satisfied with the way democracy works in the United States?", "gssrdoc"),
    "aiworry": ("Overall, how worried, if at all, are you that in the next 10 years machines, computer "
                "programs, and Artificial Intelligence (AI) will take over many of the jobs done by "
                "humans?", "gssrdoc"),
    # gssrdoc stem and item, reworded for a single statement
    "techesy": (f"{TECH_INTRO} Technology makes our lives easier.", "adapted"),
    "harmgood1": (f"{TECH_INTRO} Overall, technology does more harm than good.", "adapted"),
    # gssrdoc stem "...the right to do the following?" joined with the item into one question
    "emonitor1": ("Do you think that the American government should or should not have the right to "
                  "monitor e-mails, social media content and any other personal information exchanged "
                  "on the Internet?", "adapted"),
    # US wording from gssrdoc (includes the "regardless of whether you use the Internet" line),
    # reworded for a single statement
    "infoprofit": ("Private companies offer services in return for personal information such as your "
                   "name, phone number, email address, online-search history, or purchases. Regardless "
                   "of whether you use the Internet yourself, please indicate the extent to which you "
                   "agree or disagree with this statement. I would provide my personal information online "
                   "even though private companies may use it to make a profit.", "adapted"),
}

# "other" was never chosen on Ballot A for these two
DROP_OPTIONS = {"premarsx": [5], "homosex": [5]}

# same missing codes as list_candidates.py
MISSING_CODES = {"d", "i", "n", "s", "x", "y"}
DEMOGRAPHICS = ["age", "sex", "race", "educ", "region", "partyid", "relig", "hispanic"]

PER_RACE = 80
SEED = 435

df, meta = pyreadstat.read_dta(DATA_FILE, user_missing=True)
ballot_a = df[df["ballot"] == 1]

missing = ballot_a[DEMOGRAPHICS].map(lambda v: pd.isna(v) or v in MISSING_CODES)
complete = ballot_a[~missing.any(axis=1)]
print(f"Ballot A: {len(ballot_a)} respondents, {len(complete)} with all of {', '.join(DEMOGRAPHICS)}")

race_labels = meta.value_labels[meta.variable_to_label["race"]]
groups = []
for code in [1, 2, 3]:
    pool = complete[complete["race"] == code]
    print(f"  {race_labels[code]}: {len(pool)} available, drawing {PER_RACE}")
    groups.append(pool.sample(n=PER_RACE, random_state=SEED))

# form and sample aren't twin inputs, but we need form to know which split-form
# questions each person was asked, and sample to tell the oversample apart
sample = pd.concat(groups)[["id"] + DEMOGRAPHICS + ["form", "sample"]]
sample = sample.sort_values("id")
for col in sample.columns:
    sample[col] = sample[col].astype(int)
sample.to_csv(OUT_FILE, index=False)
print(f"\nSaved {len(sample)} respondents to {OUT_FILE}")


def counts(var):
    labels = meta.value_labels[meta.variable_to_label[var]]
    return sample[var].map(labels).value_counts().to_string()


print("\nBy party:\n" + counts("partyid"))
print("\nBy sex:\n" + counts("sex"))
print("\nBy form:\n" + counts("form"))
print("\nFrom the AmeriSpeak oversample (sample=14):", (sample["sample"] == 14).sum())
print("Age range:", sample["age"].min(), "to", sample["age"].max(), "median", sample["age"].median())

candidates = pd.read_csv(CANDIDATES_FILE).set_index("variable")
rows = []
for split, variables in [("main", MAIN_QUESTIONS), ("heldout", HELDOUT_QUESTIONS)]:
    for var in variables:
        wording, source = WORDING_OVERRIDES.get(var, (candidates.loc[var, "question"], "codebook"))
        options = candidates.loc[var, "options"].split("; ")
        options = [opt for opt in options if int(opt.split("=")[0]) not in DROP_OPTIONS.get(var, [])]
        rows.append({
            "variable": var,
            "wording": wording,
            "options": "; ".join(options),
            "split": split,
            "source": source,
        })

questions = pd.DataFrame(rows)
questions.to_csv(QUESTIONS_FILE, index=False)
print(f"\nSaved {len(questions)} questions to {QUESTIONS_FILE} "
      f"({len(MAIN_QUESTIONS)} main, {len(HELDOUT_QUESTIONS)} held out)")
print(questions["source"].value_counts().to_string())
