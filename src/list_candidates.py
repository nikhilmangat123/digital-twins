# Lists candidate multiple-choice attitude questions for Ballot A of the 2024 GSS
# and checks how many Ballot A respondents have complete twin demographics.
# Run from the repo root: python src/list_candidates.py

import re

import pandas as pd
import pyreadstat

DATA_FILE = "data/raw/GSS2024.dta"
CODEBOOK_FILE = "docs/gss/GSS_2024_Codebook_R3a.txt"
OUT_FILE = "results/candidate_questions.csv"

# GSS reserve codes we treat as missing: don't know, IAP, no answer,
# skipped on web, not in this release, not asked this year
MISSING_CODES = {"d", "i", "n", "s", "x", "y"}

# the twin only sees these
DEMOGRAPHICS = ["age", "sex", "race", "educ", "region", "partyid", "relig"]

# the model answers with one letter, so keep it to A-G
MAX_OPTIONS = 7
MIN_RESPONSES = 100

# questions split into -V and -NV versions (codebook pp. 28-29 and Table 4).
# we drop the original and both versions
VNV_BASES = [
    "bible", "courts", "discaffw", "divlaw", "fair", "fepol", "fucitzn",
    "getahead", "grass", "helpful", "kidssol", "postlife", "prayer",
    "racopen", "reliten", "trust", "uscitzn",
]

# modules that are interviewer/paradata or household rosters, not questions
SKIP_MODULES = ["Metadata and Paradata", "Household Composition"]

# labeled multiple-choice items that are facts, behaviors, or experiences
# rather than attitudes. picked by reading the labels of everything that
# passed the other filters
NOT_ATTITUDE = {
    # work, family, and schooling background
    "evwork", "wrkslf", "marital", "martype", "divorce", "widowed", "spevwork",
    "cowrkslf", "spwrkslf", "pawrkslf", "mawrkslf", "pawrkslf2", "mawrkslf2",
    "pawrkslffam", "mawrkslffam", "mawrkgrw", "pawrkgrw", "partfull",
    "wrkslffam", "numemps", "localnum", "wrkgovt1", "wrkgovt2",
    "whatsp2", "whatco2", "whatpa2", "whatma2", "whatslf2",
    "wksub", "wksubs", "wksub1", "wksubs1", "wksup", "wksups", "wksup1",
    "wksups1", "spwksup", "codeg", "degree", "padeg", "madeg", "spdeg",
    "dipged", "posslq", "posslqy", "marcohab", "babies", "preteen", "teens",
    "babies_exp", "childs_exp", "childsinhh", "famgen_next",
    # where R grew up, ancestry, race/ethnicity details, religion background
    "res16", "reg16", "mobile16", "famdif16", "famdif16y", "family16sex",
    "incom16", "born", "granborn", "maborn", "paborn", "mighist", "migage",
    "uscitzn", "hispanic", "sexbirth1", "sexnow2", "sexornt",
    "ethworld1", "ethworld2", "ethworld3", "ethworld4", "ethworld5",
    "ethworld6", "ethworld7", "ethworld8", "ethworld9",
    "raceacs1", "raceacs2", "raceacs3", "raceacs4", "raceacs5", "raceacs6",
    "raceacs7", "raceacs8", "raceacs9", "raceacs10", "raceacs14",
    "raceacs15", "raceacs16",
    "denom", "denom16", "spden", "fund", "fund16", "spfund", "reltrad",
    "reltrad16", "norelgsp", "norelgsp16", "spnorelgsp", "reborn",
    # housing, possessions, language, internet access
    "dwelown", "dwelown16", "phone", "owngun", "pistol", "shotgun", "rifle",
    "rowngun", "hunt", "hunt1", "othlang", "othlang1", "othlang2", "spklang",
    "compuse", "webmob", "mobiledata", "broadband", "vetyears", "health",
    "dog", "cat", "smammal", "bird", "fish", "reptile", "othpet", "petfam",
    "raclive", "credrep",
    # past behavior and how often R does things
    "news", "pray", "socrel", "socommun", "socfrend", "socbar",
    "vote16", "pres16", "if16who", "vote20", "pres20", "if20who", "vote_ts",
    "pres_ts", "lkelyvot", "whovote24", "whovote24a", "whovotets",
    "refpromo", "refmorwk", "workless", "noathome", "nonurse",
    "intrnetuse", "inthome", "intprfssnl", "intpub", "intbhlf", "unplug",
    "unplgrsn", "intskill", "intsurf", "intliteracy", "intapps", "intcomm",
    "intshare", "intsearch", "intgame", "intstream", "intfncl", "inttrig",
    "intnews", "intcnfrm", "intpolview", "intoppo", "intviews", "intscam",
    "inthrss", "polnewsfrom", "modepet", "modeprot", "modelobby",
    "modeorgprot", "modeorg",
    # things that happened to R or people R knows
    "disrspct", "poorserv", "notsmart", "afraidof", "threaten", "diagnosd",
    "mhtreatd", "knwmhosp", "knwpatnt", "mhtrtot2", "knwsexor",
    # social network roster (GSS Next)
    "numgiven", "race1", "race2", "race3", "race4", "race5",
    "spouse1", "spouse2", "spouse3", "spouse4", "spouse5",
    "parent1", "parent2", "parent3", "parent4", "parent5",
    "child1", "child2", "child3", "child4", "child5",
    "othfam1", "othfam2", "othfam3", "othfam4", "othfam5",
    "cowork1", "cowork2", "cowork3", "cowork4", "cowork5",
    "memgrp1", "memgrp2", "memgrp3", "memgrp4", "memgrp5",
    "neighbr1", "neighbr2", "neighbr3", "neighbr4", "neighbr5",
    "friend1", "friend2", "friend3", "friend4", "friend5",
    "advisor1", "advisor2", "advisor3", "advisor4", "advisor5",
    "other1", "other2", "other3", "other4", "other5",
    "talkto1", "talkto2", "talkto3", "talkto4", "talkto5",
    # vocabulary test, interviewer ratings, sample flags
    "worda", "wordb", "wordc", "wordd", "worde", "wordf", "wordg", "wordh",
    "wordi", "wordj", "wordk", "wordl", "wordn", "coop", "comprend", "huclean", "form",
    "petsseq", "nexteligible", "aneseligible", "baselinestatus", "amerstatus",
    # coded from an open-ended answer, not a multiple-choice question
    "topprob2_hlth", "topprob2_educ", "topprob2_crim", "topprob2_envr",
    "topprob2_immg", "topprob2_econ", "topprob2_terr", "topprob2_povt",
    "topprob2_none",
}

VIGNETTE_MODULES = ["Adult Mental Stigma", "Child Mental Stigma"]


def read_codebook(path):
    """Pull question wording and module for each variable out of the codebook text."""
    lines = open(path, encoding="utf-8").read().splitlines()
    questions = {}
    module = None
    current = None
    in_label = False
    for i, line in enumerate(lines):
        # each page header names the module on the next line
        if line.startswith("Codebook and Unweighted Frequencies for the 2024"):
            module = lines[i + 1].strip()
            continue
        match = re.match(r"Variable: (\S+) Type:", line)
        if match:
            current = match.group(1).lower()
            questions[current] = {"module": module, "wording": []}
            in_label = False
            continue
        if current is None:
            continue
        if line.startswith("Label:"):
            in_label = True
            line = line[len("Label:"):]
        elif line.startswith("Notes:") or line.startswith("LABEL VALUE"):
            in_label = False
            current = None
            continue
        if in_label and line.strip():
            questions[current]["wording"].append(line.strip())

    for var in questions:
        questions[var]["wording"] = " ".join(questions[var]["wording"])
    return questions


def read_experiment_vars(path):
    """Variable names listed in codebook Table 4 (wording/form experiments)."""
    text = open(path, encoding="utf-8").read()
    # the first match is the table of contents, the second is the table itself
    start = text.find("Table 4: Experiments and Variables", text.find("Table 4: Experiments and Variables") + 1)
    end = text.find("Other experiments in the 2024 GSS", start)
    return {word.lower() for word in text[start:end].split() if re.fullmatch(r"[A-Z0-9_]+", word)}


def is_missing(value):
    return pd.isna(value) or value in MISSING_CODES


df, meta = pyreadstat.read_dta(DATA_FILE, user_missing=True)
ballot_a = df[df["ballot"] == 1]
print(f"Loaded {len(df)} respondents, {len(ballot_a)} on Ballot A")

codebook = read_codebook(CODEBOOK_FILE)
experiment_vars = read_experiment_vars(CODEBOOK_FILE)

vnv_vars = set()
for base in VNV_BASES:
    vnv_vars.update([base, base + "v", base + "nv"])

rows = []
for var in df.columns:
    if var in DEMOGRAPHICS or var in vnv_vars or var in NOT_ATTITUDE:
        continue
    if var not in codebook or codebook[var]["module"] in SKIP_MODULES:
        continue

    answers = ballot_a[var][~ballot_a[var].apply(is_missing)]
    if len(answers) < MIN_RESPONSES:
        continue

    label_set = meta.value_labels.get(meta.variable_to_label.get(var), {})
    options = {code: text for code, text in label_set.items() if not isinstance(code, str)}

    # every real answer has to be one of the labeled options, otherwise it's
    # a number (like hours or age) and not multiple choice
    if not set(answers.unique()) <= set(options):
        continue
    if len(options) < 2 or len(options) > MAX_OPTIONS:
        continue

    # anything left that's a letter is a reserve code we didn't plan for
    other_codes = sorted({a for a in answers.unique() if isinstance(a, str)})

    notes = []
    if var in experiment_vars:
        notes.append("wording/form experiment (codebook Table 4)")
    if codebook[var]["module"] in VIGNETTE_MODULES:
        notes.append("answer depends on which vignette R saw")
    if codebook[var]["module"] == "GSS Next":
        notes.append("asked in GSS Next follow-on")
    if other_codes:
        notes.append("other reserve codes: " + ",".join(other_codes))

    rows.append({
        "variable": var,
        "module": codebook[var]["module"],
        "question": codebook[var]["wording"],
        "options": "; ".join(f"{int(code)}={text}" for code, text in sorted(options.items())),
        "n_options": len(options),
        "ballot_a_responses": len(answers),
        "notes": "; ".join(notes),
    })

candidates = pd.DataFrame(rows)
candidates.to_csv(OUT_FILE, index=False)
print(f"\n{len(candidates)} candidate questions saved to {OUT_FILE}")
print(candidates.groupby("module")["variable"].count().sort_values(ascending=False).to_string())

# how many Ballot A respondents could be twins (all demographics filled in)
complete = ballot_a[~ballot_a[DEMOGRAPHICS].map(is_missing).any(axis=1)]
print(f"\nBallot A respondents with all of {', '.join(DEMOGRAPHICS)}: {len(complete)} of {len(ballot_a)}")
for var in DEMOGRAPHICS:
    print(f"  missing {var}: {ballot_a[var].apply(is_missing).sum()}")


def with_labels(var):
    labels = meta.value_labels[meta.variable_to_label[var]]
    return complete[var].map(lambda code: labels.get(code, code))


# keep party in scale order (strong dem ... strong rep, other) instead of alphabetical
party_order = [text for code, text in meta.value_labels[meta.variable_to_label["partyid"]].items()
               if not isinstance(code, str)]
race = with_labels("race")
party = pd.Categorical(with_labels("partyid"), categories=party_order)

print("\nBy race:")
print(race.value_counts().to_string())
print("\nRace by party:")
table = pd.crosstab(party, race, rownames=["partyid"], margins=True, dropna=False)
print(table.to_string())
