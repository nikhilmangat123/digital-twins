# Evaluating AI Digital Twins (DS 435 Capstone)

## Setup
1. `python3 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. Install Ollama (ollama.com), then pull a small model, e.g. `ollama pull llama3.1:8b`
4. Download one year of the GSS from NORC (gss.norc.org) as a Stata (.dta) file and put it in data/raw/

## Layout
- docs/ - assignment, project plan, data ethics toolkit and guidebook, decision log
- data/raw, data/processed - GSS files (raw is not committed)
- src/ - scripts
- results/ - model outputs, metrics, figures
- rubric/ - rubric and scoring matrix
- paper/, slides/ - final deliverables

Every design choice goes in docs/decision_log.md.
