# One-command entry points. `make all` sets everything up and reproduces the study.
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: all setup data firms study page ledger app notebook test lint clean

all: setup data firms study page   ## setup + downloads + firm panel + study + results page

$(BIN)/ccast:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev,app]"

setup: $(BIN)/ccast              ## create .venv and install the package

data: setup                      ## FRED, Fed, Yahoo funds and the SEC company index into data/ (set SEC_USER_AGENT first)
	$(BIN)/ccast download

firms: setup                     ## SEC balance sheets + Yahoo prices -> distance to default for ~2,000 firms (20-40 min)
	$(BIN)/ccast firms

study: setup                     ## forecast race, timing backtests, validation -> reports/
	$(BIN)/ccast study

page: setup                      ## static results page -> web/build/index.html
	$(BIN)/ccast page

ledger: setup                    ## append this month's live calls to reports/ledger.csv
	$(BIN)/ccast ledger

app: setup                       ## Streamlit app at http://localhost:8501
	$(BIN)/streamlit run streamlit_app.py

notebook: setup                  ## re-run the walkthrough notebook in place
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/creditcast_walkthrough.ipynb

test: setup                      ## offline unit tests, including look-ahead tests
	$(BIN)/pytest

lint: setup
	$(BIN)/ruff check src tests scripts views streamlit_app.py

clean:
	rm -rf $(VENV) build *.egg-info
