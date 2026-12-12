.PHONY: install test bench report demo live
install:
	pip install -r requirements.txt
test:
	python -m pytest -q
bench:
	python -m ontolean.bench
report:
	python -m ontolean.report
demo:
	python demo.py
live:   ## needs ANTHROPIC_API_KEY; small smoke run
	python -m ontolean.bench --live --limit 20 --agents B1_naive_react L5_literature_combo OntoLean --out results_live
