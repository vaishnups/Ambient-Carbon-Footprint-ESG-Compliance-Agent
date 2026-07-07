# Makefile for ESG Carbon Footprint Compliance Agent

.PHONY: install playground generate-traces grade

install:
	uv sync

playground:
	agents-cli playground --port 8080

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml

