.PHONY: setup

setup:
	git submodule update --init --recursive
	uv sync --frozen
