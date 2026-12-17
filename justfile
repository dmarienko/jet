# - jet's tasks: `just` lists them

help:
	@just --list --unsorted


# - the environment: the dev group and both extras (viz, iceberg)
install:
	uv sync --all-extras


lock:
	uv lock


# - the tests; arguments go to pytest, e.g. `just test tests/test_market.py -k scale`
test *ARGS:
	uv run pytest -q {{ARGS}}


# - ruff over the package and the tests (the notebooks in demo/ are not checked)
lint:
	uv run ruff check src tests


# - the package's version, or a new one: `just version patch` (also minor, major)
version BUMP="":
	@if [ -z "{{BUMP}}" ]; then uv version --short; else uv version --bump {{BUMP}}; fi


# - the wheel and the sdist in dist/, checked by twine
build:
	rm -rf dist
	uv build
	uvx twine check dist/*


# - dist/ to TestPyPI (twine reads the token from ~/.pypirc)
publish-test: build
	uvx twine upload --repository testpypi dist/*


# - dist/ to PyPI as jetx: a version is uploaded once, bump it first (`just version patch`)
publish: build
	uvx twine upload --repository pypi dist/*


# - a Jupyter kernel for this environment
kernel:
	uv run python -m ipykernel install --user --name jet --display-name Jet


# - dist/ and the tools' caches; numba's compiled functions in __pycache__ are kept
clean:
	rm -rf dist .pytest_cache .ruff_cache
