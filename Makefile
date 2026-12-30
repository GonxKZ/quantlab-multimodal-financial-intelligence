# The continuous integration runs these same targets.
.DEFAULT_GOAL := help
SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.PHONY: help setup check lint types test network native native-lint bench package image image-check security secrets code advisories licences workflows

RUN := uv run --no-sync
WORKERS ?= 4# processes of pytest: each one that trains a network holds half a gigabyte
KERNEL := $(wildcard native/*.hpp native/*.cpp native/tests/*.cpp)
SCANNER := scripts/ci/tool
IMAGE := quantlab
export PYTHONPATH := scripts

help: ## list the targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{ printf "%-12s %s\n", $$1, $$2 }'

setup: ## install what the checks need: every library, without a graphics card
	uv sync --frozen --extra cpu --extra text --extra foundation --extra serve

check: lint types test ## what has to pass before a commit

lint: ## format and rules of Ruff
	$(RUN) ruff format --check .
	$(RUN) ruff check .

types: ## Pyright, in strict mode
	$(RUN) pyright

test: ## every test that needs neither the network nor a graphics card
	$(RUN) pytest -n $(WORKERS)

network: ## the tests that download something small
	$(RUN) pytest -m network

native: ## build the native kernel again with AddressSanitizer and UBSan, and test it
	cmake --preset sanitizers
	cmake --build --preset sanitizers
	ctest --preset sanitizers

native-lint: ## clang-format and clang-tidy on the native kernel
	$(RUN) clang-format --dry-run --Werror $(KERNEL)
	cmake --preset sanitizers
	$(RUN) clang-tidy --quiet -p build/sanitizers $(filter %.cpp,$(KERNEL))

bench: ## how many times faster the native kernel is than arch and SciPy, on this machine
	OPENBLAS_NUM_THREADS=1 $(RUN) python native/bench.py

package: ## build the wheel and try it in an empty environment
	rm -rf dist
	uv build --quiet
	scripts/ci/package.sh

image: ## build the image: CPU and API
	docker build --tag $(IMAGE) .

image-check: ## start the image without privileges, and look for advisories and licences inside
	$(SCANNER) hadolint hadolint Dockerfile
	scripts/ci/image.sh $(IMAGE)
	mkdir -p build
	python3 -m ci.exceptions --trivy build/trivyignore.yaml
	docker save --output build/image.tar $(IMAGE)
	$(SCANNER) trivy image --input build/image.tar --scanners vuln --ignore-unfixed --severity HIGH,CRITICAL \
	  --ignorefile build/trivyignore.yaml --exit-code 1
	$(SCANNER) trivy image --input build/image.tar --scanners license --format json --quiet > build/image-licences.json
	python3 -m ci.licences build/image-licences.json

security: secrets code advisories licences workflows ## every scanner but the ones of the image; it needs Docker

secrets: ## passwords and keys, in the whole history
	$(SCANNER) gitleaks git --redact --no-banner .

code: ## Bandit and Semgrep
	$(RUN) bandit --quiet --recursive --severity-level medium src scripts
	$(SCANNER) semgrep semgrep scan --error --config p/python --config p/security-audit \
	  --config p/dockerfile --config p/github-actions .

advisories: ## known vulnerabilities of every locked package, and the date of each exception
	mkdir -p build
	$(RUN) python -m ci.exceptions --trivy build/trivyignore.yaml
	$(RUN) python -m ci.audit
	$(SCANNER) trivy fs --scanners vuln --ignorefile build/trivyignore.yaml --exit-code 1 uv.lock

licences: ## the licence of every installed package has been read by somebody
	$(SCANNER) trivy rootfs --scanners license --format json --quiet .venv > build/licences.json
	$(RUN) python -m ci.licences build/licences.json

workflows: ## actionlint and zizmor
	$(SCANNER) actionlint -color
	$(RUN) zizmor .github
