# SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
# SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
# SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
# SPDX-License-Identifier: Apache-2.0

# Makefile - llm8-trainer (library repo)
#
# Self-contained dev controls for THIS library. Pins other llm8 repos by git
# tag; never local path dependencies.

SHELL := /bin/bash
CARGO ?= cargo
RELEASE ?=

.PHONY: help build test lint tag clean

help: ## Show this help
	@echo "llm8-trainer (library)"
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## Build the crate (dev profile; RELEASE=--release for release)
	@$(CARGO) build --workspace $(RELEASE)

test: ## Run every test suite
	@$(CARGO) test --workspace $(RELEASE)

lint: ## cargo fmt --all -- --check
	@$(CARGO) fmt --all -- --check

tag: ## Print this crate's pin tag
	@v=$$(awk -F'"' '/^version = /{print $$2; exit}' Cargo.toml); echo "trainer-v$$v"

clean: ## cargo clean
	@$(CARGO) clean
