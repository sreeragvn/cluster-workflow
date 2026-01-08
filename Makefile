.PHONY: help install install-dev sync format lint test clean run run-kmeans run-kmeans-auto run-dbscan run-dbscan-auto run-hierarchical run-gmm run-hdbscan run-meanshift run-spectral run-all mlflow-ui

# Default target
.DEFAULT_GOAL := help

# Variables
PYTHON := python
UV := uv
SRC_DIR := src
TEST_DIR := tests
MAIN := main.py

help: ## Show this help message
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies using uv
	$(UV) sync

install-dev: ## Install development dependencies
	$(UV) sync --extra dev

sync: ## Sync dependencies with lock file
	$(UV) sync

format: ## Format code with black
	$(UV) run black $(SRC_DIR) $(MAIN)
	@echo "Code formatted successfully"

lint: ## Run linters (ruff and mypy)
	@echo "Running ruff..."
	$(UV) run ruff check $(SRC_DIR) $(MAIN)
	@echo "Running mypy..."
	-$(UV) run mypy $(SRC_DIR) $(MAIN)
	@echo "Linting complete"

format-check: ## Check code formatting without making changes
	$(UV) run black --check $(SRC_DIR) $(MAIN)

test: ## Run tests with pytest
	$(UV) run pytest $(TEST_DIR) -v

clean: ## Clean generated files and caches
	@echo "Cleaning generated files..."
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	rm -rf $(SRC_DIR)/**/__pycache__
	rm -rf $(TEST_DIR)/**/__pycache__
	rm -rf dist
	rm -rf build
	rm -rf *.egg-info
	rm -rf logs/*.log
	@echo "Clean complete"

clean-all: clean ## Clean all generated files including data and results
	@echo "Cleaning data and results..."
	rm -rf data/processed/*
	rm -rf data/results/*
	rm -rf mlruns
	rm -rf logs
	@echo "Deep clean complete"

run: ## Run clustering workflow with default config
	$(UV) run $(PYTHON) $(MAIN)

run-kmeans: ## Run K-Means clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=kmeans

run-kmeans-auto: ## Run K-Means with auto-tuning
	$(UV) run $(PYTHON) $(MAIN) --algorithm=kmeans --auto-tune

run-dbscan: ## Run DBSCAN clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=dbscan

run-dbscan-auto: ## Run DBSCAN with auto-tuning
	$(UV) run $(PYTHON) $(MAIN) --algorithm=dbscan --auto-tune

run-hierarchical: ## Run Hierarchical clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=hierarchical

run-gmm: ## Run Gaussian Mixture Model clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=gaussian_mixture

run-hdbscan: ## Run HDBSCAN clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=hdbscan

run-meanshift: ## Run Mean Shift clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=meanshift

run-spectral: ## Run Spectral clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=spectral

run-optics: ## Run OPTICS clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=optics

run-affinity: ## Run Affinity Propagation clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=affinity_propagation

run-birch: ## Run BIRCH clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=birch

run-minibatch: ## Run Mini-Batch K-Means clustering
	$(UV) run $(PYTHON) $(MAIN) --algorithm=minibatch_kmeans

run-autoencoder: ## Run Autoencoder + K-Means clustering (deep learning)
	$(UV) run $(PYTHON) $(MAIN) --algorithm=autoencoder_kmeans

run-dec: ## Run Deep Embedded Clustering (deep learning)
	$(UV) run $(PYTHON) $(MAIN) --algorithm=dec

run-all: ## Run all clustering algorithms sequentially
	@echo "Running all clustering algorithms..."
	$(MAKE) run-kmeans
	$(MAKE) run-dbscan
	$(MAKE) run-hierarchical
	$(MAKE) run-gmm
	$(MAKE) run-hdbscan
	$(MAKE) run-meanshift
	$(MAKE) run-spectral
	$(MAKE) run-optics
	$(MAKE) run-affinity
	$(MAKE) run-birch
	$(MAKE) run-minibatch
	$(MAKE) run-autoencoder
	$(MAKE) run-dec
	@echo "All algorithms completed"

compare: ## Compare all algorithm results and generate report
	$(UV) run $(PYTHON) scripts/compare_algorithms.py

compare-latest: ## Compare only the latest 5 algorithm runs
	$(UV) run $(PYTHON) scripts/compare_algorithms.py --limit 5

mlflow-ui: ## Start MLflow UI server
	$(UV) run mlflow ui --backend-store-uri ./mlruns

jupyter: ## Start Jupyter notebook server
	$(UV) run jupyter notebook notebooks/

setup: install ## Initial setup (install dependencies and create directories)
	@echo "Setting up project structure..."
	mkdir -p data/raw data/processed data/results logs notebooks
	@echo "Setup complete"

check-all: format lint test ## Run all checks (format, lint, test)
	@echo "All checks passed!"
