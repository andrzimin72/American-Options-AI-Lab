# ==============================================================================
# AMERICAN OPTIONS AI LAB - MASTER MAKEFILE
# ==============================================================================
# A comprehensive automation script for the quantitative AI laboratory.
# Version: 5.2.0
#
# Usage:
#   make help          - Show all available commands
#   make setup         - Complete project setup
#   make test          - Run the test suite
#   make dashboard     - Start the web dashboard
#   make docker-up     - Start Docker Compose stack
# ==============================================================================

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
SHELL := /bin/bash
PYTHON := python3
PIP := pip
PROJECT_NAME := american_option_ai_lab
VERSION := 5.2.0

# Load environment variables from .env
ifneq (,$(wildcard ./.env))
    include .env
    export
endif

# Directories
MODELS_DIR := $(or $(MODEL_DIR),./models)
OUTPUTS_DIR := $(or $(OUTPUT_DIR),./outputs)
LOGS_DIR := $(or $(LOG_DIR),./logs)

# Colors for terminal output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[1;33m
RED := \033[0;31m
NC := \033[0m # No Color

# ------------------------------------------------------------------------------
# Default Target
# ------------------------------------------------------------------------------
.DEFAULT_GOAL := help

# ==============================================================================
# HELP
# ==============================================================================
.PHONY: help
help: ## 📖 Show this help message
	@echo ""
	@echo "$(BLUE)╔════════════════════════════════════════════════════════════════╗$(NC)"
	@echo "$(BLUE)║  $(GREEN)🏛️  AMERICAN OPTIONS AI LAB - MAKEFILE COMMANDS$(BLUE)                ║$(NC)"
	@echo "$(BLUE)║  $(YELLOW)Version: $(VERSION)$(BLUE)                                              ║$(NC)"
	@echo "$(BLUE)╚════════════════════════════════════════════════════════════════╝$(NC)"
	@echo ""
	@echo "$(GREEN)📦 SETUP & INSTALLATION$(NC)"
	@grep -E '^(install|setup|venv|deps):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(GREEN)🧪 TESTING & VALIDATION$(NC)"
	@grep -E '^(test|test-.*|lint|format|check):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(GREEN)🧠 TRAINING PIPELINES$(NC)"
	@grep -E '^(train-.*):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(GREEN)🎨 DASHBOARD & DEPLOYMENT$(NC)"
	@grep -E '^(dashboard|api|frontend|backend):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(GREEN)🐳 DOCKER & CONTAINERS$(NC)"
	@grep -E '^(docker-.*):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(GREEN)📊 MONITORING & OBSERVABILITY$(NC)"
	@grep -E '^(monitor|prometheus|grafana|alertmanager):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(GREEN)🧹 MAINTENANCE$(NC)"
	@grep -E '^(clean|logs|reset|backup|restore):.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""

# ==============================================================================
# SETUP & INSTALLATION
# ==============================================================================
.PHONY: install
install: ## 📦 Install all dependencies from requirements.txt
	@echo "$(GREEN)📦 Installing dependencies...$(NC)"
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .
	@echo "$(GREEN)✅ Installation complete!$(NC)"

.PHONY: setup
setup: venv install ## 🚀 Complete project setup (venv + dependencies)
	@echo "$(GREEN)🎉 Project setup complete!$(NC)"
	@echo "$(YELLOW)Next steps:$(NC)"
	@echo "  1. Copy .env.example to .env: $(BLUE)cp .env.example .env$(NC)"
	@echo "  2. Edit .env with your API keys and passwords"
	@echo "  3. Run tests: $(BLUE)make test$(NC)"
	@echo "  4. Start dashboard: $(BLUE)make dashboard$(NC)"

.PHONY: venv
venv: ## 🐍 Create Python virtual environment
	@echo "$(GREEN)🐍 Creating virtual environment...$(NC)"
	$(PYTHON) -m venv venv
	@echo "$(GREEN)✅ Virtual environment created at ./venv$(NC)"
	@echo "$(YELLOW)Activate with: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)$(NC)"

.PHONY: deps
deps: ## 📋 Show installed dependencies
	$(PIP) list

# ==============================================================================
# TESTING & VALIDATION
# ==============================================================================
.PHONY: test
test: ## 🧪 Run the full test suite
	@echo "$(GREEN)🧪 Running test suite...$(NC)"
	$(PYTHON) tests/run_all_tests.py

.PHONY: test-verbose
test-verbose: ## 🧪 Run tests with verbose output
	@echo "$(GREEN)🧪 Running tests (verbose)...$(NC)"
	$(PYTHON) tests/run_all_tests.py --verbose

.PHONY: test-fast
test-fast: ## ⚡ Run tests (skip integration tests)
	@echo "$(GREEN)⚡ Running fast tests (no network)...$(NC)"
	$(PYTHON) tests/run_all_tests.py --skip-integration

.PHONY: test-mdp
test-mdp: ## 🧮 Test MDP pricers only
	@echo "$(GREEN)🧮 Testing MDP pricers...$(NC)"
	pytest tests/test_mdp_pricers.py -v

.PHONY: test-envs
test-envs: ## 🏦 Test RL environments only
	@echo "$(GREEN)🏦 Testing RL environments...$(NC)"
	pytest tests/test_environments.py -v

.PHONY: test-api
test-api: ## 🚀 Test FastAPI endpoints only
	@echo "$(GREEN)🚀 Testing API endpoints...$(NC)"
	pytest tests/test_api.py -v

.PHONY: test-live
test-live: ## 📡 Test live pipeline only
	@echo "$(GREEN)📡 Testing live pipeline...$(NC)"
	pytest tests/test_live_engine.py -v

.PHONY: lint
lint: ## 🔍 Run code linters (flake8, black, isort)
	@echo "$(GREEN)🔍 Running linters...$(NC)"
	@echo "$(YELLOW)Note: Install linters first: pip install flake8 black isort$(NC)"
	-flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	-flake8 . --count --exit-zero --max-complexity=10 --max-line-length=120 --statistics
	@echo "$(GREEN)✅ Linting complete!$(NC)"

.PHONY: format
format: ## 🎨 Auto-format code with black and isort
	@echo "$(GREEN)🎨 Formatting code...$(NC)"
	@echo "$(YELLOW)Note: Install formatters first: pip install black isort$(NC)"
	-black . --line-length 120
	-isort .
	@echo "$(GREEN)✅ Formatting complete!$(NC)"

.PHONY: check
check: lint test ## ✅ Run all checks (lint + test)
	@echo "$(GREEN)✅ All checks passed!$(NC)"

# ==============================================================================
# TRAINING PIPELINES
# ==============================================================================
.PHONY: train-rl
train-rl: ## 🧠 Train Deep RL agent (friction-aware PPO)
	@echo "$(GREEN)🧠 Training Deep RL agent...$(NC)"
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) deep_rl_standard/train_rl_agent.py
	@echo "$(GREEN)✅ RL training complete!$(NC)"

.PHONY: train-transformer
train-transformer: ## 🤖 Train Transformer agent (path-dependent)
	@echo "$(GREEN)🤖 Training Transformer agent...$(NC)"
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) deep_rl_transformer/train_transformer_agent.py
	@echo "$(GREEN)✅ Transformer training complete!$(NC)"

.PHONY: train-pomdp
train-pomdp: ## 🎭 Train POMDP agent (regime-switching)
	@echo "$(GREEN)🎭 Training POMDP agent...$(NC)"
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) deep_rl_pomdp/train_pomdp_agent.py
	@echo "$(GREEN)✅ POMDP training complete!$(NC)"

.PHONY: train-diffusion
train-diffusion: ## 🌌 Train Diffusion model on real market data
	@echo "$(GREEN)🌌 Training Diffusion model...$(NC)"
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) generative_ai/train_diffusion.py
	@echo "$(GREEN)✅ Diffusion training complete!$(NC)"

.PHONY: train-marl
train-marl: ## 🏟️ Train MARL market makers
	@echo "$(GREEN)🏟️ Training MARL agents...$(NC)"
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) marl_market_making/train_marl_agents.py
	@echo "$(GREEN)✅ MARL training complete!$(NC)"

.PHONY: train-all
train-all: train-rl train-transformer train-pomdp train-diffusion train-marl ## 🚀 Train ALL models
	@echo "$(GREEN)🎉 All models trained!$(NC)"

.PHONY: visualize-attention
visualize-attention: ## 🔍 Visualize Transformer attention weights (XAI)
	@echo "$(GREEN)🔍 Visualizing attention weights...$(NC)"
	@mkdir -p $(OUTPUTS_DIR)
	$(PYTHON) deep_rl_transformer/visualize_attention.py
	@echo "$(GREEN)✅ Visualization saved to $(OUTPUTS_DIR)$(NC)"

# ==============================================================================
# DASHBOARD & DEPLOYMENT
# ==============================================================================
.PHONY: dashboard
dashboard: ## 🎨 Start the full-stack dashboard (backend + frontend)
	@echo "$(GREEN)🎨 Starting dashboard...$(NC)"
	@echo "$(YELLOW)Backend:  http://localhost:$(or $(API_PORT),8000)$(NC)"
	@echo "$(YELLOW)Frontend: http://localhost:$(or $(STREAMLIT_PORT),8501)$(NC)"
	@echo "$(YELLOW)Press Ctrl+C to stop$(NC)"
	@echo ""
	@make -j2 backend frontend

.PHONY: backend
backend: ## 🚀 Start FastAPI backend only
	@echo "$(GREEN)🚀 Starting FastAPI backend on port $(or $(API_PORT),8000)...$(NC)"
	cd dashboard/backend && uvicorn api:app --reload --host $(or $(API_HOST),0.0.0.0) --port $(or $(API_PORT),8000)

.PHONY: frontend
frontend: ## 🎨 Start Streamlit frontend only
	@echo "$(GREEN)🎨 Starting Streamlit frontend on port $(or $(STREAMLIT_PORT),8501)...$(NC)"
	cd dashboard/frontend && streamlit run app.py --server.port $(or $(STREAMLIT_PORT),8501)

.PHONY: api-docs
api-docs: ## 📖 Open FastAPI auto-generated documentation
	@echo "$(GREEN)📖 Opening API docs...$(NC)"
	@echo "$(YELLOW)Visit: http://localhost:$(or $(API_PORT),8000)/docs$(NC)"
	@make backend

# ==============================================================================
# DOCKER & CONTAINERS
# ==============================================================================
.PHONY: docker-up
docker-up: ## 🐳 Start Docker Compose stack (production)
	@echo "$(GREEN)🐳 Starting Docker Compose stack...$(NC)"
	docker-compose up -d
	@echo "$(GREEN)✅ All services started!$(NC)"
	@echo "$(YELLOW)Services:$(NC)"
	@echo "  Backend:    http://localhost:$(or $(API_PORT),8000)"
	@echo "  Frontend:   http://localhost:$(or $(STREAMLIT_PORT),8501)"
	@echo "  Prometheus: http://localhost:$(or $(PROMETHEUS_PORT),9090)"
	@echo "  Grafana:    http://localhost:$(or $(GRAFANA_PORT),3000)"

.PHONY: docker-down
docker-down: ## 🐳 Stop Docker Compose stack
	@echo "$(GREEN)🐳 Stopping Docker Compose stack...$(NC)"
	docker-compose down
	@echo "$(GREEN)✅ All services stopped!$(NC)"

.PHONY: docker-build
docker-build: ## 🐳 Build Docker images
	@echo "$(GREEN)🐳 Building Docker images...$(NC)"
	docker-compose build
	@echo "$(GREEN)✅ Images built!$(NC)"

.PHONY: docker-logs
docker-logs: ## 🐳 View Docker Compose logs
	@echo "$(GREEN)🐳 Viewing logs...$(NC)"
	docker-compose logs -f

.PHONY: docker-ps
docker-ps: ## 🐳 Show Docker Compose status
	@echo "$(GREEN)🐳 Docker Compose status:$(NC)"
	docker-compose ps

.PHONY: docker-restart
docker-restart: docker-down docker-up ## 🐳 Restart Docker Compose stack

.PHONY: docker-clean
docker-clean: ## 🐳 Remove Docker containers and volumes
	@echo "$(YELLOW)🐳 Removing Docker containers and volumes...$(NC)"
	docker-compose down -v
	@echo "$(GREEN)✅ Clean complete!$(NC)"

.PHONY: docker-dev
docker-dev: ## 🐳 Start Docker Compose in development mode
	@echo "$(GREEN)🐳 Starting Docker Compose (development mode)...$(NC)"
	docker-compose -f docker-compose.yml -f docker-compose.override.yml up -d
	@echo "$(GREEN)✅ Development stack started!$(NC)"

# ==============================================================================
# MONITORING & OBSERVABILITY
# ==============================================================================
.PHONY: monitor
monitor: ## 📊 Start monitoring stack (Prometheus + Grafana)
	@echo "$(GREEN)📊 Starting monitoring stack...$(NC)"
	docker-compose up -d prometheus grafana alertmanager
	@echo "$(GREEN)✅ Monitoring stack started!$(NC)"
	@echo "$(YELLOW)Prometheus:    http://localhost:$(or $(PROMETHEUS_PORT),9090)$(NC)"
	@echo "$(YELLOW)Grafana:       http://localhost:$(or $(GRAFANA_PORT),3000)$(NC)"
	@echo "$(YELLOW)Alertmanager:  http://localhost:$(or $(ALERTMANAGER_PORT),9093)$(NC)"

.PHONY: prometheus
prometheus: ## 📊 Start Prometheus only
	@echo "$(GREEN)📊 Starting Prometheus...$(NC)"
	docker-compose up -d prometheus
	@echo "$(YELLOW)Prometheus: http://localhost:$(or $(PROMETHEUS_PORT),9090)$(NC)"

.PHONY: grafana
grafana: ## 📊 Start Grafana only
	@echo "$(GREEN)📊 Starting Grafana...$(NC)"
	docker-compose up -d grafana
	@echo "$(YELLOW)Grafana: http://localhost:$(or $(GRAFANA_PORT),3000)$(NC)"

.PHONY: alertmanager
alertmanager: ## 📊 Start Alertmanager only
	@echo "$(GREEN)📊 Starting Alertmanager...$(NC)"
	docker-compose up -d alertmanager
	@echo "$(YELLOW)Alertmanager: http://localhost:$(or $(ALERTMANAGER_PORT),9093)$(NC)"

# ==============================================================================
# MAINTENANCE
# ==============================================================================
.PHONY: clean
clean: ## 🧹 Remove generated files, models, and outputs
	@echo "$(YELLOW)🧹 Cleaning project...$(NC)"
	-rm -rf $(MODELS_DIR)/*.zip
	-rm -rf $(MODELS_DIR)/*.pth
	-rm -rf $(MODELS_DIR)/*.npy
	-rm -rf $(OUTPUTS_DIR)/*.png
	-rm -rf $(OUTPUTS_DIR)/*.csv
	-rm -rf $(LOGS_DIR)/*.log
	-find . -type d -name "__pycache__" -exec rm -rf {} +
	-find . -type f -name "*.pyc" -delete
	-find . -type f -name "*.pyo" -delete
	-find . -type d -name "*.egg-info" -exec rm -rf {} +
	@echo "$(GREEN)✅ Clean complete!$(NC)"

.PHONY: clean-all
clean-all: clean ## 🗑️ Remove everything including venv
	@echo "$(RED)🗑️ Removing virtual environment...$(NC)"
	-rm -rf venv
	@echo "$(GREEN)✅ Full clean complete!$(NC)"

.PHONY: logs
logs: ## 📋 Show recent log files
	@echo "$(GREEN)📋 Recent logs:$(NC)"
	@ls -lht $(LOGS_DIR)/*.log 2>/dev/null | head -10 || echo "No logs found"

.PHONY: reset
reset: clean ## 🔄 Reset project to initial state
	@echo "$(YELLOW)🔄 Resetting project...$(NC)"
	@echo "$(GREEN)✅ Reset complete!$(NC)"

.PHONY: backup
backup: ## 💾 Backup models and configuration
	@echo "$(GREEN)💾 Creating backup...$(NC)"
	@mkdir -p backups
	@DATE=$$(date +%Y%m%d_%H%M%S); \
	tar -czf backups/backup-$$DATE.tar.gz \
		$(MODELS_DIR)/*.zip \
		$(MODELS_DIR)/*.pth \
		$(MODELS_DIR)/*.npy \
		.env \
		requirements.txt \
		2>/dev/null || true
	@echo "$(GREEN)✅ Backup created in backups/$(NC)"

.PHONY: restore
restore: ## 💾 Restore from backup (usage: make restore BACKUP_FILE=backups/backup-20261216.tar.gz)
	@echo "$(GREEN)💾 Restoring from backup...$(NC)"
	@if [ -z "$(BACKUP_FILE)" ]; then \
		echo "$(RED)❌ Error: Please specify BACKUP_FILE$(NC)"; \
		echo "$(YELLOW)Usage: make restore BACKUP_FILE=backups/backup-20261216.tar.gz$(NC)"; \
		exit 1; \
	fi
	tar -xzf $(BACKUP_FILE)
	@echo "$(GREEN)✅ Restore complete!$(NC)"

# ==============================================================================
# UTILITIES
# ==============================================================================
.PHONY: benchmark
benchmark: ## ⚡ Run RL vs MDP benchmark comparison
	@echo "$(GREEN)⚡ Running benchmarks...$(NC)"
	@mkdir -p $(OUTPUTS_DIR)
	$(PYTHON) deep_rl_standard/benchmark_rl_agent.py
	@echo "$(GREEN)✅ Benchmarks complete! Check $(OUTPUTS_DIR)$(NC)"

.PHONY: demo
demo: ## 🎬 Run the master demonstration
	@echo "$(GREEN)🎬 Running demonstration...$(NC)"
	$(PYTHON) demo.py
	@echo "$(GREEN)✅ Demo complete!$(NC)"

.PHONY: demo-quick
demo-quick: ## ⚡ Run quick demonstration
	@echo "$(GREEN)⚡ Running quick demonstration...$(NC)"
	$(PYTHON) demo.py --quick
	@echo "$(GREEN)✅ Quick demo complete!$(NC)"

.PHONY: example
example: ## 📝 Run the example script
	@echo "$(GREEN)📝 Running example...$(NC)"
	$(PYTHON) example.py

.PHONY: info
info: ## ℹ️ Show project information
	@echo ""
	@echo "$(BLUE)╔════════════════════════════════════════════════════════════════╗$(NC)"
	@echo "$(BLUE)║  $(GREEN)🏛️  AMERICAN OPTIONS AI LAB$(BLUE)                                    ║$(NC)"
	@echo "$(BLUE)╚════════════════════════════════════════════════════════════════╝$(NC)"
	@echo ""
	@echo "$(GREEN)Project:$(NC) $(PROJECT_NAME)"
	@echo "$(GREEN)Version:$(NC) $(VERSION)"
	@echo "$(GREEN)Python:$(NC)  $(shell $(PYTHON) --version)"
	@echo "$(GREEN)Pip:$(NC)     $(shell $(PIP) --version)"
	@echo ""
	@echo "$(GREEN)Directories:$(NC)"
	@echo "  Models:  $(MODELS_DIR)"
	@echo "  Outputs: $(OUTPUTS_DIR)"
	@echo "  Logs:    $(LOGS_DIR)"
	@echo ""
	@echo "$(GREEN)Configuration:$(NC)"
	@echo "  Live Ticker: $(or $(LIVE_TICKER),BTC-USD)"
	@echo "  API Port:    $(or $(API_PORT),8000)"
	@echo "  Frontend:    $(or $(STREAMLIT_PORT),8501)"
	@echo "  Prometheus:  $(or $(PROMETHEUS_PORT),9090)"
	@echo "  Grafana:     $(or $(GRAFANA_PORT),3000)"
	@echo ""

.PHONY: version
version: ## 🏷️ Show project version
	@echo "$(PROJECT_NAME) v$(VERSION)"

# ==============================================================================
# DEVELOPMENT SHORTCUTS
# ==============================================================================
.PHONY: dev
dev: test dashboard ## 🚀 Development mode: test + dashboard
	@echo "$(GREEN)🚀 Development environment ready!$(NC)"

.PHONY: quick-test
quick-test: test-fast ## ⚡ Quick test (no integration)
	@echo "$(GREEN)⚡ Quick test complete!$(NC)"

.PHONY: full-check
full-check: lint test benchmark ## ✅ Full validation (lint + test + benchmark)
	@echo "$(GREEN)✅ Full validation complete!$(NC)"

# ==============================================================================
# END OF MAKEFILE
# ==============================================================================