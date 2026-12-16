"""
tests/__init__.py
======================================================================
Test Suite for American Options AI Lab
======================================================================

This package contains the comprehensive test suite for the American
Options AI Lab platform. Tests are organized by component and pillar,
ensuring mathematical correctness, API reliability, and system integrity.

Test Organization:
    ├── test_mdp_pricers.py      - Mathematical validation (10 tests)
    │   ├── MDP vs Binomial (ATM, ITM, OTM)
    │   ├── MDP vs Trinomial
    │   ├── MDP vs LSM Monte Carlo
    │   ├── No-arbitrage bounds
    │   ├── Monotonicity checks
    │   └── Stochastic volatility validation
    │
    ├── test_environments.py     - RL environment tests (8 tests)
    │   ├── Standard environment reset/step
    │   ├── Friction-aware environment
    │   ├── Heston stochastic volatility
    │   ├── Lookback sequence output
    │   ├── Regime-switching hidden state
    │   ├── Determinism with seed
    │   └── Maturity termination
    │
    ├── test_api.py              - FastAPI endpoint tests (7 tests)
    │   ├── Health check endpoint
    │   ├── Pricing endpoint (MDP)
    │   ├── Response schema validation
    │   ├── Invalid model type handling
    │   ├── Call vs Put pricing
    │   ├── Live status endpoint
    │   └── Boundary data consistency
    │
    ├── test_live_engine.py      - Live pipeline tests (5 tests)
    │   ├── Singleton pattern
    │   ├── State dictionary structure
    │   ├── Thread-safe state access
    │   ├── Background thread alive
    │   └── Data fetching (integration)
    │
    ├── conftest.py              - Shared fixtures
    │   ├── standard_params
    │   ├── deep_itm_params
    │   ├── deep_otm_params
    │   ├── heston_params
    │   ├── pricing_tolerance
    │   └── relative_tolerance
    │
    └── run_all_tests.py         - Master test runner

Running Tests:
    # Run all tests
    pytest tests/ -v
    
    # Run with coverage
    pytest tests/ --cov=traditional_mdp --cov-report=term-missing
    
    # Run specific test file
    pytest tests/test_mdp_pricers.py -v
    
    # Run specific test function
    pytest tests/test_mdp_pricers.py::test_mdp_vs_binomial_atm -v
    
    # Skip integration tests
    pytest tests/ -m "not integration"
    
    # Run only slow tests
    pytest tests/ -m slow
    
    # Use master test runner
    python tests/run_all_tests.py
    python tests/run_all_tests.py --verbose
    python tests/run_all_tests.py --skip-integration

Test Markers:
    @pytest.mark.integration  - Tests requiring network/external resources
    @pytest.mark.slow         - Slow-running tests
    @pytest.mark.gpu          - Tests requiring GPU
    @pytest.mark.smoke        - Quick validation tests
    @pytest.mark.unit         - Unit tests
    @pytest.mark.benchmark    - Performance benchmarks

Author: Andre Zimin
Version: 5.2.0
License: Apache-2.0
======================================================================
"""

# ==============================================================================
# Package Metadata
# ==============================================================================
__version__ = "5.2.0"
__author__ = "Andre Zimin"
__license__ = "Apache-2.0"
__description__ = "Test suite for American Options AI Lab"

# ==============================================================================
# Test Configuration
# ==============================================================================
# Tests are discovered automatically by pytest - no explicit imports needed.
# This file exists to:
# 1. Mark the directory as a Python package
# 2. Provide package-level documentation
# 3. Define test suite metadata

# ==============================================================================
# Test Statistics
# ==============================================================================
TEST_STATISTICS = {
    "total_tests": 30,
    "test_files": 4,
    "test_categories": {
        "mathematical_validation": 10,
        "environment_tests": 8,
        "api_tests": 7,
        "live_pipeline_tests": 5,
    },
    "coverage_target": 0.92,  # 92% coverage target
}

# ==============================================================================
# Utility Functions
# ==============================================================================
def get_test_info() -> dict:
    """Returns information about the test suite."""
    return {
        "version": __version__,
        "total_tests": TEST_STATISTICS["total_tests"],
        "test_files": TEST_STATISTICS["test_files"],
        "categories": TEST_STATISTICS["test_categories"],
        "coverage_target": TEST_STATISTICS["coverage_target"],
    }

def print_test_summary():
    """Prints a summary of the test suite."""
    info = get_test_info()
    print("\n" + "="*60)
    print("🧪 American Options AI Lab - Test Suite")
    print("="*60)
    print(f"  Version: {info['version']}")
    print(f"  Total Tests: {info['total_tests']}")
    print(f"  Test Files: {info['test_files']}")
    print(f"  Coverage Target: {info['coverage_target']*100:.0f}%")
    print("\n  Test Categories:")
    for category, count in info['categories'].items():
        print(f"    • {category:<30} {count} tests")
    print("="*60 + "\n")

# ==============================================================================
# Test Fixtures Location
# ==============================================================================
# Shared fixtures are defined in conftest.py:
# - standard_params: ATM option parameters
# - deep_itm_params: Deep in-the-money put parameters
# - deep_otm_params: Deep out-of-the-money put parameters
# - heston_params: Heston stochastic volatility parameters
# - pricing_tolerance: Maximum acceptable pricing error ($0.05)
# - relative_tolerance: Maximum acceptable relative error (2%)

# ==============================================================================
# Integration with CI/CD
# ==============================================================================
# This test suite is designed to work with CI/CD pipelines:
# - GitHub Actions: .github/workflows/tests.yml
# - GitLab CI: .gitlab-ci.yml
# - Jenkins: Jenkinsfile
#
# Example GitHub Actions workflow:
#   name: Test Suite
#   on: [push, pull_request]
#   jobs:
#     test:
#       runs-on: ubuntu-latest
#       steps:
#         - uses: actions/checkout@v3
#         - uses: actions/setup-python@v4
#           with:
#             python-version: '3.10'
#         - run: pip install -r requirements.txt
#         - run: pytest tests/ -v --cov=traditional_mdp

# ==============================================================================
# Notes for Developers
# ==============================================================================
# When adding new tests:
# 1. Follow the naming convention: test_<feature>.py
# 2. Use descriptive test names: test_<what>_<condition>_<expected>
# 3. Add appropriate markers (@pytest.mark.integration, etc.)
# 4. Update this __init__.py with test statistics
# 5. Ensure tests are independent and can run in any order
# 6. Use fixtures from conftest.py for common setup
# 7. Aim for >90% code coverage
# 8. Document complex test logic with comments

# ==============================================================================
# End of tests/__init__.py
# ==============================================================================
