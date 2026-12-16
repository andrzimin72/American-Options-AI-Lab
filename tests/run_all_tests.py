"""
tests/run_all_tests.py
======================================================================
Master test runner for the American Options AI Lab.
Runs all test suites with colored output and summary.

Usage:
    python tests/run_all_tests.py
    python tests/run_all_tests.py --verbose
    python tests/run_all_tests.py --skip-integration
======================================================================
"""
import pytest
import sys
import os
from datetime import datetime


def main():
    """Runs all tests with nice formatting."""
    print("=" * 80)
    print("🧪 AMERICAN OPTIONS AI LAB - TEST SUITE")
    print("=" * 80)
    print(f"📅 Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📂 Project root: {os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))}")
    print("=" * 80)
    
    # Parse arguments
    args = sys.argv[1:]
    verbose = "--verbose" in args or "-v" in args
    skip_integration = "--skip-integration" in args
    
    # Build pytest arguments
    pytest_args = [
        os.path.dirname(__file__),  # Test directory
        "-v" if verbose else "",
        "--tb=short",
        "--color=yes",
    ]
    
    if skip_integration:
        pytest_args.extend(["-m", "not integration"])
    
    # Remove empty strings
    pytest_args = [arg for arg in pytest_args if arg]
    
    print(f"\n🚀 Running tests with args: {pytest_args}\n")
    
    # Run pytest
    exit_code = pytest.main(pytest_args)
    
    # Summary
    print("\n" + "=" * 80)
    if exit_code == 0:
        print("✅ ALL TESTS PASSED! Your quantitative lab is production-ready.")
    else:
        print("❌ SOME TESTS FAILED. Please review the output above.")
    print("=" * 80)
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())