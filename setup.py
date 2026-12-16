"""
setup.py
======================================================================
Package Installation Configuration for American Options AI Lab
======================================================================

This file configures the Python package for installation via pip.
It defines dependencies, metadata, and package structure.

Installation:
    pip install -e .              # Development mode
    pip install .                 # Production mode
    python setup.py install       # Legacy installation

Author: Andre Zimin
Version: 5.2.0
License: Apache-2.0
======================================================================
"""

import os
import sys
from setuptools import setup, find_packages
from pathlib import Path

# ==============================================================================
# Package Metadata
# ==============================================================================
PACKAGE_NAME = "american_option_ai_lab"
VERSION = "5.2.0"
AUTHOR = "Andre Zimin"
AUTHOR_EMAIL = "andrezimin@example.com"
DESCRIPTION = (
    "A comprehensive quantitative research platform for American Option pricing "
    "using MDPs, Deep RL, Transformers, Generative AI, and Multi-Agent systems."
)
LICENSE = "MIT"
URL = "https://github.com/yourusername/american_option_ai_lab"
DOWNLOAD_URL = f"{URL}/archive/v{VERSION}.tar.gz"

# ==============================================================================
# Python Version Requirements
# ==============================================================================
PYTHON_REQUIRES = ">=3.9"

# ==============================================================================
# Core Dependencies (Required for basic functionality)
# ==============================================================================
INSTALL_REQUIRES = [
    # Core Quantitative Finance & Math (Pillar 1)
    "numpy>=1.24.0",
    "scipy>=1.10.0",
    "pandas>=2.0.0",
    "pymdptoolbox>=4.0",  # Fixed: was incorrectly 'mdptoolbox-python'
    "matplotlib>=3.7.0",
]

# ==============================================================================
# Optional Dependencies (Grouped by feature)
# ==============================================================================
EXTRAS_REQUIRE = {
    # Deep Reinforcement Learning (Pillars 2, 3, 4, 6)
    "rl": [
        "gymnasium>=0.29.0",
        "stable-baselines3>=2.1.0",
        "pettingzoo>=1.24.0",
        "supersuit>=3.9.0",
    ],
    
    # Deep Learning & Generative AI (Pillars 3, 5)
    "dl": [
        "torch>=2.0.0",
    ],
    
    # Market Data & Live Pipeline (Pillar 7)
    "data": [
        "yfinance>=0.2.30",
    ],
    
    # Web Dashboard & Full-Stack (Pillar 8)
    "web": [
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.5.0",
        "streamlit>=1.28.0",
        "plotly>=5.18.0",
        "requests>=2.31.0",
    ],
    
    # Monitoring & Observability
    "monitoring": [
        "prometheus-client>=0.19.0",
        "prometheus-fastapi-instrumentator>=6.1.0",
        "redis>=5.0.0",
    ],
    
    # Testing & Development
    "dev": [
        "pytest>=7.4.0",
        "pytest-cov>=4.1.0",
        "pytest-asyncio>=0.21.0",
        "black>=23.0.0",
        "flake8>=6.0.0",
        "isort>=5.12.0",
        "mypy>=1.5.0",
    ],
    
    # All optional dependencies
    "all": [
        "gymnasium>=0.29.0",
        "stable-baselines3>=2.1.0",
        "pettingzoo>=1.24.0",
        "supersuit>=3.9.0",
        "torch>=2.0.0",
        "yfinance>=0.2.30",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.5.0",
        "streamlit>=1.28.0",
        "plotly>=5.18.0",
        "requests>=2.31.0",
        "prometheus-client>=0.19.0",
        "prometheus-fastapi-instrumentator>=6.1.0",
        "redis>=5.0.0",
    ],
}

# ==============================================================================
# Long Description (from README.md)
# ==============================================================================
this_directory = Path(__file__).parent
long_description = ""
readme_path = this_directory / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")
else:
    long_description = DESCRIPTION

# ==============================================================================
# Package Discovery
# ==============================================================================
# Find all packages, excluding tests, outputs, dashboard, and docker
PACKAGES = find_packages(
    exclude=[
        "tests",
        "tests.*",
        "outputs",
        "outputs.*",
        "dashboard",
        "dashboard.*",
        "docker",
        "docker.*",
        "monitoring",
        "monitoring.*",
        "models",
        "models.*",
        "logs",
        "logs.*",
        "backups",
        "backups.*",
        "venv",
        "venv.*",
    ]
)

# ==============================================================================
# Classifiers (for PyPI)
# ==============================================================================
CLASSIFIERS = [
    # Development Status
    "Development Status :: 5 - Production/Stable",
    
    # Intended Audience
    "Intended Audience :: Science/Research",
    "Intended Audience :: Financial and Insurance Industry",
    "Intended Audience :: Developers",
    "Intended Audience :: Education",
    
    # Topic
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Scientific/Engineering :: Mathematics",
    "Topic :: Office/Business :: Financial :: Investment",
    "Topic :: Software Development :: Libraries :: Python Modules",
    
    # License
    "License :: OSI Approved :: MIT License",
    
    # Programming Language
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    
    # Operating System
    "Operating System :: OS Independent",
    
    # Natural Language
    "Natural Language :: English",
    
    # Typing
    "Typing :: Typed",
]

# ==============================================================================
# Keywords (for PyPI search)
# ==============================================================================
KEYWORDS = [
    "quantitative-finance",
    "option-pricing",
    "american-options",
    "deep-reinforcement-learning",
    "transformers",
    "markov-decision-process",
    "stochastic-volatility",
    "heston-model",
    "generative-ai",
    "diffusion-models",
    "multi-agent-reinforcement-learning",
    "market-making",
    "greeks",
    "implied-volatility",
    "fastapi",
    "streamlit",
    "prometheus",
    "grafana",
]

# ==============================================================================
# Entry Points (Console Scripts)
# ==============================================================================
ENTRY_POINTS = {
    "console_scripts": [
        "ai-lab-demo=demo:main",
        "ai-lab-test=tests.run_all_tests:main",
    ],
}

# ==============================================================================
# Package Data (Non-Python files to include)
# ==============================================================================
PACKAGE_DATA = {
    "american_option_ai_lab": [
        "py.typed",  # PEP 561 marker for type hints
    ],
}

# ==============================================================================
# Setup Configuration
# ==============================================================================
setup(
    # Basic metadata
    name=PACKAGE_NAME,
    version=VERSION,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    description=DESCRIPTION,
    long_description=long_description,
    long_description_content_type="text/markdown",
    
    # URLs
    url=URL,
    download_url=DOWNLOAD_URL,
    project_urls={
        "Bug Reports": f"{URL}/issues",
        "Source": URL,
        "Documentation": f"{URL}#readme",
    },
    
    # License
    license=LICENSE,
    
    # Python version
    python_requires=PYTHON_REQUIRES,
    
    # Packages
    packages=PACKAGES,
    include_package_data=True,
    package_data=PACKAGE_DATA,
    
    # Dependencies
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
    
    # Entry points
    entry_points=ENTRY_POINTS,
    
    # Classifiers
    classifiers=CLASSIFIERS,
    
    # Keywords
    keywords=KEYWORDS,
    
    # Zip safety
    zip_safe=False,
    
    # Platforms
    platforms=["any"],
)

# ==============================================================================
# Post-Installation Message
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🏛️  American Options AI Lab - Installation Complete!")
    print("="*70)
    print(f"\n✅ Successfully installed version {VERSION}")
    print("\n📦 Next steps:")
    print("  1. Install optional dependencies:")
    print("     pip install -e '.[all]'        # All features")
    print("     pip install -e '.[rl]'         # Deep RL only")
    print("     pip install -e '.[web]'        # Web dashboard only")
    print("     pip install -e '.[dev]'        # Development tools")
    print("\n  2. Run the demonstration:")
    print("     python demo.py")
    print("\n  3. Start the dashboard:")
    print("     make dashboard")
    print("\n  4. Run tests:")
    print("     make test")
    print("\n📖 Documentation: https://github.com/yourusername/american_option_ai_lab")
    print("="*70 + "\n")
