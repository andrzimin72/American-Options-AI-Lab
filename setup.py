"""
setup.py
======================================================================
Modernized Package Installer for the American Option AI Lab.
======================================================================
"""
import os
from setuptools import setup, find_packages

# Read the README for the long description
long_description = ""
if os.path.exists("README.md"):
    with open("README.md", "r", encoding="utf-8") as f:
        long_description = f.read()

setup(
    name="american_option_ai_lab",
    version="4.0.0",
    author="Andre Zimin",
    description="A comprehensive quantitative research platform for American Option Pricing using MDPs, Deep RL, Transformers, and Generative AI.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/american_option_ai_lab", # Update with your GitHub URL
    packages=find_packages(exclude=["tests", "tests.*", "outputs", "dashboard", "dashboard.*"]),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial :: Investment",
        "Intended Audience :: Science/Research",
    ],
    python_requires=">=3.9",
    install_requires=[
        # Core Quantitative Finance & Math
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "pymdptoolbox>=4.0",  # FIXED: Corrected from mdptoolbox-python
        "matplotlib>=3.7.0",
    ],
)
