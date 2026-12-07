"""Pure-Python analysis code (no Streamlit imports).

The Streamlit pages call these functions; tools/verify.py checks them against
reference numbers computed in R from the Shiny app's own data.
"""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
