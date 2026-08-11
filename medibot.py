"""
MediBot Entry Point Wrapper for MediMind AI System.
Imports and runs main Streamlit application from app.py.
"""
import sys
from pathlib import Path

# Ensure root workspace directory is in sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Import main execution block from app.py
from app import *