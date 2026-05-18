"""Pytest configuration for BigDoc RAG system."""

import sys
from pathlib import Path

project_root = Path(__file__).parent

# Remove built-in parser module if it's been imported
if 'parser' in sys.modules:
    del sys.modules['parser']

sys.path.insert(0, str(project_root))
