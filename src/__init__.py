"""AI-Powered Network Intrusion Detection System (NIDS) Package."""
import sys
from pathlib import Path

# Automatically inject project root into sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

__version__ = "2.0.0"
