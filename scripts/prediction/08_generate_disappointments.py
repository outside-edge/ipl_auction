"""Rebuild both tails of forecast error through the common research entry point."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "update_readme_tables.py"
    subprocess.run([sys.executable, str(script), *sys.argv[1:]], check=True)
