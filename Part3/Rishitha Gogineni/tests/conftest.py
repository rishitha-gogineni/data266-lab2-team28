from pathlib import Path
import sys

# Allow pytest to import the project without installing the GPU dependencies.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
