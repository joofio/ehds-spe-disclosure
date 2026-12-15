import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spebench  # noqa: F401  (sets sys.path for peerbench, w0_funnel)
