from pathlib import Path
import os

BASE = Path(__file__).resolve().parents[1]   # ML_Group_17
ROOT = Path(os.getenv("CODENET_DIR", BASE / "data" / "Project_CodeNet"))
OUT = BASE / "reports" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

MAX_USERS = int(os.getenv("MAX_USERS", 5000))   # start small (500), raise later
N_TOPICS = 5
TEST_FRACTION = 0.2
SEED = 42
