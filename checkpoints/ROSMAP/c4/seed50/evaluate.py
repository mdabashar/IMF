from pathlib import Path
import sys

run = Path(__file__).resolve().parent
sys.path.insert(0, str(run.parents[2] / "_evaluation"))
from runtime import evaluate

if __name__ == "__main__":
    evaluate(run)
