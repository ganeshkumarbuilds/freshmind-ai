from pathlib import Path

from freshmind.optimization.calibration import replay

if __name__ == "__main__":
    print(replay(Path(__file__).resolve().parents[1]))
