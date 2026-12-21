from pathlib import Path

from freshmind.optimization.pipeline import publish

if __name__ == "__main__":
    print(publish(Path(__file__).resolve().parents[1]))
