from pathlib import Path

from freshmind.explainability.pipeline import generate

if __name__ == "__main__":
    print(generate(Path(__file__).resolve().parents[1]))
