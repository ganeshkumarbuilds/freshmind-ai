import json

from backend.app.artifacts import Artifacts, heavy_preflight
from backend.app.config import Settings

from freshmind.mlops.drift import chronological_drift, model_drift

if __name__ == "__main__":
    heavy_preflight()
    artifacts = Artifacts(Settings().artifact_root)
    print(
        json.dumps(
            {
                "historical": chronological_drift(
                    artifacts.reconstruction / "daily.parquet"
                ),
                "model": model_drift(artifacts),
            },
            indent=2,
        )
    )
