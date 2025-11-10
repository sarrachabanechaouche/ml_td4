import yaml
from pathlib import Path
from functools import lru_cache

@lru_cache
def load_config(config_path="config.yaml"):
   
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
