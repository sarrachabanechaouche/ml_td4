import pandas as pd
from pathlib import Path

def get_data(config):

    data_cfg = config["data"]
    folder = Path(data_cfg["folder"])

    data_dict = {}

    for key, filename in data_cfg.items():
        if key == "folder":
            continue
        file_path = folder / filename
        df = pd.read_csv(file_path)
        data_dict[key] = df

    return data_dict
