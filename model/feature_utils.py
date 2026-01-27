import re
import numpy as np
import pandas as pd

# A processor score map that covers common names in the dataset/UI
PROCESSOR_SCORES = {
    # Apple / Google
    "Apple A16": 98,
    "Apple A15": 95,
    "Tensor G3": 92,
    "Tensor G2": 87,

    # Snapdragon high / upper-mid
    "Snapdragon 8 Gen 3": 100,
    "Snapdragon 8 Gen 2": 94,
    "Snapdragon 8+ Gen 1": 90,
    "Snapdragon 888": 85,
    "Snapdragon 870": 80,
    "Snapdragon 778G": 78,
    "Snapdragon 750G": 72,
    "Snapdragon 732G": 68,
    "Snapdragon 720G": 66,
    "Snapdragon 695": 70,
    "Snapdragon 680": 65,
    "Snapdragon 662": 60,

    # Dimensity
    "Dimensity 9200": 98,
    "Dimensity 9000": 95,
    "Dimensity 8100": 86,
    "Dimensity 920": 75,
    "Dimensity 7050": 72,

    # Exynos / Helio
    "Exynos 1280": 70,
    "Helio G99": 68,
    "Helio G96": 70,
    "Helio G88": 65,
    "Helio G85": 60,

    # Fallbacks / aliases
    "A16 Bionic": 98,
    "A15 Bionic": 95,
    "A14 Bionic": 90,
}


def extract_camera_mp(val):
    """Extract integer megapixel value from '64MP'/'200MP'/numeric inputs."""
    if pd.isna(val):
        return np.nan
    s = str(val)
    match = re.search(r"(\d+)", s)
    return int(match.group(1)) if match else np.nan


def map_processor_score(proc, default=72):
    if pd.isna(proc):
        return default
    return PROCESSOR_SCORES.get(str(proc), default)
