"""Load and read nutrition data from CSV files."""

import pandas as pd
from pathlib import Path
from typing import Optional, Union


def load_nutrition_data(filepath: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load nutrition data from CSV file.

    Args:
        filepath: Path to the CSV file. If None, uses default data path.

    Returns:
        DataFrame with nutrition data.
    """
    if filepath is None:
        data_dir = Path(__file__).parent.parent.parent / "data"
        filepath = data_dir / "openfoodfacts_nutrition_final_2025-12-10.csv"

    df = pd.read_csv(filepath)
    return df
