from pathlib import Path
from typing import *

def read_text(file_path: str) -> str:
    import pandas as pd

    if Path(file_path).suffix != '.txt':
        raise ValueError

    with open(file_path, 'r') as f:
        text: str = f.read()
    return text