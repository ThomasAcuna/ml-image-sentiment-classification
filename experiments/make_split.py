"""
Run ONCE to create the fixed train/validation split.

    python -m experiments.make_split

Saves row indices to data/splits/. Commit those files; never regenerate them.
"""
from src.data import make_split

if __name__ == "__main__":
    make_split("image")
    make_split("sentiment")