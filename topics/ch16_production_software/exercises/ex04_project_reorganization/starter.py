"""Starter for Chapter 16, Exercise 4: Project Reorganization.

Move one of your from-scratch models into the directory layout of this chapter. The script
creates the empty folders in ``build/ch16_ex04_starter/`` and then lists what is still
missing. Write the files there with your editor and run the script again until nothing is
missing::

    python scripts/run_exercise.py --chapter 16 --exercise 4 --variant starter
"""

from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path("build") / "ch16_ex04_starter" / "heart_disease_project"

DIRECTORIES = (
    "data/raw",
    "data/processed",
    "src/preprocessing",
    "src/models",
    "src/pipelines",
    "src/evaluation",
    "notebooks",
    "tests",
    "configs",
    "scripts",
)

# TODO: provide each of these. The pattern says where the file must be.
REQUIRED = {
    "data/raw/*.csv": "the raw data; copy data/raw/heart.csv from the repository",
    "src/preprocessing/*.py": "code that reads the raw file and writes data/processed",
    "src/models/*.py": "your from-scratch model, moved here",
    "src/pipelines/*.py": "clean, split, scale, fit and score in one function",
    "src/evaluation/*.py": "your metric functions",
    "configs/*.yaml": "settings: file paths, seed, learning rate, which model to use",
    "scripts/*.py": "the command-line entry point; it reads the configuration",
    "tests/test_*.py": "at least one test of the model",
    "requirements.txt": "the packages the project needs",
}


def create_folders(root: Path) -> None:
    """Create the folders of the layout. Provided; it never deletes or changes a file."""
    for directory in DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)


def missing_files(root: Path) -> list[str]:
    """What the project still lacks. Provided."""
    return [
        f"{pattern}: {what}" for pattern, what in REQUIRED.items() if not any(root.glob(pattern))
    ]


def main() -> None:
    print("Chapter 16, Exercise 4 (starter): project reorganization")
    create_folders(PROJECT_DIR)
    print(f"Your project: {PROJECT_DIR.as_posix()}")
    missing = missing_files(PROJECT_DIR)
    for item in missing:
        print(f"  TODO: {item}")
    if not missing:
        print("Every part is there. Now run your training script and your tests in that folder.")


if __name__ == "__main__":
    main()
