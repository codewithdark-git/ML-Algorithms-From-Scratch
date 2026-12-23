# Exercise 16.4: Project Reorganization

**Chapter:** 16 - Production Software
**Difficulty:** Medium
**Path:** `topics/ch16_production_software/exercises/ex04_project_reorganization`

---

## Task Description

Move one of your from-scratch implementations into the project structure this chapter suggests.
Give raw data handling, model code, tests and configuration each their own directory.

The solution moves the logistic regression of Chapter 7. It builds a complete small project on
the heart disease data (`data/raw/heart.csv`, unique rows, 1 = disease), trains it from the
command line, switches the model by changing one line of a YAML file, and runs the project's
own tests.

---

## Learning Objectives

- Give each concern one place: data, cleaning, model, workflow, settings, tests.
- Keep the raw data unchanged and write the cleaned copy elsewhere.
- Change an experiment by editing a settings file and no code.

---

## Starter Guide

`starter.py` creates the empty folders in `build/ch16_ex04_starter/` and lists the files that are
still missing. Write them in your editor and run the script again. It never deletes or changes
your files.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 4 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 4 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex04_project_reorganization/test_ch16_ex04_project_reorganization.py -v
```

The solution writes `build/ch16_ex04/heart_disease_project/`. Existing files there are kept;
delete the folder to start again.

---

## Acceptance Criteria

The tests check that:

- every folder of the layout exists and holds the right kind of file;
- the training script reproduces the chapter 15 test result: 52 of 60 patients correct, recall 29/37;
- the raw file does not change, and the cleaned file has 302 patients;
- one changed line in the configuration switches to scikit-learn;
- an unknown model name gives a clear error;
- running the script twice keeps your edits;
- the new project passes its own tests (slow test).

---

## Common Pitfalls

- Writing the cleaned data over the raw file.
- Importing from a notebook in `src/`.
- Hiding settings in the code as default values that the configuration does not show.

---

## Further Exploration

- Add a second model to `src/models/registry.py`, such as your decision tree.
- Add a `scripts/predict.py` that loads a saved model and scores one patient.
