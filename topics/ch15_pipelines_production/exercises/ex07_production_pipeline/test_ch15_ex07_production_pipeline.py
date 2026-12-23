"""Tests for Chapter 15, Exercise 7: Production Pipeline."""

import numpy as np
import pytest
from ml_from_scratch import DecisionTreeClassifier, train_test_split


@pytest.fixture(scope="module")
def split(solution):
    X, y = solution.load_heart_unique()
    return train_test_split(X, y, test_size=0.2, random_state=42)


@pytest.fixture(scope="module")
def fitted(solution, split):
    X_train, _, y_train, _ = split
    return solution.ProductionPipeline().fit(X_train, y_train, solution.HEART_FEATURES)


def test_test_metrics_match_the_chapter(split, fitted) -> None:
    """Same data, split and settings as the chapter's end-to-end example."""
    _, X_test, _, y_test = split
    metrics = fitted.evaluate(X_test, y_test)
    assert metrics["confusion_matrix"] == [[23, 0], [8, 29]]
    assert metrics["accuracy"] == pytest.approx(52 / 60)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(29 / 37)


def test_metadata_describes_the_run(split, fitted) -> None:
    _, _, y_train, _ = split
    notes = fitted.metadata_
    assert notes["n_rows"] == len(y_train) == 242
    assert notes["class_counts"] == {0: int(np.sum(y_train == 0)), 1: int(np.sum(y_train == 1))}
    assert notes["feature_names"][0] == "age"
    assert 0.7 < notes["cv_accuracy_mean"] < 0.9
    assert "LogisticRegression" in notes["model"]


def test_save_and_load_give_identical_predictions(solution, split, fitted, tmp_path) -> None:
    _, X_test, _, _ = split
    loaded = solution.ProductionPipeline.load(fitted.save(tmp_path / "models" / "heart.pkl"))
    np.testing.assert_array_equal(loaded.predict_proba(X_test), fitted.predict_proba(X_test))
    assert loaded.metadata_ == fitted.metadata_


def test_gap_is_filled_with_the_training_mean(split, fitted) -> None:
    X_train, X_test, _, _ = split
    gap, filled = X_test[:5].copy(), X_test[:5].copy()
    gap[:, 4] = np.nan
    filled[:, 4] = X_train[:, 4].mean()
    np.testing.assert_allclose(fitted.predict_proba(gap), fitted.predict_proba(filled))


def test_bad_input_is_refused_with_a_clear_error(solution, split, fitted) -> None:
    _, X_test, _, _ = split
    with pytest.raises(ValueError, match="13 columns"):
        fitted.predict(X_test[:, :-1])
    with pytest.raises(ValueError, match="13 columns"):
        fitted.predict(X_test[0])
    bad = X_test[:2].copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        fitted.predict(bad)
    with pytest.raises(RuntimeError, match="not fitted"):
        solution.ProductionPipeline().predict(X_test)
    with pytest.raises(RuntimeError, match="nothing to save"):
        solution.ProductionPipeline().save("unused.pkl")


def test_model_can_be_swapped_and_is_not_touched(solution, split) -> None:
    X_train, X_test, y_train, y_test = split
    tree = DecisionTreeClassifier(max_depth=3, random_state=0)
    production = solution.ProductionPipeline(model=tree, cv_folds=3).fit(X_train, y_train)
    assert production.evaluate(X_test, y_test)["accuracy"] > 0.6
    with pytest.raises(ValueError):
        tree.predict(X_test)  # the caller's tree is still unfitted


def test_starter_is_importable(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.ProductionPipeline().fit(np.zeros((4, 1)), np.array([0, 1, 0, 1]))


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys, tmp_path) -> None:
    solution.main()
    assert "identical probabilities: True" in capsys.readouterr().out
    assert (tmp_path / solution.OUTPUT_DIR / "heart_pipeline.pkl").is_file()
