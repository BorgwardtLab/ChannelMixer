#!/usr/bin/env python3
"""
Train probe classifiers on pre-extracted embeddings with Bayesian hyperparameter optimization.

This script evaluates the quality of learned representations by training probe classifiers
(Logistic Regression) on embeddings extracted from trained models. Hyperparameters are tuned
with cross-validation on the training embeddings; metrics are computed on held-out embeddings.
"""

import argparse
import os
import sys
import time
from typing import Dict, Any, Tuple
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold,
    train_test_split,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    make_scorer,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
)
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
from skopt.callbacks import EarlyStopper

# Suppress sklearn warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class ProgressCallback:
    """Callback to show progress bar during Bayesian optimization."""

    def __init__(self, n_calls):
        self.pbar = tqdm(total=n_calls, desc="  Optimization progress")
        self.best_score = float("inf")

    def __call__(self, res):
        self.pbar.update(1)
        current_best = res.fun
        if current_best < self.best_score:
            self.best_score = current_best
            self.pbar.set_postfix({"best_score": f"{-current_best:.4f}"})

    def close(self):
        self.pbar.close()


class ImprovedEarlyStopper(EarlyStopper):
    """Early stopping with improved criteria for Bayesian optimization."""

    def __init__(self, n_best=5, min_delta=1e-4):
        """
        Stop if best score hasn't improved by min_delta in last n_best iterations.

        Parameters
        ----------
        n_best : int
            Number of iterations to check for improvement
        min_delta : float
            Minimum improvement to consider as progress
        """
        super().__init__()
        self.n_best = n_best
        self.min_delta = min_delta

    def _criterion(self, result):
        """Check if optimization should stop."""
        if len(result.func_vals) < self.n_best + 1:
            return False

        # Get best score from last n_best iterations
        recent_best = min(result.func_vals[-self.n_best :])
        # Get best score from all previous iterations
        previous_best = min(result.func_vals[: -self.n_best])

        # Stop if no significant improvement
        improvement = previous_best - recent_best
        return improvement < self.min_delta


def load_data(
    embeddings_path: str, labels_path: str, task: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load embeddings and labels from .npy files.

    Parameters
    ----------
    embeddings_path : str
        Path to embeddings .npy file
    labels_path : str
        Path to labels .npy file (optionally multi-column, use task as column index)
    task : int, optional
        Index of the column to use as labels

    Returns
    -------
    embeddings : np.ndarray
        Feature embeddings, shape (n_samples, n_features)
    labels : np.ndarray
        Target labels, shape (n_samples,)
    """

    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    embeddings = np.load(embeddings_path)
    labels = np.load(labels_path)
    if task is not None:
        labels = labels[:, task]

    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Dimension mismatch: embeddings {embeddings.shape[0]} vs labels {labels.shape[0]}"
        )

    # Filter out samples with label -1 (unlabeled samples)
    if np.issubdtype(labels.dtype, np.integer):
        valid_mask = labels != -1
        embeddings = embeddings[valid_mask]
        labels = labels[valid_mask]

    print(f"Loaded {embeddings.shape[0]} samples with {embeddings.shape[1]} features")
    print(f"Found {len(np.unique(labels))} unique classes: {np.unique(labels)}")

    return embeddings, labels


def evaluate_classifier_holdout(
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    n_bootstrap: int = 0,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Train classifier on full training set and evaluate on held-out eval set.

    Parameters
    ----------
    pipeline : Pipeline
        Sklearn pipeline containing the classifier (not yet fitted)
    X_train : np.ndarray
        Training feature matrix
    y_train : np.ndarray
        Training labels
    X_eval : np.ndarray
        Evaluation feature matrix
    y_eval : np.ndarray
        Evaluation labels

    Returns
    -------
    scores : dict
        Dictionary containing metrics (with _mean suffix for consistency, _std = NaN)
    """
    # Fit on full training set
    pipeline.fit(X_train, y_train)

    # Predict on eval set
    y_pred = pipeline.predict(X_eval)

    # Compute metrics
    f1 = f1_score(y_eval, y_pred, average="macro")
    bal_acc = balanced_accuracy_score(y_eval, y_pred)
    mcc = matthews_corrcoef(y_eval, y_pred)

    results = {
        "f1_macro_mean": f1,
        "f1_macro_std": float("nan"),
        "balanced_accuracy_mean": bal_acc,
        "balanced_accuracy_std": float("nan"),
        "mcc_mean": mcc,
        "mcc_std": float("nan"),
    }

    if n_bootstrap:
        rng = np.random.RandomState(random_state)
        scores = []
        for _ in range(n_bootstrap):
            idx = rng.randint(len(y_eval), size=len(y_eval))
            scores.append(f1_score(y_eval[idx], y_pred[idx], average="macro"))
        results["f1_macro_bootstrap_mean"] = np.mean(scores)
        results["f1_macro_std"] = np.std(scores)

    print(f"  f1_macro: {f1:.4f}")
    print(f"  balanced_accuracy: {bal_acc:.4f}")
    print(f"  mcc: {mcc:.4f}")

    return results


def optimize_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    n_calls: int = 50,
    cv_folds: int = 5,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Optimize Logistic Regression hyperparameters using Bayesian optimization.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target labels
    n_calls : int
        Number of optimization iterations
    cv_folds : int
        Number of cross-validation folds for optimization
    random_state : int
        Random state for reproducibility

    Returns
    -------
    best_pipeline : Pipeline
        Best pipeline found
    best_params : dict
        Best hyperparameters found
    """
    # Define search space - L2 regularization only with wide C range
    # C controls regularization strength: smaller = stronger regularization
    # For embeddings: typically optimal C is in [0.01, 100] range
    space = [
        Real(1e-2, 1e2, prior="log-uniform", name="C"),  # 0.01 to 100
    ]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scorer = make_scorer(f1_score, average="macro")

    @use_named_args(space)
    def objective(C):
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        C=C,
                        penalty="l2",
                        max_iter=1000,
                        tol=1e-3,
                        solver="lbfgs",  # Fast and stable for L2
                        random_state=random_state,
                    ),
                ),
            ]
        )

        scores = cross_val_score(pipeline, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        return -scores.mean()  # Minimize negative score

    print(
        f"  Optimizing hyperparameters with {n_calls} iterations (early stopping enabled)..."
    )

    # Setup callbacks
    progress_callback = ProgressCallback(n_calls)
    early_stopper = ImprovedEarlyStopper(n_best=10, min_delta=1e-4)

    try:
        result = gp_minimize(
            objective,
            space,
            n_calls=n_calls,
            random_state=random_state,
            n_initial_points=min(5, max(2, n_calls // 3)),
            acq_func="EI",
            n_jobs=1,
            callback=[progress_callback, early_stopper],
        )
    finally:
        progress_callback.close()

    if len(result.func_vals) < n_calls:
        print(f"  Early stopped after {len(result.func_vals)} iterations")

    # Extract best parameters
    best_params = {"C": result.x[0], "penalty": "l2"}

    best_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    C=best_params["C"],
                    penalty="l2",
                    max_iter=1000,
                    tol=1e-3,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )

    print(f"  Best parameters: {best_params}")
    return best_pipeline, best_params


def main():
    parser = argparse.ArgumentParser(
        description="Train probe classifiers on embeddings"
    )
    parser.add_argument(
        "--train-embeddings-path",
        type=str,
        required=True,
        help="Path to training embeddings .npy file",
    )
    parser.add_argument(
        "--train-labels-path",
        type=str,
        required=True,
        help="Path to training labels .npy file",
    )
    parser.add_argument(
        "--eval-embeddings-path",
        type=str,
        required=True,
        help="Path to held-out evaluation embeddings .npy file",
    )
    parser.add_argument(
        "--eval-labels-path",
        type=str,
        required=True,
        help="Path to held-out evaluation labels .npy file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./probe_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--n-optimization-calls",
        type=int,
        default=50,
        help="Number of Bayesian optimization iterations",
    )
    parser.add_argument(
        "--cv-folds-opt",
        type=int,
        default=5,
        help="Number of cross-validation folds for hyperparameter optimization",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random state for reproducibility"
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=0,
        help="Bootstrap held-out macro F1 over test predictions.",
    )
    parser.add_argument(
        "--fast-mode",
        action="store_true",
        help="Use faster settings for quick evaluation (reduces optimization calls and CV folds)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Subsample dataset to this many samples for faster evaluation",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="lr",
        help="Models to train. Options: lr (Logistic Regression).",
    )
    parser.add_argument(
        "--task",
        type=int,
        help="Index of the label column to use for multi-column label files",
    )
    args = parser.parse_args()

    # Parse which models to train
    available_models = {
        "lr": "Logistic Regression",
    }

    selected_models = args.models.lower().split("-")

    # Validate model names
    invalid_models = [m for m in selected_models if m not in available_models]
    if invalid_models:
        print(f"Error: Invalid model(s): {invalid_models}")
        print(f"Available models: {list(available_models.keys())}")
        sys.exit(1)

    print(f"Selected models: {[available_models[m] for m in selected_models]}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("PROBE CLASSIFIER EVALUATION")
    print("=" * 80)

    print(
        "\nMODE: Train/Eval split (HP tuning with CV on train, metrics on held-out eval)"
    )

    # Load training data
    print("\nLoading training data...")
    X_train, y_train = load_data(
        args.train_embeddings_path, args.train_labels_path, task=args.task
    )

    print("\nLoading evaluation data...")
    X_eval, y_eval = load_data(
        args.eval_embeddings_path, args.eval_labels_path, task=args.task
    )

    # Apply fast mode settings
    if args.fast_mode:
        print("\nFAST MODE ENABLED - Using reduced settings for speed")
        args.n_optimization_calls = min(args.n_optimization_calls, 10)
        args.cv_folds_opt = min(args.cv_folds_opt, 3)
        print(f"   - Reduced optimization calls to {args.n_optimization_calls}")
        print(f"   - Reduced optimization CV folds to {args.cv_folds_opt}")

    # Subsample training data if requested
    if args.max_samples is not None and len(X_train) > args.max_samples:
        print(
            f"\nSUBSAMPLING: Reducing training set from {len(X_train)} to {args.max_samples} samples"
        )

        X_train, _, y_train, _ = train_test_split(
            X_train,
            y_train,
            train_size=args.max_samples,
            stratify=y_train,
            random_state=args.random_state,
        )
        print(
            f"   - New training size: {X_train.shape[0]} samples with {X_train.shape[1]} features"
        )
        print(
            f"   - Class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}"
        )

    # Initialize results storage
    results = []
    best_pipelines = {}

    total_start_time = time.time()

    # Logistic Regression
    if "lr" in selected_models:
        print("\nLogistic Regression")
        print("-" * 40)
        start_time = time.time()

        # HP optimization always on training data with CV
        lr_pipeline, lr_params = optimize_logistic_regression(
            X_train,
            y_train,
            args.n_optimization_calls,
            args.cv_folds_opt,
            args.random_state,
        )

        # Train on full train, evaluate on held-out eval
        print("  Evaluating on held-out eval set...")
        lr_results = evaluate_classifier_holdout(
            lr_pipeline,
            X_train,
            y_train,
            X_eval,
            y_eval,
            n_bootstrap=args.n_bootstrap,
            random_state=args.random_state,
        )

        elapsed = time.time() - start_time
        print(f"LogReg completed in {elapsed:.1f}s")
        lr_results["Classifier"] = "Logistic Regression"
        lr_results["Best_Params"] = str(lr_params)
        results.append(lr_results)
        best_pipelines["Logistic Regression"] = lr_pipeline

    total_elapsed = time.time() - total_start_time
    print(f"\nTOTAL RUNTIME: {total_elapsed:.1f}s ({total_elapsed/60:.1f} minutes)")

    # Convert to DataFrame
    results_df = pd.DataFrame(results)

    # Check if we have any results
    if results_df.empty:
        print("\nNo models were trained. Please check your --models parameter.")
        sys.exit(1)

    # Display results
    print("\n" + "=" * 80)
    print("FINAL RESULTS (held-out eval)")
    print("=" * 80)
    print(
        results_df[
            [
                "Classifier",
                "f1_macro_mean",
                "f1_macro_std",
                "balanced_accuracy_mean",
                "balanced_accuracy_std",
                "mcc_mean",
                "mcc_std",
            ]
        ].to_string(index=False, float_format="%.4f")
    )

    # Find best classifier
    best_idx = results_df["f1_macro_mean"].idxmax()
    best_classifier = results_df.loc[best_idx, "Classifier"]
    best_f1 = results_df.loc[best_idx, "f1_macro_mean"]

    print(f"\nBest classifier: {best_classifier} (F1-Macro: {best_f1:.4f})")

    # Save results
    probe_results_filename = f"probe_results{'_' + str(args.task) if args.task is not None else ''}_holdout.csv"
    results_df.to_csv(
        os.path.join(args.output_dir, probe_results_filename), index=False
    )
    print(
        f"\nResults saved to: {os.path.join(args.output_dir, probe_results_filename)}"
    )


if __name__ == "__main__":
    main()
