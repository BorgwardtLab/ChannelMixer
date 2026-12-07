#!/usr/bin/env python3
"""
CHAMMI Evaluation Script - 1-NN with L2 distance

Evaluates embeddings using 1-NN classifier with L2 (Euclidean) distance following
the official CHAMMI benchmark methodology.
Handles dataset-specific tasks including leave-one-out for novel class labels.
Reports both raw metrics (for comparison with official benchmark) and bootstrapped confidence intervals.
"""

import argparse
import json
import os
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    f1_score,
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
)
from sklearn.utils import resample

# Suppress sklearn warnings about y_pred containing classes not in y_true
# This is expected behavior for 1-NN when training labels differ from test labels
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


class CHAMMI_Evaluator:
    """Evaluator following official CHAMMI benchmark methodology with 1-NN and L2 distance."""

    # Dataset-specific configuration
    TASK_CONFIG = {
        "Allen": {
            "tasks": ["Task_one", "Task_two"],
            "leave_out": None,
            "leaveout_label": None,
        },
        "HPA": {
            "tasks": ["Task_one", "Task_two", "Task_three"],
            "leave_out": "Task_three",
            "leaveout_label": "cell_type",
        },
        "CP": {
            "tasks": ["Task_one", "Task_two", "Task_three", "Task_four"],
            "leave_out": "Task_four",
            "leaveout_label": "Plate",
        },
    }

    def __init__(self, n_bootstrap: int = 1000, random_state: int = 42):
        """
        Initialize evaluator.

        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap iterations for computing confidence intervals
        random_state : int
            Random seed for reproducibility
        """
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state

        # Set random seed
        np.random.seed(random_state)

    def _bootstrap_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, Tuple[float, float]]:
        """
        Compute metrics with bootstrapped confidence intervals.

        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels

        Returns
        -------
        metrics : dict
            Dictionary with keys: 'accuracy', 'balanced_accuracy', 'f1_macro', 'mcc'
            Each value is a tuple (mean, std)
        """
        n_samples = len(y_true)

        # Storage for bootstrap samples
        accuracies = []
        balanced_accuracies = []
        f1_macros = []
        mccs = []

        # Bootstrap iterations
        for _ in range(self.n_bootstrap):
            # Resample with replacement
            indices = resample(
                np.arange(n_samples),
                n_samples=n_samples,
                replace=True,
                random_state=None,  # Use current random state
            )

            y_true_boot = y_true[indices]
            y_pred_boot = y_pred[indices]

            # Compute metrics for this bootstrap sample
            # Use only labels from y_true_boot to match official CHAMMI benchmark
            acc = accuracy_score(y_true_boot, y_pred_boot)
            bal_acc = balanced_accuracy_score(y_true_boot, y_pred_boot)
            boot_labels = np.unique(y_true_boot)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                f1 = f1_score(
                    y_true_boot,
                    y_pred_boot,
                    labels=boot_labels,
                    average="macro",
                    zero_division=0,
                )
            # scikit-learn defines MCC as 0 when only one class is present
            mcc = matthews_corrcoef(y_true_boot, y_pred_boot)

            accuracies.append(acc)
            balanced_accuracies.append(bal_acc)
            f1_macros.append(f1)
            mccs.append(mcc)

        # Compute mean and std
        return {
            "accuracy": (np.mean(accuracies), np.std(accuracies)),
            "balanced_accuracy": (
                np.mean(balanced_accuracies),
                np.std(balanced_accuracies),
            ),
            "f1_macro": (np.mean(f1_macros), np.std(f1_macros)),
            "mcc": (np.mean(mccs), np.std(mccs)),
        }

    def _encode_labels(self, metadata: pd.DataFrame) -> Tuple[Dict, np.ndarray]:
        """
        Encode string labels to integers.

        Note: Uses order of appearance (not sorted) to match official CHAMMI benchmark.

        Returns
        -------
        encoding : dict
            Mapping from string labels to integers
        encoded_labels : np.ndarray
            Integer-encoded labels
        """
        # Use list() to preserve order of appearance, matching official benchmark
        unique_labels = list(metadata["Label"].unique())
        encoding = {label: idx for idx, label in enumerate(unique_labels)}
        encoded_labels = metadata["Label"].map(encoding).values
        return encoding, encoded_labels

    def _get_train_test_indices(
        self, metadata: pd.DataFrame, tasks: List[str]
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Extract train and test indices for each task.

        Parameters
        ----------
        metadata : pd.DataFrame
            Metadata with train_test_split and task columns
        tasks : list
            List of task names

        Returns
        -------
        train_indices : np.ndarray
            Indices of training samples
        test_indices_list : list of np.ndarray
            List of test indices for each task
        """
        train_indices = np.where(metadata["train_test_split"] == "Train")[0]
        test_indices_list = [np.where(metadata[task])[0] for task in tasks]

        return train_indices, test_indices_list

    def _evaluate_standard_task(
        self,
        train_X: np.ndarray,
        train_y: np.ndarray,
        test_X: np.ndarray,
        test_y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate a standard task (IID or OOD with shared labels).

        Returns
        -------
        predictions : np.ndarray
            Predicted labels
        ground_truth : np.ndarray
            True labels
        """
        # Create 1-NN classifier with L2 (Euclidean) distance - matches official CHAMMI benchmark
        model = KNeighborsClassifier(
            n_neighbors=1,
            metric="minkowski",
            p=2,
            algorithm="brute",  # Exact search
        )

        # Train and predict
        model.fit(train_X, train_y)
        predictions = model.predict(test_X)

        return predictions, test_y

    def _evaluate_leaveout_task(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        encoded_labels: np.ndarray,
        train_indices: np.ndarray,
        test_indices: np.ndarray,
        leaveout_label: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate a leave-one-out task (OOD with novel class labels).

        For each group (cell_type or Plate):
        - Train on: training set + all other test groups
        - Test on: current group

        Returns
        -------
        predictions : np.ndarray
            Predicted labels (concatenated across all groups)
        ground_truth : np.ndarray
            True labels (concatenated across all groups)
        """
        # Get test set metadata
        test_metadata = metadata.iloc[test_indices].copy()

        # Check if leaveout_label exists
        if leaveout_label not in test_metadata.columns:
            raise ValueError(
                f"Column '{leaveout_label}' not found in metadata. "
                f"Available columns: {list(test_metadata.columns)}\n"
                f"Please ensure the metadata CSV contains the '{leaveout_label}' column "
                f"for leave-one-out evaluation."
            )

        # Check for missing values in leaveout_label
        missing_count = test_metadata[leaveout_label].isna().sum()
        if missing_count > 0:
            print(
                f"    WARNING: {missing_count} samples have missing '{leaveout_label}' values"
            )
            print(f"    Dropping these samples from evaluation...")
            # Remove samples with missing leaveout_label
            valid_mask = ~test_metadata[leaveout_label].isna()
            valid_indices_in_test = np.where(valid_mask)[0]
            test_indices = test_indices[valid_indices_in_test]
            test_metadata = test_metadata[valid_mask].copy()

        # Convert leaveout_label to string to handle mixed types
        test_metadata[leaveout_label] = test_metadata[leaveout_label].astype(str)

        # Get unique groups - use list() to match official benchmark (no sorting)
        groups = list(test_metadata[leaveout_label].unique())
        print(f"    Leave-one-out evaluation with {len(groups)} groups: {groups}")

        all_predictions = []
        all_ground_truth = []

        for group in groups:
            # Get indices for current group (to test on)
            group_mask = test_metadata[leaveout_label] == group
            group_indices_in_test = np.where(group_mask)[0]
            group_indices_global = test_indices[group_indices_in_test]

            # Get indices for all other groups (to train on)
            other_mask = test_metadata[leaveout_label] != group
            other_indices_in_test = np.where(other_mask)[0]
            other_indices_global = test_indices[other_indices_in_test]

            # Combine training set with other test groups
            rest_indices = np.concatenate([train_indices, other_indices_global])

            # Extract features and labels
            rest_X = embeddings[rest_indices]
            rest_y = encoded_labels[rest_indices]
            group_X = embeddings[group_indices_global]
            group_y = encoded_labels[group_indices_global]

            # Train and predict with 1-NN using L2 distance (matches official benchmark)
            model = KNeighborsClassifier(
                n_neighbors=1, metric="minkowski", p=2, algorithm="brute"
            )
            model.fit(rest_X, rest_y)
            group_predictions = model.predict(group_X)

            all_predictions.append(group_predictions)
            all_ground_truth.append(group_y)

        # Concatenate results from all groups
        predictions = np.concatenate(all_predictions)
        ground_truth = np.concatenate(all_ground_truth)

        return predictions, ground_truth

    def evaluate_dataset(
        self, embeddings: np.ndarray, metadata: pd.DataFrame, dataset_name: str
    ) -> Dict:
        """
        Evaluate all tasks for a dataset.

        Parameters
        ----------
        embeddings : np.ndarray
            Feature embeddings
        metadata : pd.DataFrame
            Metadata with labels and task assignments
        dataset_name : str
            Name of dataset

        Returns
        -------
        results : dict
            Dictionary containing:
            - 'tasks': list of task names
            - 'metrics': dict with mean and std for each metric per task
            - 'reports_str': list of classification reports per task
            - 'reports_dict': list of classification report dicts per task
            - 'label_encoding': mapping from string labels to integers
        """
        print(f"\n{'='*80}")
        print(f"Evaluating {dataset_name}")
        print(f"{'='*80}")

        # Get dataset configuration
        config = self.TASK_CONFIG[dataset_name]
        tasks = config["tasks"]
        leave_out = config["leave_out"]
        leaveout_label = config["leaveout_label"]

        # Encode labels
        label_encoding, encoded_labels = self._encode_labels(metadata)
        reverse_encoding = {v: k for k, v in label_encoding.items()}

        # Get train/test splits
        train_indices, test_indices_list = self._get_train_test_indices(metadata, tasks)

        print(f"\nTrain set: {len(train_indices)} samples")
        for task, test_indices in zip(tasks, test_indices_list):
            print(f"{task}: {len(test_indices)} test samples")

        # Sanity check: print label distribution in train set
        train_labels = metadata.iloc[train_indices]["Label"].value_counts()
        print(f"\nTrain set label distribution (top 5):")
        for label, count in train_labels.head(5).items():
            print(f"  {label}: {count}")

        # Store results - includes both raw metrics (for official comparison) and bootstrapped
        metrics_per_task = {
            # Raw metrics (matching official CHAMMI benchmark output)
            "accuracy": [],
            "f1_macro": [],
            # Bootstrapped metrics with confidence intervals
            "accuracy_mean": [],
            "accuracy_std": [],
            "balanced_accuracy_mean": [],
            "balanced_accuracy_std": [],
            "f1_macro_mean": [],
            "f1_macro_std": [],
            "mcc_mean": [],
            "mcc_std": [],
        }
        reports_str = []
        reports_dict = []

        # Evaluate each task
        for task_idx, task in enumerate(tasks):
            print(f"\n{'-'*80}")
            print(f"Task: {task}")
            print(f"{'-'*80}")

            test_indices = test_indices_list[task_idx]

            # Extract train and test data
            train_X = embeddings[train_indices]
            train_y = encoded_labels[train_indices]
            test_X = embeddings[test_indices]
            test_y = encoded_labels[test_indices]

            # Evaluate task
            if task == leave_out:
                # Leave-one-out evaluation for novel classes
                predictions, ground_truth = self._evaluate_leaveout_task(
                    embeddings,
                    metadata,
                    encoded_labels,
                    train_indices,
                    test_indices,
                    leaveout_label,
                )
            else:
                # Standard evaluation
                predictions, ground_truth = self._evaluate_standard_task(
                    train_X, train_y, test_X, test_y
                )

            # Compute raw metrics (matching official CHAMMI benchmark)
            raw_accuracy = accuracy_score(ground_truth, predictions)
            # Use only labels from ground_truth to match official CHAMMI benchmark
            gt_labels = np.unique(ground_truth)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                raw_f1_macro = f1_score(
                    ground_truth,
                    predictions,
                    labels=gt_labels,
                    average="macro",
                    zero_division=0,
                )

            # Store raw metrics
            metrics_per_task["accuracy"].append(raw_accuracy)
            metrics_per_task["f1_macro"].append(raw_f1_macro)

            # Compute metrics with bootstrap for confidence intervals
            print(f"Computing bootstrapped metrics ({self.n_bootstrap} iterations)...")
            boot_metrics = self._bootstrap_metrics(ground_truth, predictions)

            # Store bootstrapped metrics
            metrics_per_task["accuracy_mean"].append(boot_metrics["accuracy"][0])
            metrics_per_task["accuracy_std"].append(boot_metrics["accuracy"][1])
            metrics_per_task["balanced_accuracy_mean"].append(
                boot_metrics["balanced_accuracy"][0]
            )
            metrics_per_task["balanced_accuracy_std"].append(
                boot_metrics["balanced_accuracy"][1]
            )
            metrics_per_task["f1_macro_mean"].append(boot_metrics["f1_macro"][0])
            metrics_per_task["f1_macro_std"].append(boot_metrics["f1_macro"][1])
            metrics_per_task["mcc_mean"].append(boot_metrics["mcc"][0])
            metrics_per_task["mcc_std"].append(boot_metrics["mcc"][1])

            # Compute classification report (non-bootstrapped)
            # Use only labels from ground_truth to match official CHAMMI benchmark
            unique_labels = np.unique(ground_truth)
            label_names = [reverse_encoding[idx] for idx in unique_labels]

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="y_pred contains classes not in y_true"
                )
                report_str = classification_report(
                    ground_truth,
                    predictions,
                    labels=unique_labels,
                    target_names=label_names,
                )
                report_dict = classification_report(
                    ground_truth,
                    predictions,
                    labels=unique_labels,
                    target_names=label_names,
                    output_dict=True,
                )

            reports_str.append(report_str)
            reports_dict.append(report_dict)

            # Print results
            print(f"\nRaw Metrics (official CHAMMI benchmark format):")
            print(f"  Accuracy:          {raw_accuracy:.4f}")
            print(f"  F1-Macro:          {raw_f1_macro:.4f}")
            print(f"\nBootstrapped Metrics (with confidence intervals):")
            print(
                f"  Accuracy:          {boot_metrics['accuracy'][0]:.4f} ± {boot_metrics['accuracy'][1]:.4f}"
            )
            print(
                f"  Balanced Accuracy: {boot_metrics['balanced_accuracy'][0]:.4f} ± {boot_metrics['balanced_accuracy'][1]:.4f}"
            )
            print(
                f"  F1-Macro:          {boot_metrics['f1_macro'][0]:.4f} ± {boot_metrics['f1_macro'][1]:.4f}"
            )
            print(
                f"  MCC:               {boot_metrics['mcc'][0]:.4f} ± {boot_metrics['mcc'][1]:.4f}"
            )
            print(f"\n{report_str}")

        return {
            "dataset": dataset_name,
            "tasks": tasks,
            "metrics": metrics_per_task,
            "reports_str": reports_str,
            "reports_dict": reports_dict,
            "label_encoding": label_encoding,
        }

    def compute_chammi_score(
        self,
        allen_f1_mean: List[float],
        hpa_f1_mean: List[float],
        cp_f1_mean: List[float],
    ) -> float:
        """
        Compute CHAMMI Performance Score (CPS) as defined in the paper.

        CPS = W_Task_2/3 + (H_Task_2 + H_Task_3)/6 + (C_Task_2 + C_Task_3 + C_Task_4)/9

        Parameters
        ----------
        allen_f1_mean : list
            F1-macro mean scores for Allen [Task_one, Task_two]
        hpa_f1_mean : list
            F1-macro mean scores for HPA [Task_one, Task_two, Task_three]
        cp_f1_mean : list
            F1-macro mean scores for CP [Task_one, Task_two, Task_three, Task_four]

        Returns
        -------
        cps : float
            CHAMMI Performance Score
        """
        # Extract generalization tasks (Task_two onwards)
        W_Task_2 = allen_f1_mean[1] if len(allen_f1_mean) > 1 else 0
        H_Task_2 = hpa_f1_mean[1] if len(hpa_f1_mean) > 1 else 0
        H_Task_3 = hpa_f1_mean[2] if len(hpa_f1_mean) > 2 else 0
        C_Task_2 = cp_f1_mean[1] if len(cp_f1_mean) > 1 else 0
        C_Task_3 = cp_f1_mean[2] if len(cp_f1_mean) > 2 else 0
        C_Task_4 = cp_f1_mean[3] if len(cp_f1_mean) > 3 else 0

        # Compute weighted average
        cps = (
            W_Task_2 / 3
            + (H_Task_2 + H_Task_3) / 6
            + (C_Task_2 + C_Task_3 + C_Task_4) / 9
        )

        return cps


def save_results(results: Dict, output_dir: str):
    """
    Save evaluation results to JSON and CSV files.

    Parameters
    ----------
    results : dict
        Results dictionary from evaluate_dataset
    output_dir : str
        Directory to save results
    """
    dataset_name = results["dataset"]

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save detailed JSON results
    json_results = {
        "target_encoding": results["label_encoding"],  # Match official key name
        "metrics": results["metrics"],
    }
    for task_idx, task in enumerate(results["tasks"]):
        json_results[task] = results["reports_dict"][task_idx]

    json_path = os.path.join(output_dir, f"{dataset_name}_1nn_l2_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)

    print(f"\nSaved detailed results to: {json_path}")

    # Save summary CSV for this dataset
    summary_df = pd.DataFrame(
        {
            "dataset": [dataset_name] * len(results["tasks"]),
            "task": results["tasks"],
            "classifier": ["knn"] * len(results["tasks"]),  # Match official format
            # Raw metrics (matching official CHAMMI benchmark)
            "accuracy": results["metrics"]["accuracy"],
            "f1_score_macro": results["metrics"][
                "f1_macro"
            ],  # Match official column name
            # Bootstrapped metrics with confidence intervals
            "accuracy_mean": results["metrics"]["accuracy_mean"],
            "accuracy_std": results["metrics"]["accuracy_std"],
            "balanced_accuracy_mean": results["metrics"]["balanced_accuracy_mean"],
            "balanced_accuracy_std": results["metrics"]["balanced_accuracy_std"],
            "f1_macro_mean": results["metrics"]["f1_macro_mean"],
            "f1_macro_std": results["metrics"]["f1_macro_std"],
            "mcc_mean": results["metrics"]["mcc_mean"],
            "mcc_std": results["metrics"]["mcc_std"],
        }
    )

    csv_path = os.path.join(output_dir, f"{dataset_name}_knn_l2_summary.csv")
    summary_df.to_csv(csv_path, index=False)

    print(f"Saved summary to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="CHAMMI Evaluation Script - 1-NN with L2 distance (matching official benchmark)"
    )

    parser.add_argument(
        "--combined-embeddings",
        type=str,
        required=True,
        help="Path to combined embeddings .npy file (HPA, Allen, CP concatenated in that order)",
    )

    # Metadata paths
    parser.add_argument(
        "--allen-metadata",
        type=str,
        required=True,
        help="Path to Allen metadata CSV file",
    )
    parser.add_argument(
        "--hpa-metadata", type=str, required=True, help="Path to HPA metadata CSV file"
    )
    parser.add_argument(
        "--cp-metadata", type=str, required=True, help="Path to CP metadata CSV file"
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./chammi_results",
        help="Output directory for results",
    )

    # Evaluation parameters
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap iterations for computing confidence intervals",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    # Initialize evaluator
    evaluator = CHAMMI_Evaluator(
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )

    print("=" * 80)
    print("CHAMMI BENCHMARK EVALUATION - 1-NN with L2 Distance")
    print("(Matching official CHAMMI benchmark methodology)")
    print("=" * 80)
    print(f"Bootstrap iterations: {args.n_bootstrap}")

    print("\nMode: Combined embeddings file (HPA, Allen, CP concatenated)")

    # Load combined embeddings
    print(f"\nLoading combined embeddings from: {args.combined_embeddings}")
    combined_embeddings = np.load(args.combined_embeddings)

    print(f"Combined embeddings shape: {combined_embeddings.shape}")

    # Load separate metadata files
    print(f"\nLoading HPA metadata from: {args.hpa_metadata}")
    hpa_metadata = pd.read_csv(args.hpa_metadata)
    print(f"HPA metadata shape: {hpa_metadata.shape}")

    print(f"\nLoading Allen metadata from: {args.allen_metadata}")
    allen_metadata = pd.read_csv(args.allen_metadata)
    print(f"Allen metadata shape: {allen_metadata.shape}")

    print(f"\nLoading CP metadata from: {args.cp_metadata}")
    cp_metadata = pd.read_csv(args.cp_metadata)
    print(f"CP metadata shape: {cp_metadata.shape}")

    # Verify total length matches
    total_expected = len(hpa_metadata) + len(allen_metadata) + len(cp_metadata)
    if len(combined_embeddings) != total_expected:
        raise ValueError(
            f"Combined embeddings length ({len(combined_embeddings)}) does not match "
            f"sum of metadata lengths ({total_expected}): "
            f"HPA={len(hpa_metadata)}, Allen={len(allen_metadata)}, CP={len(cp_metadata)}"
        )

    # Split embeddings in order: HPA, Allen, CP
    hpa_end = len(hpa_metadata)
    allen_end = hpa_end + len(allen_metadata)

    hpa_embeddings = combined_embeddings[:hpa_end]
    allen_embeddings = combined_embeddings[hpa_end:allen_end]
    cp_embeddings = combined_embeddings[allen_end:]

    print(f"\nSplit embeddings:")
    print(f"  HPA: {hpa_embeddings.shape}")
    print(f"  Allen: {allen_embeddings.shape}")
    print(f"  CP: {cp_embeddings.shape}")

    # Evaluate all three datasets
    all_results = []

    # HPA
    hpa_results = evaluator.evaluate_dataset(hpa_embeddings, hpa_metadata, "HPA")
    save_results(hpa_results, args.output_dir)
    all_results.append(hpa_results)

    # Allen
    allen_results = evaluator.evaluate_dataset(
        allen_embeddings, allen_metadata, "Allen"
    )
    save_results(allen_results, args.output_dir)
    all_results.append(allen_results)

    # CP
    cp_results = evaluator.evaluate_dataset(cp_embeddings, cp_metadata, "CP")
    save_results(cp_results, args.output_dir)
    all_results.append(cp_results)

    # Compute CHAMMI Performance Score using raw f1_macro (for official comparison)
    cps = evaluator.compute_chammi_score(
        allen_results["metrics"]["f1_macro"],  # Use raw metrics
        hpa_results["metrics"]["f1_macro"],
        cp_results["metrics"]["f1_macro"],
    )

    # Create combined summary
    combined_rows = []
    for r in all_results:
        for task_idx, task in enumerate(r["tasks"]):
            combined_rows.append(
                {
                    "dataset": r["dataset"],
                    "task": task,
                    "classifier": "knn",  # Match official format
                    # Raw metrics (matching official CHAMMI benchmark)
                    "accuracy": r["metrics"]["accuracy"][task_idx],
                    "f1_score_macro": r["metrics"]["f1_macro"][
                        task_idx
                    ],  # Match official column name
                    # Bootstrapped metrics with confidence intervals
                    "accuracy_mean": r["metrics"]["accuracy_mean"][task_idx],
                    "accuracy_std": r["metrics"]["accuracy_std"][task_idx],
                    "balanced_accuracy_mean": r["metrics"]["balanced_accuracy_mean"][
                        task_idx
                    ],
                    "balanced_accuracy_std": r["metrics"]["balanced_accuracy_std"][
                        task_idx
                    ],
                    "f1_macro_mean": r["metrics"]["f1_macro_mean"][task_idx],
                    "f1_macro_std": r["metrics"]["f1_macro_std"][task_idx],
                    "mcc_mean": r["metrics"]["mcc_mean"][task_idx],
                    "mcc_std": r["metrics"]["mcc_std"][task_idx],
                }
            )

    combined_df = pd.DataFrame(combined_rows)

    combined_csv_path = os.path.join(args.output_dir, "knn_l2_full_results.csv")
    combined_df.to_csv(combined_csv_path, index=False)

    # Print final summary
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}\n")

    # Print in a nice format
    print(combined_df.to_string(index=False, float_format="%.4f"))

    print(f"\n{'='*80}")
    print(f"CHAMMI Performance Score (CPS): {cps:.4f}")
    print(f"{'='*80}\n")
    print(f"All results saved to: {args.output_dir}")
    print(f"Combined summary: {combined_csv_path}")


if __name__ == "__main__":
    main()
