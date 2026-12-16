"""
DB-MDT: Dynamic Balancing-Minority-Driven Transformation
for Imbalance Mitigation in Multi-Label Data.

Presented at the 27th International Arab Conference on Information Technology (ACIT 2026),
Zarqa University, Jordan.
Author: Abdullah Saeed Hamad Garadan
"""

from typing import List, Tuple, Union
import numpy as np
import pandas as pd


class DBMDTTransformer:
    """
    Dynamic Balancing-Minority-Driven Transformation (DB-MDT).

    Transforms multi-label datasets into single-label datasets while mitigating
    label imbalance without discarding any instances. For each multi-label instance,
    the algorithm dynamically selects one active label that currently has the
    lowest cumulative assignment count, breaking ties randomly with a fixed seed.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.label_counts_ = None
        self.label_names_ = None

    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        Y: Union[pd.DataFrame, np.ndarray],
        label_names: List[str] = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Transform multi-label binary matrix Y into a balanced single-label target.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray of shape (n_samples, n_features)
            Feature matrix.
        Y : pd.DataFrame or np.ndarray of shape (n_samples, n_labels)
            Binary multi-label indicator matrix (0 or 1).
        label_names : list of str, optional
            Names of the labels. Inferred from Y.columns if Y is a DataFrame.

        Returns
        -------
        X_df : pd.DataFrame
            Feature DataFrame.
        y_transformed : pd.Series
            Single-label target series named 'DMDT_Target'.
        """
        if isinstance(Y, pd.DataFrame):
            self.label_names_ = list(Y.columns)
            Y_arr = Y.to_numpy(dtype=int)
        else:
            Y_arr = np.asarray(Y, dtype=int)
            self.label_names_ = (
                label_names
                if label_names is not None
                else [f"Label_{i}" for i in range(Y_arr.shape[1])]
            )

        if isinstance(X, pd.DataFrame):
            X_df = X.copy().reset_index(drop=True)
        else:
            X_df = pd.DataFrame(X)

        n_samples, n_labels = Y_arr.shape
        counts = np.zeros(n_labels, dtype=int)
        assigned_targets = []

        for idx in range(n_samples):
            active_indices = np.where(Y_arr[idx] == 1)[0]

            if len(active_indices) == 0:
                # Retain instances with no active labels under an explicit 'No_Label' class
                assigned_targets.append("No_Label")
                continue

            # Find the minimum current counter among the active labels
            active_counts = counts[active_indices]
            min_count = np.min(active_counts)
            candidate_indices = active_indices[active_counts == min_count]

            # Break ties randomly using the fixed random generator
            chosen_idx = int(self.rng.choice(candidate_indices))
            counts[chosen_idx] += 1
            assigned_targets.append(self.label_names_[chosen_idx])

        self.label_counts_ = dict(zip(self.label_names_, counts.tolist()))
        y_transformed = pd.Series(assigned_targets, name="DMDT_Target")

        return X_df, y_transformed

    def transform_and_save(
        self,
        input_csv: str,
        label_cols: List[str],
        output_csv: str,
    ) -> pd.DataFrame:
        """
        Load a raw multi-label CSV file, apply DB-MDT, and save the balanced CSV.
        """
        df = pd.read_csv(input_csv)
        X = df.drop(columns=label_cols)
        Y = df[label_cols]

        X_df, y_target = self.fit_transform(X, Y, label_names=label_cols)
        balanced_df = pd.concat([X_df, y_target], axis=1)
        balanced_df.to_csv(output_csv, index=False)

        print(f"DB-MDT transformation complete. Saved to: {output_csv}")
        print("Final label distribution:", self.label_counts_)
        return balanced_df


if __name__ == "__main__":
    # Example usage on the Scene multi-label dataset (6 labels)
    scene_labels = ["Beach", "Sunset", "FallFoliage", "Field", "Mountain", "Urban"]
    transformer = DBMDTTransformer(random_state=42)
    # transformer.transform_and_save("scene_raw.csv", scene_labels, "scene_DMDT_Balanced.csv")
