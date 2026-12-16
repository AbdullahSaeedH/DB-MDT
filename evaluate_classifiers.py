"""
DB-MDT Evaluation Pipeline
Benchmarks 21 classifiers on DB-MDT transformed multi-label datasets.
Presented at ACIT 2026, Zarqa University, Jordan.
"""

import warnings
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import (
    GradientBoostingClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import (
    PassiveAggressiveClassifier,
    SGDClassifier,
    RidgeClassifier,
    LogisticRegression,
)
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier

warnings.filterwarnings("ignore")


def get_classifiers(random_state: int = 42) -> dict:
    """Return dictionary of 21 benchmark classifiers."""
    return {
        "Nearest Centroid": NearestCentroid(),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "Passive Aggressive": PassiveAggressiveClassifier(random_state=random_state),
        "LDA": LinearDiscriminantAnalysis(),
        "Neural Network (MLP)": MLPClassifier(random_state=random_state, max_iter=500),
        "Bernoulli NB": BernoulliNB(),
        "SGD Classifier": SGDClassifier(random_state=random_state),
        "Ridge Classifier": RidgeClassifier(random_state=random_state),
        "Bagging": BaggingClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "Extra Trees": ExtraTreesClassifier(random_state=random_state),
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(random_state=random_state, max_iter=500),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=random_state),
        "Linear SVC": LinearSVC(random_state=random_state, max_iter=1000),
        "Gaussian NB": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "QDA": QuadraticDiscriminantAnalysis(),
        "Dummy Classifier (Baseline)": DummyClassifier(strategy="stratified", random_state=random_state),
    }


def evaluate_dataset(
    csv_path: str,
    target_col: str = "DMDT_Target",
    dataset_name: str = "Scene",
    output_csv: str = "Models_Comparison_Results.csv",
    output_fig: str = "Models_Comparison_Plot.png",
) -> pd.DataFrame:
    """Load balanced dataset, train 21 classifiers, and save metrics + chart."""
    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = get_classifiers(random_state=42)
    results = []

    print(f"Evaluating {len(models)} classifiers on {dataset_name} dataset...\n")

    for name, model in models.items():
        try:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)

            results.append([name, acc, f1, prec, rec])
            print(f"[OK] {name:<28} | Accuracy: {acc:.4f} | Macro/Weighted F1: {f1:.4f}")
        except Exception as exc:
            print(f"[ERROR] {name}: {exc}")

    results_df = (
        pd.DataFrame(results, columns=["Classifier", "Accuracy", "F1-Score", "Precision", "Recall"])
        .sort_values(by="Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    results_df.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")

    plot_df = results_df.set_index("Classifier")
    plot_df.plot(kind="bar", figsize=(16, 7), colormap="Set2", edgecolor="black", width=0.8)
    plt.title(
        f"Performance Comparison of 21 Classifiers on {dataset_name} Dataset (DB-MDT Balanced)",
        fontsize=15,
        fontweight="bold",
    )
    plt.xlabel("Classifier", fontsize=13)
    plt.ylabel("Score", fontsize=13)
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45, ha="right")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_fig, dpi=300, bbox_inches="tight")
    plt.show()

    return results_df


if __name__ == "__main__":
    evaluate_dataset(
        csv_path="scene_DMDT_Balanced.csv",
        target_col="DMDT_Target",
        dataset_name="Scene",
    )
