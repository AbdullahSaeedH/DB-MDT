# DB-MDT: Dynamic Balancing-Minority-Driven Transformation for Imbalance Mitigation in Multi-Label Data

Official implementation of **DB-MDT**, presented at the **27th International Arab Conference on Information Technology (ACIT 2026)**, Zarqa University, Jordan.

## Overview
Multi-label classification often suffers from severe class imbalance across label combinations. **DB-MDT** introduces a dynamic balancing, minority-driven transformation approach that mitigates label imbalance without discarding instances prior to model training.

## Experimental Setup
* **Datasets:** Emotions, Flags, and Scene (multi-label benchmarks).
* **Evaluation:** Benchmarked across **21 classifier configurations** using Accuracy, Weighted/Macro F1-Score, Precision, and Recall.

## Repository Structure
* `db_mdt.py` – Core `DBMDTTransformer` class implementing the dynamic minority-driven transformation algorithm.
* `evaluate_classifiers.py` – Benchmarking pipeline evaluating 21 classifiers on DB-MDT balanced datasets.
* `requirements.txt` – Required Python dependencies (`numpy`, `pandas`, `scikit-learn`, `matplotlib`).

## Citation
If you find this work useful, please cite our ACIT 2026 paper:
```bibtex
@inproceedings{garadan2026dbmdt,
  title={DB-MDT: Dynamic Balancing-Minority-Driven Transformation for Imbalance Mitigation in Multi-Label Data},
  author={Garadan, Abdullah Saeed Hamad},
  booktitle={27th International Arab Conference on Information Technology (ACIT)},
  year={2026}
}
