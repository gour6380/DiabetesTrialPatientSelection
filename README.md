# Diabetes Trial Patient Selection

> Predicting diabetes patient hospitalization duration to identify candidates for a Phase III clinical trial.

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%7C%20TFP-orange.svg)](#)
[![Fairness](https://img.shields.io/badge/Fairness-Aequitas-teal.svg)](#)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](#)

## Overview

This project builds a patient selection model for a hypothetical Phase III diabetes drug trial. The trial requires patients who are likely to remain hospitalized for at least 5 days, giving the clinical team enough time for drug administration, monitoring, and medication adherence training.

The solution uses a synthetic, course-modified dataset derived from the UCI Diabetes 130-US hospitals dataset. It prepares encounter-level patient features, trains a probabilistic regression model to estimate `time_in_hospital`, converts predictions into binary trial inclusion labels, and evaluates model fairness across key demographic groups.

## Key Features

- **Encounter-level modeling dataset**: Reduces line-level clinical records to one first encounter per patient to limit leakage from future visits.
- **Medication dimensionality reduction**: Maps granular NDC medication codes to generic drug names before creating model features.
- **Structured EHR feature engineering**: Combines demographic variables, diagnosis codes, medication indicators, and normalized utilization features.
- **Probabilistic regression**: Uses TensorFlow Probability to predict hospitalization length with predictive uncertainty.
- **Trial inclusion output**: Converts regression predictions into include/exclude labels using a 5-day stay threshold.
- **Bias analysis**: Uses Aequitas to compare model behavior across race and gender groups.

## Problem Statement

A diabetes drug candidate requires multi-day inpatient monitoring during Phase III testing. The business and clinical goal is to identify patients who are likely to stay in the hospital long enough for trial participation without adding significant operational cost.

The modeling task is to predict hospitalization length from EHR-derived features, then select patients whose predicted stay is at least 5 days. Because this decision affects patient selection, the model is also evaluated for demographic bias.

## Results

The notebook evaluates the binary trial inclusion labels derived from probabilistic length-of-stay predictions.

| Metric | Value |
|--------|------:|
| ROC AUC | 0.7025 |
| Weighted F1 Score | 0.7388 |
| Accuracy | 0.75 |

Class-level performance on the test split:

| Class | Meaning | Precision | Recall | F1-score | Support |
|------:|---------|----------:|-------:|---------:|--------:|
| 0 | Stay < 5 days | 0.75 | 0.91 | 0.82 | 6,766 |
| 1 | Stay >= 5 days | 0.77 | 0.50 | 0.60 | 4,089 |

The model is conservative when selecting long-stay patients. It has stronger precision than recall for the trial-eligible class, meaning selected patients are often correct, but a meaningful number of eligible long-stay patients are missed.

## Dataset

- **Dataset**: Synthetic denormalized diabetes EHR dataset derived from the UCI Diabetes 130-US hospitals dataset.
- **Source reference**: [UCI Diabetes 130-US hospitals for years 1999-2008](https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals+for+years+1999-2008)
- **Rows**: 143,424 line-level records.
- **Unique encounters**: 101,766.
- **Unique patients**: 71,518.
- **Target**: `time_in_hospital`, an integer number of days between admission and discharge.
- **Modeling threshold**: Predicted stay `>= 5` days maps to a positive trial inclusion label.

The dataset is included in this repository under `starter_code/data/final_project_dataset.csv` for the course project workflow.

## Methodology

1. **Schema and exploratory review**: Inspect missingness, cardinality, demographic distributions, and target distribution.
2. **NDC code reduction**: Join medication records to an NDC lookup table and reduce granular codes to generic drug names.
3. **Patient-level selection**: Select each patient's first encounter to reduce leakage from future encounters.
4. **Encounter aggregation**: Aggregate medication data into one-hot generic drug indicators at the encounter level.
5. **Feature selection and preprocessing**:
   - Categorical features: race, gender, age, diagnosis codes, and medication indicators.
   - Numeric features: `num_lab_procedures` and `num_medications`.
   - Numeric normalization uses z-scores computed from the training split.
6. **Train/validation/test split**: Split by `patient_nbr` into 60% train, 20% validation, and 20% test partitions.
7. **Model training**: Train a TensorFlow Sequential model with feature columns, dense layers, and TensorFlow Probability distribution output.
8. **Prediction conversion**: Convert predicted mean hospitalization duration into binary include/exclude labels.
9. **Evaluation and fairness review**: Report classification metrics and analyze Aequitas group metrics for race and gender.

## Model Pipeline

```text
Line-level EHR records
  -> NDC-to-generic medication mapping
  -> first encounter per patient
  -> encounter-level aggregation
  -> feature columns and normalized numeric inputs
  -> TensorFlow Probability regression model
  -> predicted time_in_hospital
  -> binary trial inclusion label
  -> performance and fairness analysis
```

## Tech Stack

**Languages and tools**
- Python
- Jupyter Notebook
- Git and GitHub

**Libraries**
- pandas
- NumPy
- matplotlib
- scikit-learn
- TensorFlow
- TensorFlow Probability
- Aequitas

## Project Structure

```text
DiabetesTrialPatientSelection/
├── README.md
├── data_schema_references/
│   ├── IDs_mapping.csv
│   ├── ndc_lookup_table.csv
│   └── project_data_schema.csv
└── starter_code/
    ├── __init__.py
    ├── data/
    │   └── final_project_dataset.csv
    ├── diabetes_vocab/
    │   ├── age_vocab.txt
    │   ├── gender_vocab.txt
    │   ├── primary_diagnosis_code_vocab.txt
    │   ├── race_vocab.txt
    │   └── ...
    ├── medication_lookup_tables/
    │   └── final_ndc_lookup_table
    ├── student_project.ipynb
    ├── student_utils.py
    └── utils.py
```

## File Guide

| File / Folder | Purpose |
|---------------|---------|
| `starter_code/student_project.ipynb` | Main notebook containing data analysis, model training, evaluation, and fairness analysis. |
| `starter_code/student_utils.py` | Student-implemented helper functions for NDC reduction, patient splitting, feature columns, and binary predictions. |
| `starter_code/utils.py` | Shared utility functions for aggregation, preprocessing, TensorFlow datasets, and probabilistic layers. |
| `starter_code/data/final_project_dataset.csv` | Synthetic diabetes EHR project dataset. |
| `starter_code/medication_lookup_tables/final_ndc_lookup_table` | Lookup table used to map NDC codes to generic drug names. |
| `starter_code/diabetes_vocab/` | Vocabulary files used by TensorFlow categorical feature columns. |
| `data_schema_references/` | Data dictionary and reference mappings for source fields. |

## Setup

This project was completed with an older Udacity/TensorFlow notebook stack. Use a Python 3.7-compatible environment for best compatibility with TensorFlow feature columns, TensorFlow Probability, and Aequitas.

### Clone the Repository

```bash
git clone https://github.com/gour6380/DiabetesTrialPatientSelection.git
cd DiabetesTrialPatientSelection
```

### Create an Environment

```bash
conda create -n diabetes-trial-env python=3.7
conda activate diabetes-trial-env
```

### Install Dependencies

This repository does not include a pinned dependency file. Install the core notebook dependencies manually:

```bash
pip install jupyter pandas numpy matplotlib scikit-learn tensorflow tensorflow-probability aequitas
```

If your platform has trouble resolving older TensorFlow packages, use a Python 3.7-compatible TensorFlow environment or the original Udacity course environment.

## How to Run

Open the main notebook from the `starter_code` directory:

```bash
cd starter_code
jupyter notebook student_project.ipynb
```

Run the notebook cells in order. The workflow loads the dataset, prepares features, trains the probabilistic regression model, converts predictions into trial inclusion labels, and evaluates model performance and fairness.

## Expected Outputs

Running the notebook produces:

- Exploratory summaries of missingness, cardinality, age, gender, and target distributions.
- An aggregated encounter-level modeling dataset.
- Train, validation, and test partitions split by patient.
- TensorFlow categorical and numeric feature columns.
- A trained TensorFlow Probability regression model.
- Probabilistic predictions with mean and standard deviation for each test record.
- Binary trial inclusion labels based on the 5-day predicted stay threshold.
- Classification metrics and Aequitas fairness summaries for race and gender.

## Fairness Analysis

The model shows similar overall performance across gender groups. Race-level analysis is more nuanced: the Caucasian group has the highest positive predictive rate, while African American, Asian, and Other groups show elevated false positive rate disparity relative to the Caucasian reference group.

The largest reported FPR disparity is for African American patients at approximately `1.37` relative to the reference group. This does not show extreme disparity, but it is a meaningful fairness concern for any clinical trial selection workflow.

## Limitations

- The dataset is synthetic and course-modified, so results should not be interpreted as clinical evidence.
- The model has limited recall for patients with hospital stays of at least 5 days.
- Diagnosis and medication features are simplified compared with production EHR and claims systems.
- The dependency stack is older and may require version adjustments on newer machines.
- No deployment interface or production inference pipeline is included.

## Future Improvements

- Tune the inclusion threshold based on clinical or operational cost tradeoffs.
- Add class weighting or threshold optimization to improve recall for long-stay patients.
- Enrich features with longitudinal utilization, lab trends, and additional comorbidity indicators.
- Improve fairness monitoring and evaluate mitigation strategies before real-world use.
- Add a pinned environment file for reproducible setup.

## Acknowledgements

- Dataset source: [UCI Diabetes 130-US hospitals for years 1999-2008](https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals+for+years+1999-2008)
- Project context and starter code: Udacity AI for Healthcare coursework.
- Probabilistic modeling approach adapted from TensorFlow Probability regression examples.

## License

This project is licensed under the MIT License.
