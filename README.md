# Lettuce Intelligence

### Hydroponic Nutrient Expert System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Soft Computing](https://img.shields.io/badge/Soft_Computing-Fuzzy_Logic-green)
![Status](https://img.shields.io/badge/Status-Academic_Research-blue)

## Project Overview

Lettuce Intelligence is a fuzzy expert system integrating
Fuzzy C-Means, Gaussian parameter estimation, and Fuzzy
Mamdani inference to assess hydroponic lettuce nutrient
solution suitability.

This project was developed as an individual Soft Computing
research project at Diponegoro University, Indonesia.

## System Architecture

```mermaid
flowchart TD
    A[Dataset] --> B[Data Preprocessing]
    B --> C[Fuzzy C-Means]
    C --> D[Gaussian Parameter Estimation]
    D --> E[Fuzzy Mamdani Inference]
    E --> F[Unsuitability Index]
    F --> G[Model Evaluation]
    F --> H[Streamlit Dashboard]
```

## Research Methodology

- Data preprocessing and dataset splitting
- Fuzzy C-Means clustering
- Gaussian membership parameter estimation
- Fuzzy Mamdani inference
- MIN-MAX fuzzy operators
- Centroid defuzzification
- Sensitivity analysis
- Error and root cause analysis

## Dataset

Source: [Lettuce Growth Days Analysis](https://www.kaggle.com/datasets/jurisjurko/lettuce/data)

| Component | Value |
|---|---:|
| Total observations | 3,169 |
| Training observations | 2,533 |
| Testing observations | 636 |
| Input variables | 2 |
| Gaussian membership functions | 6 |
| Fuzzy inference rules | 9 |
| Output index | 0-100 |

## Input Variables

| Variable | Dataset Domain | Reference Scenario |
|---|---|---|
| pH | 6.0-6.8 | 5.6-7.0 |
| TDS | 400-800 ppm | 740-1200 ppm |

## Model Performance

| Metric | Result |
|---|---:|
| ROC-AUC | 0.999944 |
| Average Precision | 0.999990 |
| Accuracy | 99.6855% |
| Precision | 0.998138 |
| Recall | 0.998138 |
| F1-score | 0.998138 |
| Classification errors | 2 / 636 |

### Confusion Matrix

| Actual / Predicted | Suitable | Unsuitable |
|---|---:|---:|
| Suitable | 98 | 1 |
| Unsuitable | 1 | 536 |

These results represent exploratory agreement with a
literature-based reference scenario, not independent
biological validation.

## Error Analysis

Two misclassified observations were identified near the
reference TDS boundary of 740 ppm.

| Error | pH | TDS | Index |
|---|---:|---:|---:|
| False Positive | 6.8 | 741 | 51.307293 |
| False Negative | 6.7 | 739 | 51.163802 |

Both errors occurred only 1 ppm from the reference boundary.

## Streamlit Dashboard

The interactive application provides:

- pH and TDS input simulation
- Nutrient unsuitability index
- Gaussian membership visualization
- Fuzzy rule base visualization
- Rule activation and aggregation
- Model evaluation
- CSV export

## Research Notebooks

| Notebook | Description |
|---|---|
| 01_Preprocessing.ipynb | Data preparation |
| 02_Fuzzy_C_Means.ipynb | Fuzzy clustering |
| 03_Estimasi_Parameter.ipynb | Gaussian parameter estimation |
| 04_Fuzzy_Mamdani.ipynb | Fuzzy expert system |
| 05_Evaluasi_dan_Validasi_Model.ipynb | Evaluation and error analysis |

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app/app.py
```

Open the local Streamlit address:

http://localhost:8501

## Research Limitations

- Reference labels are derived from literature-based ranges.
- Independent biological validation has not been conducted.
- The same reference scenario informs rule construction and evaluation.
- The dataset covers a limited pH and TDS domain.
- TDS calibration equivalence requires further verification.
- Evaluation is exploratory because test results were inspected during development.
- The system is not intended for autonomous nutrient control.

## Technologies

Python, NumPy, Pandas, SciPy, Scikit-learn, Scikit-fuzzy,
Matplotlib, Seaborn, Plotly, Joblib, Jupyter Notebook,
and Streamlit.

## Selected Scientific References

- Zadeh (1965). Fuzzy Sets.
- Mamdani and Assilian (1975). An Experiment in Linguistic
  Synthesis with a Fuzzy Logic Controller.
- Bezdek (1981). Pattern Recognition with Fuzzy Objective
  Function Algorithms.
- Fawcett (2006). An Introduction to ROC Analysis.
- Moniruzzaman et al. (2026). Toward Sustainable Hydroponic
  Farming: An AI-Driven IoT Framework for Virtual pH
  Sensing and Sensor Lifespan Extension.

## Author

**Andiny Khaerany Suhartady**

Informatics - Diponegoro University

Soft Computing Individual Research Project, 2026.

---

Artificial Intelligence | Soft Computing | Fuzzy Logic |
Expert Systems | Smart Farming
