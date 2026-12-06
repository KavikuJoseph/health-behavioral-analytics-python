
# Personal Health and Behavioral Analytics Using Python

**Author: Kaviku Joseph alias Top G K**

Data Analytics | Statistical Modelling | Machine Learning

---

## Project Overview

An end-to-end Python data science project investigating associations between lifestyle behaviors, emotional well-being and personal health indicators.

The project demonstrates a complete analytical workflow, from raw data preprocessing to statistical modelling, machine learning evaluation and hyperparameter optimization.

## Project Highlights

| Metric | Value |
|---|---:|
| Original observations | 54 |
| Cleaned variables | 15 |
| Modelling observations | 53 |
| Python analysis scripts | 14 |
| Visualizations | 27 |
| Hyperparameter configurations | 80 |
| Cross-validation model fits during tuning | 400 |
| Best tuning F1-score | 69.05% |

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Statsmodels
- Scikit-learn

## Analytical Methodology

### Data Preparation

- Data importing and cleaning
- Missing value analysis
- Exploratory data analysis
- Descriptive statistics

### Statistical Analysis

- Pearson and Spearman correlation
- Hypothesis testing
- Bonferroni correction
- Simple and multiple linear regression
- Regression diagnostics
- Variance Inflation Factor
- One-way ANOVA
- Tukey post-hoc analysis
- Kruskal-Wallis test

### Machine Learning

- Logistic regression
- Decision tree classification
- Random forest classification
- Chronological train-test splitting
- Confusion matrix and ROC-AUC
- Time-series cross-validation
- Hyperparameter tuning using GridSearchCV

## Key Statistical Findings

| Analysis | Result |
|---|---:|
| Sleep vs irritation correlation | -0.6874 |
| Irritation vs mood correlation | -0.8134 |
| Sleep vs health score correlation | 0.7681 |
| Simple regression R-squared | 0.4725 |
| Multiple regression R-squared | 0.5200 |
| ANOVA F-statistic | 16.7033 |
| ANOVA eta squared | 0.4005 |
| In-sample logistic regression AUC | 0.859 |

Sleep duration exhibited a consistent negative association with recorded irritation duration.

## Correlation Analysis

![Correlation Heatmap](visualizations/correlation_heatmap.png)

## Linear Regression

![Regression Analysis](visualizations/regression_plot.png)

## Analysis of Variance

![ANOVA Results](visualizations/anova_group_means.png)

## Machine Learning Evaluation

### Initial Chronological Test Results

| Model | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|
| Baseline | 0.4545 | 0.0000 | 0.5000 |
| Logistic Regression | 0.5455 | 0.6154 | 0.6667 |
| Decision Tree | 0.5455 | 0.5455 | 0.6000 |
| Random Forest | 0.5455 | 0.6154 | 0.7333 |

### Hyperparameter Optimization

| Model | Initial CV F1 | Tuned CV F1 |
|---|---:|---:|
| Decision Tree | 0.6021 | 0.6905 |
| Logistic Regression | 0.6021 | 0.6656 |
| Random Forest | 0.5763 | 0.6378 |

![Hyperparameter Optimization](visualizations/tuning_comparison.png)

The decision tree achieved the highest model-selection F1-score after hyperparameter tuning.

## Feature Importance

![Random Forest Feature Importance](visualizations/feature_importance.png)

## Project Structure

    Health_Analytics_Portfolio/
    |-- data/
    |-- scripts/
    |-- visualizations/
    |-- reports/
    |-- requirements.txt
    |-- run_all.py
    |-- .gitignore
    |-- README.md

## Installation

Install the required Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

From the project root directory, execute:

```bash
python run_all.py
```

Individual analysis scripts can also be executed separately:

```bash
python scripts/statistics_analysis.py
python scripts/correlation_analysis.py
python scripts/regression_analysis.py
python scripts/machine_learning.py
```

## Project Testing and Quality Assurance

The entire analytical workflow was tested using an automated
Python execution script.

| Testing Metric | Result |
|---|---:|
| Total analysis scripts | 14 |
| Successfully executed | 14 |
| Failed scripts | 0 |
| Execution success rate | 100% |
| Dependency conflicts | None detected |

All scripts executed successfully in the development environment.

To execute the complete analytical workflow:

    python run_all.py

To verify dependency compatibility:

    python -m pip check

[View Automated Testing Report](reports/project_test_report.txt)


## Limitations

- The dataset contains observations from one individual.
- The sample size is relatively small.
- Daily observations may exhibit temporal dependence.
- Correlation does not establish causation.
- Tuned validation scores require independent validation.
- The models classify same-day observations rather than forecasting future health outcomes.
- The project is educational and not intended for clinical diagnosis.

## Data Privacy

This complete project contains original personal health records and is intended for restricted access.

## Author

**Kaviku Joseph alias Top G K**

Data Analyst and Software Engineer

Python | Excel | SPSS | Statistics | Machine Learning
