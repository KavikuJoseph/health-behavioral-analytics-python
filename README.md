

\# Personal Health and Behavioral Analytics Using Python



\## Project Overview



An end-to-end data science project investigating relationships

between lifestyle behaviors, emotional well-being and personal

health indicators using statistical analysis and machine learning.



\## Dataset



\- Original observations: 54

\- Original variables: 18

\- Cleaned variables: 15

\- Observations used in predictive modelling: 53

\- Data type: Longitudinal personal health records

\- Data collection period: October-November 2026



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Matplotlib

\- Seaborn

\- SciPy

\- Statsmodels

\- Scikit-learn



\## Analytical Methodology



1\. Data cleaning and preprocessing

2\. Exploratory data analysis

3\. Descriptive statistics

4\. Advanced data visualization

5\. Pearson and Spearman correlation

6\. Hypothesis testing

7\. Bonferroni correction

8\. Simple linear regression

9\. Multiple linear regression

10\. Regression diagnostics and VIF

11\. ANOVA and Tukey post-hoc analysis

12\. Kruskal-Wallis test

13\. Logistic regression

14\. Decision tree classification

15\. Random forest classification

16\. Chronological train-test splitting

17\. Time-series cross-validation

18\. Hyperparameter tuning using GridSearchCV



\## Key Statistical Findings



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



Sleep duration demonstrated a consistent negative association

with irritation duration across several analytical methods.



\## Correlation Analysis



!\[Correlation Heatmap](visualizations/correlation\_heatmap.png)



\## Regression Analysis



!\[Regression Analysis](visualizations/regression\_plot.png)



\## Analysis of Variance



!\[ANOVA](visualizations/anova\_group\_means.png)



\## Machine Learning Performance



| Model | Initial CV F1 | Tuned CV F1 |

|---|---:|---:|

| Decision Tree | 0.6021 | 0.6905 |

| Logistic Regression | 0.6021 | 0.6656 |

| Random Forest | 0.5763 | 0.6378 |



A total of 80 hyperparameter configurations were evaluated

through 400 cross-validation model fits.



The decision tree achieved the highest tuning F1-score.



\## Hyperparameter Optimization



!\[Model Optimization](visualizations/tuning\_comparison.png)



\## Project Structure



&#x20;   Health\_Analytics\_Portfolio/

&#x20;   ├── data/

&#x20;   ├── scripts/

&#x20;   ├── visualizations/

&#x20;   ├── reports/

&#x20;   ├── requirements.txt

&#x20;   └── README.md



\## Installation



Install the required dependencies:



&#x20;   python -m pip install -r requirements.txt



\## Running the Analysis



Execute the scripts from the project root directory.



&#x20;   python scripts/statistics\_analysis.py

&#x20;   python scripts/correlation\_analysis.py

&#x20;   python scripts/regression\_analysis.py

&#x20;   python scripts/anova\_analysis.py

&#x20;   python scripts/machine\_learning.py

&#x20;   python scripts/cross\_validation.py

&#x20;   python scripts/hyperparameter\_tuning.py



\## Limitations



\- Small dataset from a single individual.

\- Observations may exhibit temporal dependence.

\- Correlation does not establish causation.

\- Optimized validation scores require independent validation.

\- This project is educational, not a clinical prediction system.



\## Data Privacy



The project contains original personal health records.

Repository access should be restricted to authorized individuals.



\## Author



Data Analyst | Python | Excel | SPSS |

Statistical Modelling | Machine Learning



