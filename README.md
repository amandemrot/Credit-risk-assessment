\# Credit Risk Assessment \& Growth Strategy Dashboard



\## 📌 Project Objective

This end-to-end project develops a reproducible data engineering, machine learning, and business intelligence pipeline to assess customer credit risk, predict loan defaults, and optimize portfolio management for an enterprise lending institution. 



By predicting default probability at the individual borrower level, this system calculates expected capital losses, identifies vulnerable portfolio concentrations, and maps key risk drivers for executive stakeholders.



\---



\## 🛠️ Tech Stack \& Architecture

\*   \*\*Data Pipeline \& Engineering:\*\* Python (Pandas, NumPy, Scikit-Learn)

\*   \*\*Machine Learning Models:\*\* Logistic Regression, Random Forest Classifier

\*   \*\*Business Intelligence \& Analytics:\*\* Power BI Desktop (DAX, Star Schema Modeling, AI Visuals)

\*   \*\*Version Control:\*\* Git, GitHub



\---



\## 📂 Repository Structure

```text

credit-risk-assessment/

├── Data/

│   ├── raw/                 # Raw credit bureau CSV

│   └── processed/           # Preprocessed dataset containing model prediction probabilities

├── Notebooks/               # Step-by-step Exploratory Data Analysis

│   └── 01\_exploratory\_data\_analysis.ipynb

├── Scripts/                 # Production pipeline scripts

│   └── export\_data.py       

├── Dashboard/               # Power BI project file

│   └── Credit\_Risk\_Growth\_Dashboard.pbix

├── .gitignore               # Excludes virtual environments (env/) and caches

└── README.md                # Project documentation and summary

