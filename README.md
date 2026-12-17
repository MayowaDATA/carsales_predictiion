# 🚗 End-to-End Used Car Price Prediction & MLOps Pipeline

An end-to-end machine learning web app that predicts the resale price of a used car from its specs, usage and mechanical features. The project covers exploratory data analysis (EDA), a preprocessing pipeline, tuned regression models, a Flask backend and a CI/CD cloud deployment on AWS.

🔗 **Live app:** [carsalespricedemo-env-1.eba-uswsmwsk.eu-north-1.elasticbeanstalk.com](http://carsalespricedemo-env-1.eba-uswsmwsk.eu-north-1.elasticbeanstalk.com/)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-Elastic_Beanstalk_·_S3_·_CodePipeline-FF9900?style=flat-square&logo=amazonwebservices&logoColor=white)

---

## 📌 Project Overview

- **Problem:** Estimate the resale price of a used car from its categorical and numeric attributes.
- **Dataset:** 15,411 used-car listings from CarDekho with 13 attributes.
- **Best model:** Random Forest Regressor, reaching an **R² of 0.942 (94.2%)** on the test set after tuning with `RandomizedSearchCV`.
- **Cloud:** Hosted on AWS Elastic Beanstalk, deployed automatically through AWS CodePipeline, with model files stored in AWS S3.
- **Web app:** Flask on Gunicorn. The model files are downloaded from S3 on the first prediction and kept in memory after that.

---

## 📸 Demo

### Web app

| Home page | Prediction form | Prediction result |
| :---: | :---: | :---: |
| ![Home page](images/home.png) | ![Prediction form](images/predict.png) | ![Prediction result](images/result.png) |

### AWS deployment

| CI/CD with AWS CodePipeline | Live app on AWS Elastic Beanstalk |
| :---: | :---: |
| ![AWS CodePipeline run](images/codepipeline.png) | ![App deployed on Elastic Beanstalk](images/aws_deployed_app.png) |

---

## 🏗️ System Architecture & CI/CD Pipeline

```text
  +--------------------+         git push          +--------------------+
  |  GitHub repository | ------------------------> |  AWS CodePipeline  |
  |  (source control)  |                           |  (automated CI/CD) |
  +--------------------+                           +---------+----------+
                                                             |
                                                             v deploy
+-------------------------+   load model on demand   +----------------------+
|     AWS S3 bucket       | -----------------------> | AWS Elastic Beanstalk|
| (carsalespredict .pkl)  |                          | (Python / Gunicorn)  |
+-------------------------+                          +----------------------+
```

| Layer | Service |
| :--- | :--- |
| Version control | GitHub |
| CI/CD | AWS CodePipeline |
| Hosting | AWS Elastic Beanstalk (Amazon Linux 2023, Python 3.11) |
| Model storage | AWS S3 (eu-north-1, Stockholm) |
| Web server | Flask + Gunicorn |

---

## 📊 Workflow & Methodology

```text
Data ingestion (CSV)
        │
        ▼
Data cleaning (null checks, dropping car_name and brand)
        │
        ▼
Preprocessing (ColumnTransformer: OneHotEncoder + OrdinalEncoder + StandardScaler)
        │
        ▼
Model comparison (Linear, Ridge, Lasso, KNN, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost)
        │
        ▼
Hyperparameter tuning (RandomizedSearchCV on Random Forest and XGBoost)
        │
        ▼
Model files saved to AWS S3, loaded into memory on first use
        │
        ▼
Flask app deployed to AWS Elastic Beanstalk through AWS CodePipeline
```

---

## 📈 Model Performance (test set)

| Model | MAE | RMSE | R² |
| :--- | ---: | ---: | ---: |
| **Random Forest (tuned)** | **97,520.42** | **208,883.45** | **0.9420** |
| Random Forest (baseline) | 101,477.97 | 222,135.62 | 0.9345 |
| Gradient Boosting | 126,393.96 | 255,516.71 | 0.9133 |
| K-Neighbors Regressor | 110,757.94 | 285,107.61 | 0.8920 |
| XGBoost (tuned) | 103,961.90 | 300,625.37 | 0.8799 |
| Decision Tree | 124,793.46 | 302,471.48 | 0.8785 |
| Linear / Ridge / Lasso | 279,557.36 | 502,533.89 | 0.6645 |

MAE and RMSE are in Indian rupees, the currency of the CarDekho listings.

---

## 🛠️ Tech Stack

- **Machine learning & data:** scikit-learn, pandas, NumPy, XGBoost
- **Web:** Flask, Jinja2, HTML5, CSS3
- **Cloud & MLOps:** AWS Elastic Beanstalk, AWS S3, AWS CodePipeline, Boto3, Gunicorn, Git

---

## 📂 Project Structure

```text
├── .ebextensions/
│   └── python.config          # Elastic Beanstalk WSGI configuration
├── EDA/
│   ├── cardekho_imputated.csv # Cleaned training dataset
│   └── Xgboost Regression.ipynb
├── images/
│   ├── aws_deployed_app.png   # Live app on Elastic Beanstalk
│   ├── codepipeline.png       # Successful CodePipeline run
│   ├── home.png               # Home page
│   ├── predict.png            # Prediction form
│   └── result.png             # Prediction result
├── templates/
│   ├── index.html             # Home page
│   └── home.html              # Prediction form and result
├── application.py             # Flask app with S3 model loading
├── download_model.py          # Script to download the model files from S3
├── requirements.txt           # Packages for the deployed app
├── requirements-notebook.txt  # Packages for running the EDA notebook
├── .gitignore
└── README.md
```

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
python download_model.py   # needs AWS credentials with read access to the S3 bucket
python application.py      # opens on http://localhost:5000
```

To run the notebook in `EDA/`, install `requirements-notebook.txt` as well.
