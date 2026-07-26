# 🤖 Machine Learning Model Comparison

A Streamlit web application that compares the performance of multiple Machine Learning classification models on any CSV dataset. The application automatically preprocesses the data, trains different models, evaluates them, and displays the results through interactive visualizations.

---

## 🚀 Features

- Upload any CSV dataset
- Dataset preview
- Missing value detection
- Missing value handling
  - Do Nothing
  - Drop Missing Values
  - Fill Mean/Mode
- Automatic categorical data encoding
- Train multiple Machine Learning models
- Model performance comparison
- Leaderboard based on Accuracy
- Performance metrics
  - Accuracy
  - Precision
  - Recall
  - F1 Score
- Confusion Matrix visualization
- Accuracy comparison chart
- Download results as CSV

---

## 🛠 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

---

## 📂 Project Structure

```
Model_Comparison_Project/
│
├── app.py
├── Churn_Modelling.csv
├── requirements.txt
├── README.md
```

---

## 📊 Machine Learning Models

The application compares the following models:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier

---

## 📈 Evaluation Metrics

The application evaluates every model using:

- Accuracy
- Precision
- Recall
- F1 Score

The best-performing model is selected automatically based on Accuracy.

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/muskangupta79859-lab/ML-Model-Comparison-Project.git
```

Move into the project directory

```bash
cd Model_Comparison_Project
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 📷 Application Workflow

1. Upload a CSV dataset.
2. Preview the dataset.
3. Handle missing values.
4. Select the target column.
5. Train all machine learning models.
6. Compare model performance.
7. View the leaderboard.
8. Visualize the confusion matrix.
9. Download evaluation results.

---

## 📌 Example Dataset

The project has been tested on the **Churn_Modelling.csv** dataset for customer churn prediction.

Target Column:

```
Exited
```


---

## 📄 Requirements

```
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
```

---

## 🎯 Future Improvements

- ROC Curve
- Precision-Recall Curve
- Feature Importance
- Hyperparameter Tuning
- Cross Validation
- Model Download (.pkl)
- SHAP Explainability
- LightGBM
- CatBoost
- Support for Regression Models

---

## 👩‍💻 Author

**Muskan Gupta**

B.Tech CSE (Artificial Intelligence)

Data Science | Machine Learning | Python

---

## ⭐ If you found this project useful

Please consider giving this repository a ⭐ on GitHub.