# 📩 Spam Detection System Using Machine Learning

## 🎯 Project Overview

The Spam Detection System is a Machine Learning project that identifies whether an SMS message is **Spam** or **Ham (Not Spam)**.

This project uses Natural Language Processing (NLP) and TF-IDF Vectorization to extract features from text messages. Four Machine Learning algorithms are trained and compared to identify the best-performing classifier.

## ✨ Key Features

- Single SMS Spam Detection
- Spam Probability Prediction
- Prediction History
- Machine Learning Algorithm Comparison
- Dataset Analysis Dashboard
- Confusion Matrix Visualization
- Bulk CSV Message Classification
- Advanced Model Evaluation
- Text Preprocessing Visualization
- Spam and Ham Word Clouds
- Professional Streamlit Interface

## 🤖 Machine Learning Algorithms

Four algorithms are used:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (SVM)
4. Random Forest

**Best Performing Model:** Random Forest

## 📊 Model Performance

| Metric | Random Forest |
|---|---:|
| Accuracy | 98.30% |
| Precision | 98.51% |
| Recall | 88.59% |
| F1 Score | 93.29% |
| ROC AUC | 0.9868 |
| Average Precision | 0.9724 |

*These results are from the project's test dataset.*

## 📂 Dataset Information

Dataset: SMS Spam Collection

- Total Messages: 5,574
- Spam Messages: 747
- Ham Messages: 4,827

## 🛠️ Technologies Used

**Programming**
- Python
- Pandas
- NumPy

**Machine Learning**
- Scikit-learn
- TF-IDF
- Natural Language Processing

**Visualization and Web Application**
- Streamlit
- Matplotlib
- Seaborn
- WordCloud

## 📁 Project Structure

```text
spam detection/
│
├── dataset/
│   ├── SMSSpamCollection
│   └── sms_spam_collection.csv
│
├── models/
│   ├── best_spam_model.joblib
│   ├── model_comparison.csv
│   ├── confusion_matrix.csv
│   └── test_data.csv
│
├── venv/
│
├── app.py
├── train_model.py
├── requirements.txt
├── run.bat
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd "spam detection"
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

For Windows users, the application can also be started by double-clicking `run.bat`.

## 📈 Advanced Evaluation

The project includes:

- Confusion Matrix
- ROC Curve
- ROC AUC Score
- Precision-Recall Curve
- Average Precision Score

## 🎓 Project Objective

The main objective is to develop an SMS Spam Detection System using Machine Learning and NLP techniques, compare multiple classification algorithms, and provide an interactive interface for message classification.

## 👨‍💻 Author

**Arnab Roy**

Machine Learning Project – SMS Spam Detection System