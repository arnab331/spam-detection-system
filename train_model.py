
import os
import pandas as pd
import joblib

import io
import zipfile
import urllib.request

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. CREATE REQUIRED DIRECTORIES
# =====================================

os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)




# =====================================
# 2. DOWNLOAD DATASET DIRECTLY
# =====================================

print("\nDownloading SMS Spam Dataset...")

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

with urllib.request.urlopen(url, timeout=60) as response:
    zip_data = response.read()

with zipfile.ZipFile(io.BytesIO(zip_data)) as archive:

    dataset_file = next(
        name for name in archive.namelist()
        if name.split("/")[-1] == "SMSSpamCollection"
    )

    raw_data = archive.read(dataset_file)

with open("dataset/SMSSpamCollection", "wb") as file:
    file.write(raw_data)

# Read dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8",
    quoting=3
)

# Clean data
df = df.dropna()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df["message"] = df["message"].astype(str)

df = df[df["label"].isin(["ham", "spam"])]

messages = df["message"]
labels = df["label"]

# Save cleaned dataset
df.to_csv("dataset/sms_spam_collection.csv", index=False)

print("\nDataset downloaded successfully!")
print("Total messages:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())


# =====================================
# 3. SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# Save test data for Advanced Model Evaluation
test_df = pd.DataFrame({
    "message": X_test,
    "label": y_test
})

test_df.to_csv("models/test_data.csv", index=False)

print("Test data saved successfully!")

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# 4. DEFINE MULTIPLE ML ALGORITHMS
# =====================================

algorithms = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

# =====================================
# 5. TRAIN AND EVALUATE MODELS
# =====================================

for name, algorithm in algorithms.items():

    print("\nTraining:", name)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=10000,
                sublinear_tf=True
            )
        ),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="spam", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label="spam", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label="spam", zero_division=0
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

# =====================================
# 6. COMPARE ALL MODELS
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

# =====================================
# 7. SAVE BEST MODEL
# =====================================

best_name = results_df.iloc[0]["Algorithm"]

best_model = trained_models[best_name]

joblib.dump(
    best_model,
    "models/best_spam_model.joblib"
)

# =====================================
# 8. GENERATE CONFUSION MATRIX
# =====================================

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["ham", "spam"]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Ham", "Actual Spam"],
    columns=["Predicted Ham", "Predicted Spam"]
)

cm_df.to_csv("models/confusion_matrix.csv")

print("\nConfusion Matrix:")
print(cm_df)

print("\nConfusion Matrix saved successfully!")


print("\n================================")
print("BEST MODEL:", best_name)
print("================================")

print("\nBest model saved successfully!")

print("\nProject training completed!")
