
import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)
from sklearn.preprocessing import LabelEncoder
import re

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Spam Detection System",
    page_icon="📩",
    layout="wide"
)

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Spam Detection System",
    page_icon="📩",
    layout="wide"
)

# =====================================
# 2. PROFESSIONAL DARK THEME
# =====================================

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #f1f5f9;
    }

    h1, h2, h3 {
        color: #60a5fa !important;
        font-weight: 700;
    }

    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    [data-testid="stSidebar"] * {
        color: #e6edf3;
    }

    [data-testid="stMetric"] {
        background-color: #1c2431;
        border: 1px solid #303f52;
        padding: 18px;
        border-radius: 12px;
    }

    .stButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }
    
    /* Sidebar Navigation */
    [data-testid="stSidebar"] h1 {
        color: #60a5fa !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background-color: #1c2431;
        padding: 10px 12px;
        border-radius: 8px;
        margin-bottom: 6px;
        border: 1px solid #303f52;
        transition: 0.2s;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background-color: #26364d;
        border-color: #3b82f6;
    }
    
</style>
""", unsafe_allow_html=True)

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

MODEL_PATH = "models/best_spam_model.joblib"
RESULT_PATH = "models/model_comparison.csv"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

results = None

if os.path.exists(RESULT_PATH):
    results = pd.read_csv(RESULT_PATH)


# =====================================
# 3. PROFESSIONAL DASHBOARD HEADER
# =====================================

st.markdown("""
<div style="
    background: linear-gradient(135deg, #1e3a8a, #172554);
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #3b82f6;
    margin-bottom: 25px;
">
    <h1 style="color: white !important; margin: 0;">
        📩 Spam Detection System
    </h1>

    <p style="color: #bfdbfe; margin-top: 8px; font-size: 17px;">
        Machine Learning Based SMS and Email Spam Classification
    </p>

    <p style="color: #93c5fd; margin-bottom: 0; font-size: 13px;">
        Powered by Python | NLP | Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# =====================================
# 4. SIDEBAR
# =====================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Navigation",
    [
    "Spam Detection",
    "Model Performance",
    "Dataset Analysis",
    "Confusion Matrix",
    "Bulk Message Detection",
    "Advanced Model Evaluation",
    "Text Preprocessing Visualization",
    "Word Cloud",
    "About Project"
]
)


# =====================================
# 5. SPAM DETECTION PAGE
# =====================================

if page == "Spam Detection":

    st.header("Message Classification")

    message = st.text_area(
        "Enter your SMS or Email message:",
        placeholder="Type your message here...",
        height=180
    )

    if st.button("Check Message", type="primary"):

        if not message.strip():

            st.warning("Please enter a message first.")

        else:

            prediction = model.predict([message])[0]

            st.divider()

            # SPAM PREDICTION RESULT
            if prediction == "spam":

                st.error("🚨 SPAM MESSAGE DETECTED")

                st.markdown("""
                <div style="
                    background-color: #3b1111;
                    padding: 20px;
                    border-radius: 12px;
                    border: 1px solid #ef4444;
                ">
                    <h3 style="color: #f87171;">
                        ⚠️ Spam Message
                    </h3>
                    <p style="color: white;">
                        This message is classified as Spam.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.success("✅ NOT SPAM")

                st.markdown("""
                <div style="
                    background-color: #123524;
                    padding: 20px;
                    border-radius: 12px;
                    border: 1px solid #22c55e;
                ">
                    <h3 style="color: #4ade80;">
                        ✅ Normal Message
                    </h3>
                    <p style="color: white;">
                        This message is classified as Ham.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # SPAM PROBABILITY
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba([message])[0]

                spam_index = list(model.classes_).index("spam")

                spam_probability = probabilities[spam_index]

                
                st.subheader("📊 Spam Probability")

                probability_percent = spam_probability * 100

                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, #172554, #1e3a8a);
                    padding: 22px;
                    border-radius: 15px;
                    border: 1px solid #3b82f6;
                    margin: 15px 0;
                ">
                    <h2 style="color: #93c5fd; margin: 0;">
                        {probability_percent:.2f}%
                    </h2>
                    <p style="color: white; margin-top: 8px;">
                        Probability that this message is Spam
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.progress(float(spam_probability))


            else:

                st.info("This model does not provide probability estimates.")

            # PREDICTION HISTORY
            if "history" not in st.session_state:
                st.session_state.history = []

            st.session_state.history.append({
                "Message": message,
                "Prediction": prediction.upper()
            })

    # DISPLAY PREDICTION HISTORY
    st.divider()

   
    st.subheader("📋 Prediction History")

    if "history" not in st.session_state:
        st.session_state.history = []

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        # Dashboard Metrics
        total_predictions = len(history_df)

        spam_count = (
            history_df["Prediction"] == "SPAM"
        ).sum()

        ham_count = (
            history_df["Prediction"] == "HAM"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", total_predictions)
        col2.metric("🚨 Spam Detected", int(spam_count))
        col3.metric("✅ Ham Detected", int(ham_count))

        st.divider()
        
                # Prediction Distribution Pie Chart

        st.subheader("📊 Spam vs Ham Distribution")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            [spam_count, ham_count],
            labels=["Spam", "Ham"],
            autopct="%1.1f%%",
            startangle=90,
            explode=(0.05, 0),
            shadow=True
        )

        ax.set_title("Prediction Distribution")

        st.pyplot(fig)

        plt.close(fig)

        # History Table
        st.subheader("Message History")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Clear History Button
        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info("No prediction history available.")



# =====================================
# MODEL PERFORMANCE PAGE
# =====================================

elif page == "Model Performance":

    st.header("Model Performance Dashboard")


    if results is not None:

        st.subheader("Algorithm Comparison")
        st.dataframe(results, use_container_width=True)

        st.subheader("Performance Chart")

        
        # Professional Model Comparison Chart

        chart_data = results.set_index("Algorithm")[
            ["Accuracy", "Precision", "Recall", "F1 Score"]
        ] * 100

        fig, ax = plt.subplots(figsize=(11, 5))

        chart_data.plot(
            kind="bar",
            ax=ax,
            width=0.8
        )

        ax.set_title("Machine Learning Algorithm Comparison")
        ax.set_xlabel("Algorithms")
        ax.set_ylabel("Performance (%)")
        ax.set_ylim(0, 105)

        ax.legend(
            title="Performance Metrics",
            loc="upper right"
        )

        ax.grid(axis="y", linestyle="--", alpha=0.3)

        plt.xticks(rotation=0)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)


        best_model = results.sort_values(
            "F1 Score", ascending=False
        ).iloc[0]

        st.success(f"Best Model: {best_model['Algorithm']}")

        
        # Best Model Performance Metrics

        st.subheader("🏆 Best Model Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Model Accuracy",
            f"{best_model['Accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "F1 Score",
            f"{best_model['F1 Score'] * 100:.2f}%"
        )

        col3.metric(
            "Precision",
            f"{best_model['Precision'] * 100:.2f}%"
        )

        col4.metric(
            "Recall",
            f"{best_model['Recall'] * 100:.2f}%"
        )

    else:
        st.warning("Model comparison data not found.")


    


# =====================================
# CONFUSION MATRIX PAGE
# =====================================

elif page == "Confusion Matrix":

    st.header("📊 Confusion Matrix")

    cm_df = pd.read_csv(
        "models/confusion_matrix.csv",
        index_col=0
    )

    st.subheader("Random Forest Model Evaluation")
    st.dataframe(cm_df, width="stretch")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(cm_df.values, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Predicted Ham", "Predicted Spam"])
    ax.set_yticklabels(["Actual Ham", "Actual Spam"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                str(cm_df.iloc[i, j]),
                ha="center",
                va="center",
                fontsize=16
            )

    ax.set_title("Confusion Matrix Heatmap")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Results")

    st.write("True Negative (TN): 964")
    st.write("False Positive (FP): 2")
    st.write("False Negative (FN): 17")
    st.write("True Positive (TP): 132")


# =====================================
# DATASET ANALYSIS PAGE
# =====================================

elif page == "Dataset Analysis":

    st.header("📊 Dataset Analysis Dashboard")

    df = pd.read_csv("dataset/sms_spam_collection.csv")
    
    
    # Advanced Dashboard Metrics

    total_messages = len(df)

    total_spam = (df["label"] == "spam").sum()

    total_ham = (df["label"] == "ham").sum()

    model_accuracy = 98.30

    st.subheader("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Messages", total_messages)

    col2.metric("🚨 Spam Messages", int(total_spam))

    col3.metric("✅ Ham Messages", int(total_ham))

    col4.metric("🎯 Model Accuracy", f"{model_accuracy}%")

    st.divider()


    

    st.divider()

    st.subheader("Message Distribution")

    counts = df["label"].value_counts()

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Pie Chart")

        fig = counts.plot(
            kind="pie",
            autopct="%1.1f%%",
            ylabel=""
        ).figure

        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.write("### Bar Chart")
        st.bar_chart(counts)

    st.divider()

    st.subheader("Dataset Sample")
    st.dataframe(df.head(10), width="stretch")


# =====================================
# WORD CLOUD PAGE
# =====================================

elif page == "Word Cloud":

    st.header("☁️ Word Cloud Analysis")

    df = pd.read_csv("dataset/sms_spam_collection.csv")

    spam_text = " ".join(
        df[df["label"] == "spam"]["message"].astype(str)
    )

    ham_text = " ".join(
        df[df["label"] == "ham"]["message"].astype(str)
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🚨 Spam Messages Word Cloud")

        spam_wc = WordCloud(
            width=800,
            height=400,
            background_color="white",
            colormap="Reds",
            max_words=100
        ).generate(spam_text)

        fig1, ax1 = plt.subplots(figsize=(8, 4))
        ax1.imshow(spam_wc, interpolation="bilinear")
        ax1.axis("off")

        st.pyplot(fig1)
        plt.close(fig1)

    with col2:

        st.subheader("✅ Normal Messages Word Cloud")

        ham_wc = WordCloud(
            width=800,
            height=400,
            background_color="white",
            colormap="Blues",
            max_words=100
        ).generate(ham_text)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.imshow(ham_wc, interpolation="bilinear")
        ax2.axis("off")

        st.pyplot(fig2)
        plt.close(fig2)



# =====================================
# BULK MESSAGE DETECTION PAGE
# =====================================

elif page == "Bulk Message Detection":

    st.header("📩 Bulk Message Detection")

    st.write(
        "Upload a CSV file to classify multiple messages at once."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty or len(uploaded_df.columns) == 0:

                st.warning("The uploaded CSV file is empty.")

            else:

                st.success("CSV file uploaded successfully!")

                st.subheader("Uploaded Data")

                st.dataframe(
                    uploaded_df,
                    use_container_width=True
                )

                # Select Message Column
                message_column = st.selectbox(
                    "Select Message Column",
                    uploaded_df.columns
                )

                # Classify Messages
                if st.button("🚀 Classify Messages"):

                    result_df = uploaded_df.copy()

                    messages = (
                        result_df[message_column]
                        .fillna("")
                        .astype(str)
                    )

                    valid_mask = messages.str.strip().ne("")

                    result_df["Prediction"] = "EMPTY MESSAGE"

                    valid_messages = messages[valid_mask]

                    if len(valid_messages) > 0:

                        predictions = model.predict(valid_messages)

                        result_df.loc[
                            valid_mask, "Prediction"
                        ] = [
                            "SPAM" if p == "spam" else "NOT SPAM"
                            for p in predictions
                        ]

                    # Count Results
                    spam_count = (
                        result_df["Prediction"] == "SPAM"
                    ).sum()

                    ham_count = (
                        result_df["Prediction"] == "NOT SPAM"
                    ).sum()

                    skipped_count = (
                        result_df["Prediction"] == "EMPTY MESSAGE"
                    ).sum()

                    total_count = len(result_df)

                    st.divider()

                    st.subheader("📊 Classification Summary")

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total Messages", total_count)

                    col2.metric("🚨 Spam", int(spam_count))

                    col3.metric("✅ Not Spam", int(ham_count))

                    col4.metric("⏭️ Skipped", int(skipped_count))

                    # Classification Results
                    st.divider()

                    st.subheader("📋 Classification Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    # Download Report
                    csv_data = result_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        label="📥 Download Prediction Report",
                        data=csv_data,
                        file_name="spam_detection_report.csv",
                        mime="text/csv"
                    )

                    st.success("Message classification completed!")

        except pd.errors.EmptyDataError:

            st.error("The uploaded CSV file contains no data.")

        except (pd.errors.ParserError, UnicodeDecodeError):

            st.error("Invalid CSV format. Please upload a valid CSV file.")



 # ADVANCED MODEL EVALUATION PAGE

elif page == "Advanced Model Evaluation":

    st.header("📈 Advanced Model Evaluation")

    test_df = pd.read_csv("models/test_data.csv")

    X_test = test_df["message"].fillna("").astype(str)
    y_test = test_df["label"].astype(str)

    # Convert labels into binary values
    y_true = (y_test == "spam").astype(int)

    # Get spam probabilities
    spam_index = list(model.classes_).index("spam")
    y_scores = model.predict_proba(X_test)[:, spam_index]

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc_score = roc_auc_score(y_true, y_scores)

    st.subheader("ROC Curve")

    st.metric("ROC AUC Score", f"{auc_score:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(fpr, tpr, label=f"Random Forest (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)
    
    
    # Precision-Recall Curve

    precision, recall, pr_thresholds = precision_recall_curve(
        y_true, y_scores
    )

    ap_score = average_precision_score(y_true, y_scores)

    st.subheader("Precision-Recall Curve")

    st.metric("Average Precision Score", f"{ap_score:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        recall,
        precision,
        label=f"Random Forest (AP = {ap_score:.4f})"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)
    
    
# TEXT PREPROCESSING VISUALIZATION PAGE

elif page == "Text Preprocessing Visualization":

    st.header("🔍 Text Preprocessing Visualization")

    st.write("Understand how raw text is processed before machine learning.")

    user_text = st.text_area(
        "Enter a message",
        placeholder="Example: Congratulations! You have won a free prize today."
    )

    if st.button("Process Text"):

        if user_text.strip():

            # Step 1: Lowercase and clean text
            cleaned_text = re.sub(r'[^a-zA-Z\s]', '', user_text.lower())

            # Step 2: Tokenization
            tokens = cleaned_text.split()

            st.subheader("1. Tokenization")
            st.write("Original words separated into tokens:")
            st.write(tokens)

            # Step 3: Stopword Removal
            stopwords = {
                "is", "am", "are", "the", "a", "an",
                "and", "or", "in", "on", "at", "to",
                "for", "of", "with", "you", "your",
                "i", "he", "she", "it", "we", "they",
                "this", "that", "was", "were", "be",
                "have", "has", "had"
            }

            filtered_tokens = [
                word for word in tokens if word not in stopwords
            ]

            st.subheader("2. Stopword Removal")
            st.write("Words after removing common stopwords:")
            st.write(filtered_tokens)

            # Step 4: Simple Stemming Demonstration
            def simple_stem(word):
                suffixes = ["ing", "ed", "ly", "es", "s"]

                for suffix in suffixes:
                    if word.endswith(suffix) and len(word) > len(suffix) + 2:
                        return word[:-len(suffix)]

                return word

            stemmed_tokens = [
                simple_stem(word) for word in filtered_tokens
            ]

            st.subheader("3. Stemming")
            st.write("Words after simple suffix removal:")
            st.write(stemmed_tokens)

            st.success("Text preprocessing completed!")

        else:
            st.warning("Please enter a message first.")
                            
            
    


# =====================================
# 7. ABOUT PROJECT PAGE
# =====================================

elif page == "About Project":

    st.header("📩 About Spam Detection System")

    st.markdown("""
    ### 🎯 Project Overview

    The **Spam Detection System** is a Machine Learning
    project that identifies whether an SMS message is
    Spam or Ham (Not Spam).

    It uses Natural Language Processing (NLP) and
    TF-IDF Vectorization to convert text messages
    into numerical features for classification.

    Four Machine Learning algorithms are trained and
    compared to select the best-performing model.
    """)

    st.divider()

    st.subheader("⚙️ Project Workflow")

    st.markdown("""
    1. **Dataset Collection** – SMS Spam Collection dataset.
    2. **Data Preprocessing** – Cleaning and preparing text.
    3. **Feature Extraction** – TF-IDF Vectorization.
    4. **Model Training** – Training four ML algorithms.
    5. **Model Evaluation** – Comparing Accuracy, Precision,
       Recall and F1 Score.
    6. **Prediction** – Classifying new SMS messages.
    """)

    st.divider()

    st.subheader("🤖 Machine Learning Algorithms")

    algorithms = pd.DataFrame({
        "Algorithm": [
            "Multinomial Naive Bayes",
            "Logistic Regression",
            "Support Vector Machine",
            "Random Forest"
        ],
        "Purpose": [
            "Probabilistic text classification",
            "Binary classification",
            "Finding an optimal decision boundary",
            "Ensemble-based classification"
        ]
    })

    st.dataframe(algorithms, use_container_width=True)

    st.divider()

    st.subheader("🛠️ Technologies Used")

    col1, col2, col3 = st.columns(3)

    col1.markdown("""
    **Programming**
    - Python
    - Pandas
    - NumPy
    """)

    col2.markdown("""
    **Machine Learning**
    - Scikit-learn
    - TF-IDF
    - NLP
    """)

    col3.markdown("""
    **Visualization & App**
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

    st.divider()

    st.subheader("✨ Key Features")

    st.markdown("""
    - Single SMS spam detection
    - Spam probability display
    - Prediction history
    - Multiple model comparison
    - Dataset analysis dashboard
    - Confusion matrix visualization
    - Bulk CSV message classification
    - Advanced model evaluation
    """)

    st.divider()

    # Best Performing Model - Only About Project Page

    st.subheader("🏆 Best Performing Model")

    col1, col2 = st.columns(2)

    col1.metric("Best Model", "Random Forest")
    col2.metric("Test Accuracy", "98.30%")

    st.info(
        "Random Forest achieved the highest F1 Score "
        "among the four evaluated algorithms."
    )

    st.divider()

    st.caption(
        "Spam Detection System | Machine Learning Project"
    )



# =====================================
# 8. FOOTER
# =====================================

st.divider()

st.caption(
    "Spam Detection ML Project | Developed using Python"
)
