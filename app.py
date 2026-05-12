import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from src.feature_engineering import create_features
from src.train_models import train_models

st.set_page_config(
    page_title="Electricity Theft Detection",
    layout="wide"
)

st.title("⚡ Electricity Theft Detection Dashboard")
st.write("Machine Learning based theft detection using SGCC electricity consumption dataset")

DATA_PATH = "data/sgcc_data.csv"
LABEL_PATH = "data/labels.csv"
RANDOM_STATE = 42

@st.cache_data
def load_dataset():
    data = pd.read_csv(DATA_PATH)
    labels = pd.read_csv(LABEL_PATH)
    return data, labels

@st.cache_resource
def load_ml_model():
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    pca = joblib.load("models/pca.pkl")
    return model, scaler, pca

data, labels = load_dataset()
model, scaler, pca = load_ml_model()

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dataset Overview", "Model Results", "Prediction Dashboard"]
)

if page == "Dataset Overview":

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Users", data.shape[0])
    col2.metric("Total Features", data.shape[1])
    col3.metric("Total Labels", labels.shape[0])

    st.subheader("Sample Dataset")
    st.dataframe(data.head())

    st.subheader("Class Distribution")

    label_counts = labels["label"].value_counts()

    fig, ax = plt.subplots()
    ax.pie(
        label_counts,
        labels=["Normal", "Theft"],
        autopct="%1.1f%%"
    )
    ax.set_title("Normal vs Theft Users")
    st.pyplot(fig)

elif page == "Model Results":

    st.header("Model Evaluation Results")

    results = pd.read_csv("outputs/model_results.csv")

    st.subheader("Performance Table")
    st.dataframe(results)

    metric = st.selectbox(
        "Select Metric",
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    )

    st.subheader(f"{metric} Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(results["Model"], results[metric])
    ax.set_xlabel("Models")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs Models")
    plt.xticks(rotation=45)
    st.pyplot(fig)

elif page == "Prediction Dashboard":

    st.header("Electricity Theft Prediction")

    st.write("Upload a new dataset or generate a sample dataset, then train and predict to view execution output and model performance.")

    def run_training_and_prediction(input_data, target):
        features = create_features(input_data)
        model_results = train_models(features, target)

        trained_model = joblib.load("models/best_model.pkl")
        trained_scaler = joblib.load("models/scaler.pkl")
        trained_pca = joblib.load("models/pca.pkl")

        scaled_data = trained_scaler.transform(features)
        pca_data = trained_pca.transform(scaled_data)
        predictions = trained_model.predict(pca_data)

        output = input_data.copy().reset_index(drop=True)
        output["Actual"] = pd.Series(target).reset_index(drop=True)
        output["Prediction"] = predictions
        output["Prediction_Label"] = output["Prediction"].map({
            0: "Normal User",
            1: "Electricity Theft"
        })

        theft_count = int((predictions == 1).sum())
        normal_count = int((predictions == 0).sum())

        col1, col2, col3 = st.columns(3)
        col1.metric("Users Checked", len(output))
        col2.metric("Normal Users (Pred)", normal_count)
        col3.metric("Theft Cases (Pred)", theft_count)

        st.subheader("Training Results")
        st.dataframe(model_results)

        st.subheader("Prediction Results")
        st.dataframe(output[["Actual", "Prediction", "Prediction_Label"]].head(100))

        st.subheader("Prediction Distribution")
        pred_counts = output["Prediction_Label"].value_counts()
        fig, ax = plt.subplots()
        ax.bar(pred_counts.index, pred_counts.values)
        ax.set_xlabel("User Type")
        ax.set_ylabel("Count")
        ax.set_title("Normal vs Theft Prediction")
        st.pyplot(fig)

        st.success("Training and prediction completed.")

    st.subheader("Option 1: Generate Sample Dataset")
    sample_size = st.slider(
        "Sample dataset size",
        min_value=100,
        max_value=5000,
        value=500,
        step=100
    )
    if st.button("Generate Sample Dataset And Execute", type="secondary"):
        sample_idx = data.sample(n=sample_size, random_state=RANDOM_STATE).index
        sample_data = data.loc[sample_idx].reset_index(drop=True)
        sample_labels = labels.loc[sample_idx, "label"].reset_index(drop=True)

        st.write("Sample dataset preview:")
        sample_preview = sample_data.copy()
        sample_preview["label"] = sample_labels
        st.dataframe(sample_preview.head(10))

        try:
            run_training_and_prediction(sample_data, sample_labels)
        except Exception as exc:
            st.error(f"Error during sample execution: {exc}")

    st.divider()
    st.subheader("Option 2: Upload Your Dataset")

    uploaded_data_file = st.file_uploader(
        "Upload dataset CSV (consumption data)",
        type=["csv"],
        key="prediction_data_file"
    )
    uploaded_label_file = st.file_uploader(
        "Optional: Upload labels CSV if labels are not in dataset",
        type=["csv"],
        key="prediction_label_file"
    )

    if uploaded_data_file is not None:
        uploaded_data = pd.read_csv(uploaded_data_file)
        st.subheader("Uploaded Dataset Preview")
        st.dataframe(uploaded_data.head())

        target = None
        if "label" in uploaded_data.columns:
            target = uploaded_data["label"]
        elif "FLAG" in uploaded_data.columns:
            target = uploaded_data["FLAG"]
        elif uploaded_label_file is not None:
            label_df = pd.read_csv(uploaded_label_file)
            if "label" in label_df.columns:
                target = label_df["label"]
            elif "FLAG" in label_df.columns:
                target = label_df["FLAG"]
            else:
                target = label_df.iloc[:, 0]

        if target is None:
            st.warning("Please provide labels in the dataset (`label`/`FLAG`) or upload a labels CSV.")
        elif len(target) != len(uploaded_data):
            st.error("Label count does not match number of rows in uploaded dataset.")
        else:
            if st.button("Train On Uploaded Dataset And Predict", type="primary"):
                try:
                    run_training_and_prediction(uploaded_data, target)
                except Exception as exc:
                    st.error(f"Error during training/prediction: {exc}")
