
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "secom_streamlit_bundle.joblib"

SAMPLE_PATH = BASE_DIR / "sample_input.csv"

st.set_page_config(
    page_title="SECOM Quality Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #F7F9FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.metric-card {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E6EAF0;
}

.small-caption {
    color: #718096;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Deployment model file was not found."
        )

    bundle = joblib.load(MODEL_PATH)

    required_keys = [
        "feature_columns",
        "imputer",
        "model",
        "threshold",
        "test_metrics",
        "feature_importance"
    ]

    for key in required_keys:
        if key not in bundle:
            raise ValueError(
                f"Model bundle is missing: {key}"
            )

    return bundle


try:

    bundle = load_model()

except Exception as error:

    st.error(
        f"Unable to load the prediction model: {error}"
    )

    st.stop()


required_features = [
    str(feature)
    for feature in bundle["feature_columns"]
]

model = bundle["model"]
imputer = bundle["imputer"]

threshold = float(bundle["threshold"])

metrics = bundle["test_metrics"]


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.title("🏭 SECOM")

    st.caption("Semiconductor Quality Intelligence")

    st.divider()

    page = st.radio(
        "NAVIGATION",

        [
            "Overview",
            "Quality Prediction",
            "Model Performance",
            "Feature Importance"
        ]
    )

    st.divider()

    st.caption("PREDICTIVE MODEL")

    st.success("Random Forest")

    st.caption(
        f"Classification threshold: {threshold:.2f}"
    )

    st.divider()

    st.caption(
        "Academic predictive analytics prototype"
    )


# --------------------------------------------------
# 5. HEADER
# --------------------------------------------------

st.title("Semiconductor Manufacturing")
st.subheader("Quality Prediction & Intelligence")

st.markdown(
    """
    An intelligent predictive analytics system that
    analyses semiconductor manufacturing measurements
    to estimate the probability of quality failure.
    """
)

st.divider()


# --------------------------------------------------
# 6. OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "The SECOM predictive analytics system uses "
        "historical manufacturing measurements to "
        "estimate whether a manufacturing instance "
        "is likely to PASS or FAIL."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Observations",
            "1,567"
        )

    with col2:

        st.metric(
            "Original Features",
            "590"
        )

    with col3:

        st.metric(
            "Model Features",
            "450"
        )

    with col4:

        st.metric(
            "Prediction Model",
            "Random Forest"
        )

    st.divider()

    st.subheader("Final Model Performance")

    metric_columns = st.columns(4)

    displayed_metrics = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1-Score", "F1-Score")
    ]

    for column, (label, key) in zip(
        metric_columns,
        displayed_metrics
    ):

        with column:

            value = metrics.get(key, 0)

            st.metric(
                label,
                f"{value * 100:.2f}%"
            )

    col5, col6 = st.columns(2)

    with col5:

        st.metric(
            "ROC-AUC",
            f"{metrics['ROC-AUC']:.4f}"
        )

    with col6:

        st.metric(
            "Average Precision",
            f"{metrics['Average Precision'] * 100:.2f}%"
        )

    st.divider()

    st.subheader("System Workflow")

    st.markdown(
        """
        1. Manufacturing measurement data is uploaded.
        2. The required measurement features are extracted.
        3. Missing values are processed using the fitted median imputer.
        4. Random Forest generates failure probabilities.
        5. The selected classification threshold determines PASS or FAIL.
        6. Prediction results are displayed and can be downloaded.
        """
    )

    st.info(
        "The system is an academic predictive screening "
        "prototype developed using the UCI SECOM dataset."
    )


# --------------------------------------------------
# 7. QUALITY PREDICTION PAGE
# --------------------------------------------------

elif page == "Quality Prediction":

    st.header("Manufacturing Quality Prediction")

    st.write(
        "Upload a CSV containing the original 590 "
        "manufacturing measurement columns."
    )

    st.caption(
        "The model automatically selects its required "
        "450 features and processes missing values."
    )

    # Download sample CSV

    if SAMPLE_PATH.exists():

        with open(SAMPLE_PATH, "rb") as sample_file:

            st.download_button(
                label="Download Sample Manufacturing CSV",
                data=sample_file.read(),
                file_name="secom_sample_input.csv",
                mime="text/csv"
            )

    uploaded_file = st.file_uploader(
        "Upload Manufacturing Data",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            raw_data = pd.read_csv(uploaded_file)

            raw_data.columns = [
                str(column).replace("\ufeff", "").strip()
                for column in raw_data.columns
            ]

            if raw_data.columns.duplicated().any():

                st.error(
                    "The uploaded CSV contains duplicate column names."
                )

                st.stop()

            missing_features = [
                feature
                for feature in required_features
                if feature not in raw_data.columns
            ]

            if missing_features:

                st.error(
                    f"{len(missing_features)} required "
                    "measurement columns are missing."
                )

                st.write(
                    "Missing columns:",
                    missing_features[:20]
                )

                st.stop()

            if len(raw_data) == 0:

                st.error("The uploaded CSV is empty.")

                st.stop()

            if not all(
                feature in raw_data.columns
                for feature in required_features
            ):

                st.error("Invalid input dataset.")

                st.stop()

            # Extract the required model features

            X = raw_data[
                required_features
            ].apply(
                pd.to_numeric,
                errors="coerce"
            )

            if np.isinf(
                X.to_numpy(dtype=float)
            ).any():

                st.error(
                    "The uploaded data contains infinite values. "
                    "Please correct the CSV."
                )

                st.stop()

            # Warn about unusual missingness

            row_missingness = X.isna().mean(axis=1)

            high_missing_rows = (
                row_missingness > 0.50
            ).sum()

            if high_missing_rows > 0:

                st.warning(
                    f"{high_missing_rows} rows have more than "
                    "50% missing values among the selected "
                    "450 features. Predictions for these rows "
                    "may be unreliable."
                )

            # Apply saved training-data imputer

            X_imputed = imputer.transform(
                X.to_numpy(dtype=float)
            )

            # Generate failure probabilities

            failure_probabilities = (
                model.predict_proba(X_imputed)[:, 1]
            )

            # Apply saved classification threshold

            predictions = (
                failure_probabilities >= threshold
            ).astype(int)

            # Create result table

            results = pd.DataFrame({

                "Instance": np.arange(
                    1,
                    len(raw_data) + 1
                ),

                "Predicted_Quality": np.where(
                    predictions == 1,
                    "FAIL",
                    "PASS"
                ),

                "Failure_Probability_Percent": np.round(
                    failure_probabilities * 100,
                    2
                ),

                "Review_Flag": np.where(
                    predictions == 1,
                    "Further inspection recommended",
                    "No failure flag"
                )

            })

            st.success(
                "Manufacturing predictions generated successfully!"
            )

            # Prediction summary

            total = len(results)

            failed = int(
                (predictions == 1).sum()
            )

            passed = total - failed

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Total Instances",
                    total
                )

            with col2:

                st.metric(
                    "Predicted PASS",
                    passed
                )

            with col3:

                st.metric(
                    "Predicted FAIL",
                    failed
                )

            st.divider()

            st.subheader("Prediction Results")

            st.dataframe(
                results,
                width="stretch",
                hide_index=True
            )

            # Download results

            csv_data = results.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="Download Prediction Results",
                data=csv_data,
                file_name="secom_prediction_results.csv",
                mime="text/csv"
            )

            st.divider()

            st.subheader("Prediction Distribution")

            distribution = pd.DataFrame({

                "Outcome": ["PASS", "FAIL"],

                "Instances": [passed, failed]

            })

            st.bar_chart(
                distribution.set_index("Outcome")
            )

            st.caption(
                "Failure probability is a model-generated score. "
                "Predictions are based on the selected 0.08 "
                "classification threshold."
            )

        except Exception as error:

            st.error(
                f"Unable to process the uploaded file: {error}"
            )


# --------------------------------------------------
# 8. MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Model Evaluation")

    st.write(
        "The following metrics represent the final "
        "evaluation on the held-out test dataset."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Accuracy",
            f"{metrics['Accuracy'] * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Precision",
            f"{metrics['Precision'] * 100:.2f}%"
        )

    with col3:

        st.metric(
            "Recall",
            f"{metrics['Recall'] * 100:.2f}%"
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        st.metric(
            "F1-Score",
            f"{metrics['F1-Score'] * 100:.2f}%"
        )

    with col5:

        st.metric(
            "Balanced Accuracy",
            f"{metrics['Balanced Accuracy'] * 100:.2f}%"
        )

    with col6:

        st.metric(
            "ROC-AUC",
            f"{metrics['ROC-AUC']:.4f}"
        )

    st.divider()

    st.subheader("Confusion Matrix")

    confusion_matrix_data = pd.DataFrame(

        [
            [205, 88],
            [4, 17]
        ],

        index=[
            "Actual PASS",
            "Actual FAIL"
        ],

        columns=[
            "Predicted PASS",
            "Predicted FAIL"
        ]

    )

    st.dataframe(
        confusion_matrix_data,
        width="stretch"
    )

    st.caption(
        "The confusion matrix is based on the final "
        "314-observation test evaluation."
    )

    st.divider()

    st.subheader("Initial Model Comparison")

    comparison = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Random Forest",
            "XGBoost"
        ],

        "Accuracy (%)": [
            84.92,
            93.38,
            92.02
        ],

        "Precision (%)": [
            14.67,
            0.00,
            22.58
        ],

        "Recall (%)": [
            26.51,
            0.00,
            8.43
        ],

        "ROC-AUC": [
            0.6130,
            0.7196,
            0.6893
        ],

        "Average Precision": [
            0.1192,
            0.1765,
            0.1552
        ]

    })

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "These are initial cross-validation results at "
        "the 0.50 classification threshold. They are "
        "not the final threshold-adjusted test results."
    )

    st.warning(
        "The final model has high failure recall but "
        "low precision. A FAIL prediction should be "
        "treated as an inspection flag, not an automatic "
        "manufacturing rejection."
    )


# --------------------------------------------------
# 9. FEATURE IMPORTANCE PAGE
# --------------------------------------------------

elif page == "Feature Importance":

    st.header("Manufacturing Feature Importance")

    st.write(
        "The following measurements received the highest "
        "impurity-based importance scores in the trained "
        "Random Forest model."
    )

    importance_data = pd.DataFrame(
        bundle["feature_importance"]
    )

    importance_data = (
        importance_data
        .sort_values(
            "Importance_Score",
            ascending=False
        )
        .head(20)
        .copy()
    )

    importance_data["Feature_Index"] = (
        importance_data["Feature_Index"].astype(str)
    )

    importance_data = importance_data.rename(

        columns={
            "Feature_Index": "Measurement Feature",
            "Importance_Score": "Importance Score"
        }

    )

    st.subheader("Top 20 Important Features")

    st.bar_chart(
        importance_data.set_index(
            "Measurement Feature"
        )["Importance Score"],
        horizontal=True
    )

    st.subheader("Feature Importance Table")

    st.dataframe(
        importance_data,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Feature importance represents how the model "
        "uses each measurement. It does not establish "
        "causation. The original SECOM measurement "
        "features are anonymised."
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SECOM Semiconductor Quality Prediction System | "
    "Machine Learning-Based Academic Project"
)

st.caption(
    "Developed using the UCI SECOM dataset, "
    "Python, Scikit-learn and Streamlit."
)
