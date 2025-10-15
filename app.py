import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix, classification_report
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🩺", layout="wide")

# Load the model
@st.cache_resource
def load_model():
    with open('best_model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

# Load dataset info
@st.cache_data
def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return data, df

data, df = load_data()
feature_names = data.feature_names
target_names = data.target_names

# Sidebar for navigation
st.sidebar.title("🩺 Breast Cancer Predictor")
page = st.sidebar.radio("Navigate", ["Single Prediction", "Batch Prediction", "Model Insights", "About"])

def single_prediction():
    st.title("🔍 Single Tumor Prediction")
    st.markdown("Enter the tumor characteristics below to get a prediction.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Feature Inputs")
        inputs = {}
        # Group features for better organization
        feature_groups = {
            "Size & Shape": ['mean radius', 'mean perimeter', 'mean area', 'radius error', 'perimeter error', 'area error'],
            "Texture": ['mean texture', 'texture error'],
            "Smoothness": ['mean smoothness', 'smoothness error'],
            "Compactness": ['mean compactness', 'compactness error'],
            "Concavity": ['mean concavity', 'concavity error', 'mean concave points', 'concave points error'],
            "Symmetry": ['mean symmetry', 'symmetry error'],
            "Fractal Dimension": ['mean fractal dimension', 'fractal dimension error'],
            "Worst Values": ['worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness',
                           'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension']
        }

        for group, features in feature_groups.items():
            with st.expander(f"📏 {group}"):
                for feature in features:
                    if feature in feature_names:
                        min_val = float(df[feature].min())
                        max_val = float(df[feature].max())
                        mean_val = float(df[feature].mean())
                        inputs[feature] = st.slider(
                            f"{feature}",
                            min_value=min_val,
                            max_value=max_val,
                            value=mean_val,
                            step=(max_val - min_val) / 100,
                            format="%.4f"
                        )

    with col2:
        st.subheader("🎯 Prediction Results")

        if st.button("🔮 Predict", type="primary", use_container_width=True):
            input_array = np.array([inputs[feat] for feat in feature_names]).reshape(1, -1)

            prediction = model.predict(input_array)[0]
            prediction_proba = model.predict_proba(input_array)[0]

            # Display results
            if prediction == 0:
                st.error("⚠️ **Prediction: Malignant**")
                st.markdown("This tumor is predicted to be **malignant**. Please consult with a medical professional for further evaluation.")
            else:
                st.success("✅ **Prediction: Benign**")
                st.markdown("This tumor is predicted to be **benign**. Regular monitoring is still recommended.")

            # Probability bars
            st.subheader("📈 Prediction Probabilities")
            prob_df = pd.DataFrame({
                'Class': target_names,
                'Probability': prediction_proba
            })

            fig = px.bar(prob_df, x='Class', y='Probability', color='Class',
                        color_discrete_map={'malignant': 'red', 'benign': 'green'})
            fig.update_layout(title="Prediction Confidence", xaxis_title="", yaxis_title="Probability")
            st.plotly_chart(fig, use_container_width=True)

            # Feature importance for this prediction
            st.subheader("🔍 Feature Contributions")
            # For tree-based models, we can show feature importances
            if hasattr(model, 'feature_importances_'):
                feature_imp = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': model.feature_importances_,
                    'Value': input_array[0]
                }).sort_values('Importance', ascending=False).head(10)

                fig = px.bar(feature_imp, x='Importance', y='Feature', orientation='h',
                            title="Top 10 Feature Importances")
                st.plotly_chart(fig, use_container_width=True)

def batch_prediction():
    st.title("📊 Batch Prediction")
    st.markdown("Upload a CSV file with tumor features for batch prediction.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        # Check if required columns are present
        missing_cols = [col for col in feature_names if col not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            st.success("File uploaded successfully!")

            # Make predictions
            X_batch = batch_df[feature_names].values
            predictions = model.predict(X_batch)
            probabilities = model.predict_proba(X_batch)

            # Add results to dataframe
            batch_df['Prediction'] = [target_names[pred] for pred in predictions]
            batch_df['Malignant_Probability'] = probabilities[:, 0]
            batch_df['Benign_Probability'] = probabilities[:, 1]

            st.subheader("📋 Prediction Results")
            st.dataframe(batch_df)

            # Summary statistics
            st.subheader("📈 Summary Statistics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Samples", len(batch_df))
            with col2:
                malignant_count = (predictions == 0).sum()
                st.metric("Predicted Malignant", malignant_count)
            with col3:
                benign_count = (predictions == 1).sum()
                st.metric("Predicted Benign", benign_count)

            # Download results
            csv = batch_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="breast_cancer_predictions.csv",
                mime="text/csv"
            )

def model_insights():
    st.title("📊 Model Insights")

    # Dataset overview
    st.subheader("📋 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", len(feature_names))
    with col3:
        st.metric("Classes", len(target_names))

    # Class distribution
    st.subheader("🎯 Class Distribution")
    class_counts = df['target'].value_counts()
    fig = px.pie(values=class_counts.values, names=[target_names[i] for i in class_counts.index],
                title="Class Distribution", color_discrete_sequence=['red', 'green'])
    st.plotly_chart(fig, use_container_width=True)

    # Feature distributions
    st.subheader("📈 Feature Distributions")
    selected_feature = st.selectbox("Select a feature to visualize", feature_names)
    fig = px.histogram(df, x=selected_feature, color=df['target'].map({0: 'Malignant', 1: 'Benign'}),
                      title=f"Distribution of {selected_feature}",
                      color_discrete_map={'Malignant': 'red', 'Benign': 'green'})
    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.subheader("🔗 Feature Correlations")
    corr = df.drop('target', axis=1).corr()
    fig = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlation Matrix")
    st.plotly_chart(fig, use_container_width=True)

    # Model performance (if we have test data)
    st.subheader("🏆 Model Performance")
    # Since we don't have test labels here, we'll show general model info
    st.write(f"**Model Type:** {type(model).__name__}")
    if hasattr(model, 'feature_importances_'):
        st.write("**Top 5 Important Features:**")
        top_features = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(5)
        st.dataframe(top_features)

def about():
    st.title("ℹ️ About This App")
    st.markdown("""
    ## 🩺 Breast Cancer Prediction App

    This application uses machine learning to predict whether a breast tumor is malignant or benign based on various cellular characteristics.

    ### 📊 Dataset
    - **Source:** scikit-learn's Breast Cancer Wisconsin dataset
    - **Samples:** 569
    - **Features:** 30 (computed from digitized images)
    - **Classes:** Malignant (212), Benign (357)

    ### 🤖 Model
    - **Algorithm:** Gradient Boosting Classifier
    - **Training:** Cross-validated on the full dataset
    - **Accuracy:** ~96%

    ### ⚠️ Important Disclaimer
    This tool is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical decisions.

    ### 🛠️ Technologies Used
    - Streamlit for the web interface
    - scikit-learn for machine learning
    - Plotly for visualizations
    - Pandas & NumPy for data handling
    """)

# Main app logic
if page == "Single Prediction":
    single_prediction()
elif page == "Batch Prediction":
    batch_prediction()
elif page == "Model Insights":
    model_insights()
elif page == "About":
    about()

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Built with ❤️ using Streamlit")
