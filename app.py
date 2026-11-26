# Python
import pandas as pd
import streamlit as st
from src.data_loader import load_and_preprocess_data
from src.train import train_knn_model

# Page config
st.set_page_config(
    page_title="Data Classification Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Minimalist, Senior Engineer Aesthetic)
st.markdown(
    """
    <style>
    @import url('[link removed]');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1e293b;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
        max-width: 960px;
    }

    /* Headers */
    h1 {
        font-weight: 600;
        letter-spacing: -0.025em;
        color: #0f172a;
        font-size: 2.1rem;
        margin-bottom: 0.25rem;
    }
    h2, h3 {
        font-weight: 500;
        letter-spacing: -0.015em;
        color: #334155;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 1px solid #e2e8f0;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 600;
        color: #0f172a;
        margin-top: 0.25rem;
    }

    /* Target Result Box */
    .result-box {
        background-color: #f0f9ff;
        border: 1px solid #bae6fd;
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .result-title {
        font-size: 0.875rem;
        font-weight: 600;
        color: #0369a1;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .result-name {
        font-size: 2rem;
        font-weight: 600;
        color: #0c4a6e;
        margin-top: 0.25rem;
    }

    /* Monospace Text */
    .mono {
        font-family: 'JetBrains Mono', monospace;
    }

    /* Clean Buttons */
    div.stButton > button {
        background-color: #0f172a;
        color: #ffffff;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 1.2rem;
        font-weight: 500;
        font-size: 0.95rem;
        transition: background-color 0.15s ease;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #334155;
        color: #ffffff;
    }

    /* Hide Streamlit Default Components */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def init_model():
  X_train, X_test, y_train, y_test, scaler, target_names = (
      load_and_preprocess_data()
  )
  model, optimal_k = train_knn_model(X_train, y_train)
  return model, optimal_k, scaler, target_names


model, optimal_k, scaler, target_names = init_model()

# Header Section
st.title("Supervised Data Classification")
st.markdown(
    "<p style='color: #64748b; font-size: 1.05rem;'>Interactive prediction"
    " environment powered by K Nearest Neighbors model logic.</p>",
    unsafe_allow_html=True,
)
st.markdown("<hr style='border: none; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)

# Layout Setup
col1, col2 = st.columns([1.1, 1], gap="large")

with col1:
  st.subheader("Feature Measurements")
  st.markdown(
      "<p style='color: #64748b; font-size: 0.9rem;'>Adjust sample input parameters</p>",
      unsafe_allow_html=True,
  )

  sepal_length = st.slider(
      "Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1
  )
  sepal_width = st.slider(
      "Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1
  )
  petal_length = st.slider(
      "Petal Length (cm)", min_value=1.0, max_value=7.0, value=4.35, step=0.05
  )
  petal_width = st.slider(
      "Petal Width (cm)", min_value=0.1, max_value=2.5, value=1.3, step=0.05
  )

  run_prediction = st.button("Run Inference")

with col2:
  st.subheader("Classification Results")

  if run_prediction:
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=scaler.feature_names_in_,
    )
    scaled_data = pd.DataFrame(
        scaler.transform(input_data), columns=input_data.columns
    )
    prediction_idx = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0]
    predicted_class = target_names[prediction_idx].capitalize()

    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-title">Predicted Category</div>
            <div class="result-name">{predicted_class}</div>
        </div>
    """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        "<p style='font-weight: 500; color: #334155; margin-bottom: 0.5rem;'>Class Probabilities</p>",
        unsafe_allow_html=True,
    )

    for idx, name in enumerate(target_names):
      prob = probabilities[idx]
      st.markdown(
          f"""
            <div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem 0; border-bottom: 1px solid #f1f5f9;">
                <span style="color: #475569; font-size: 0.95rem;">{name.capitalize()}</span>
                <span class="mono" style="font-weight: 500; color: #0f172a;">{prob * 100:.1f}%</span>
            </div>
        """,
          unsafe_allow_html=True,
      )

    st.write("")
    st.markdown(
        f"""
            <div style="background-color: #f8fafc; border-radius: 6px; padding: 0.75rem 1rem; border: 1px solid #e2e8f0; margin-top: 1rem;">
                <span style="color: #64748b; font-size: 0.85rem;">Active Hyperparameter: </span>
                <span class="mono" style="color: #0f172a; font-size: 0.85rem; font-weight: 500;">K = {optimal_k} Neighbors</span>
            </div>
        """,
        unsafe_allow_html=True,
    )
  else:
    st.info("Adjust the measurements, then click Run Inference.")
