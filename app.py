import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

st.set_page_config(page_title="DBSCAN Clustering App", layout="wide")

st.title("🔍 DBSCAN Clustering using CSV File")

# ----------------------------
# File upload
# ----------------------------
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Load data
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Original Dataset")
    st.dataframe(df.head())

    # Drop missing values
    df = df.dropna()

    # Select numeric columns
    df_numeric = df.select_dtypes(include=["int64", "float64"])

    if df_numeric.shape[1] < 2:
        st.error("❌ Dataset must contain at least 2 numeric columns for DBSCAN")
    else:
        st.subheader("🔢 Numeric Data Used for Clustering")
        st.dataframe(df_numeric.head())

        # ----------------------------
        # Sidebar controls
        # ----------------------------
        st.sidebar.header("⚙️ DBSCAN Parameters")

        eps = st.sidebar.slider(
            "Epsilon (eps)",
            min_value=0.1,
            max_value=5.0,
            value=1.5,
            step=0.1
        )

        min_samples = st.sidebar.slider(
            "Minimum Samples",
            min_value=2,
            max_value=20,
            value=5
        )

        # ----------------------------
        # Scaling
        # ----------------------------
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_numeric)

        # ----------------------------
        # DBSCAN Model
        # ----------------------------
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(scaled_data)

        df["Cluster"] = clusters

        # ----------------------------
        # Results
        # ----------------------------
        st.subheader("📌 Cluster Distribution")
        st.write(df["Cluster"].value_counts())

        st.subheader("📋 Data with Cluster Labels")
        st.dataframe(df.head())

        # ----------------------------
        # Visualization
        # ----------------------------
        st.subheader("📈 DBSCAN Cluster Visualization")

        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(
            scaled_data[:, 0],
            scaled_data[:, 1],
            c=clusters,
            cmap="rainbow",
            s=25
        )

        ax.set_xlabel(df_numeric.columns[0])
        ax.set_ylabel(df_numeric.columns[1])
        ax.set_title("DBSCAN Clustering Result")

        st.pyplot(fig)

else:
    st.info("👆 Please upload a CSV file to start clustering")
