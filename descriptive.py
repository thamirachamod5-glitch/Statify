import streamlit as st
import pandas as pd
import plotly.express as px


def show_descriptive(df):

    st.title("Descriptive Statistics")
    st.caption("Understand the characteristics of your data.")

    if df is None or df.empty:
        st.info("Please load a dataset from Data Studio.")
        return

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        st.warning("No numeric variables available.")
        return

    summary = pd.DataFrame({
        "Count": numeric_df.count(),
        "Mean": numeric_df.mean(),
        "Median": numeric_df.median(),
        "Std. Deviation": numeric_df.std(),
        "Variance": numeric_df.var(),
        "Minimum": numeric_df.min(),
        "Maximum": numeric_df.max(),
        "Range": numeric_df.max() - numeric_df.min(),
        "Missing": numeric_df.isna().sum()
    })

    st.subheader("Statistical Summary")
    st.dataframe(summary.round(4), use_container_width=True)

    st.subheader("Data Distribution")

    variable = st.selectbox(
        "Select a variable",
        numeric_df.columns
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df,
            x=variable,
            title="Histogram",
            color_discrete_sequence=["#059669"]
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df,
            y=variable,
            title="Box Plot",
            color_discrete_sequence=["#059669"]
        )

        st.plotly_chart(fig, use_container_width=True)