import streamlit as st
import numpy as np
from scipy.stats import ttest_1samp
from research_tools import format_p, numeric_notice


def show_hypothesis_testing(df):

    st.title("Hypothesis Testing")
    st.caption("Test whether a sample mean differs from a reference value.")

    if df is None or df.empty:
        st.info("Please load a dataset first.")
        return

    # Infinite values are not valid observations; mask them exactly as the other pages do.
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)

    if numeric.empty:
        st.warning("No numeric variables are available.")
        numeric_notice(df)
        return

    variable = st.selectbox(
        "Select a numeric variable",
        numeric.columns
    )

    data = numeric[variable].dropna()

    # No default reference: a default equal to the sample mean always yields p ≈ 1.
    reference_mean = st.number_input(
        "Hypothesized population mean",
        value=None,
        placeholder="Enter the reference mean",
        help="Enter the reference value from your research question before inspecting results."
    )

    alpha = st.selectbox(
        "Significance level",
        [0.01, 0.05, 0.10],
        index=1
    )

    numeric_notice(df)

    if len(data) < 2:
        st.warning("At least two valid observations are required.")
        return

    if reference_mean is None:
        st.info("Enter the hypothesized population mean to run the test.")
        return

    if st.button("Run t-test", type="primary"):

        statistic, p_value = ttest_1samp(
            data,
            popmean=float(reference_mean)
        )

        if not np.isfinite(statistic) or not np.isfinite(p_value):
            st.warning(
                "The test could not be estimated for these observations "
                "(for example, all values are identical)."
            )
            return

        st.subheader("Test Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("t-statistic", f"{statistic:.4f}")
        col2.metric("p-value", format_p(p_value))
        col3.metric("Observations", len(data))

        st.subheader("Hypotheses")

        st.write(
            f"**H₀:** The population mean of `{variable}` equals "
            f"{reference_mean:.2f}."
        )

        st.write(
            f"**H₁:** The population mean of `{variable}` is different "
            f"from {reference_mean:.2f}."
        )

        if p_value < alpha:
            st.error(
                f"Reject H₀ because p-value ({format_p(p_value)}) "
                f"is less than α ({alpha})."
            )

            st.info(
                f"There is sufficient evidence to conclude that the mean "
                f"of {variable} differs from {reference_mean:.2f}."
            )
        else:
            st.success(
                f"Fail to reject H₀ because p-value ({format_p(p_value)}) "
                f"is greater than or equal to α ({alpha})."
            )

            st.info(
                f"There is insufficient evidence to conclude that the mean "
                f"of {variable} differs from {reference_mean:.2f}."
            )
