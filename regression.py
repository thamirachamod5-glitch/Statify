import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.express as px
from research_tools import plotly_theme, numeric_notice


def show_regression(df):

    st.title("Regression Analysis")
    st.caption("Model relationships and make predictions.")

    if df is None or df.empty:
        st.info("Please load a dataset first.")
        return

    numeric = df.select_dtypes(include="number")

    if len(numeric.columns) < 2:
        st.warning("At least two numeric variables are required.")
        numeric_notice(df)
        return

    col1, col2 = st.columns(2)

    with col1:
        x = st.selectbox("Independent Variable (X)", numeric.columns)

    with col2:
        # No preselected response: an arbitrary default was easy to misread as the intended model.
        y = st.selectbox(
            "Dependent Variable (Y)",
            numeric.columns,
            index=None,
            placeholder="Choose the response variable"
        )

    numeric_notice(df)

    if y is None:
        st.info("Select a dependent variable to fit the model.")
        return

    if x == y:
        st.warning("Please select different variables.")
        return

    data = numeric[[x, y]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(data) < 3 or any(data.nunique() < 2):
        st.warning("Insufficient valid data or variation.")
        return

    X = sm.add_constant(data[x], has_constant="add")
    Y = data[y]

    model = sm.OLS(Y, X).fit()

    intercept = model.params.iloc[0]
    slope = model.params.iloc[1]

    st.subheader("Model Summary")

    m1, m2, m3 = st.columns(3)

    m1.metric("R²", f"{model.rsquared:.4f}")
    m2.metric("Slope", f"{slope:.4f}")
    m3.metric("p-value", f"{model.f_pvalue:.4g}")

    st.subheader("Regression Equation")

    st.latex(
        rf"\hat{{y}} = {intercept:.4f} {slope:+.4f}x"
    )

    # Regression graph
    fig = px.scatter(
        data,
        x=x,
        y=y,
        color_discrete_sequence=["#059669"]
    )

    x_line = np.linspace(
        data[x].min(), data[x].max(), 100
    )

    fig.add_scatter(
        x=x_line,
        y=intercept + slope * x_line,
        mode="lines",
        name="Regression Line",
        line=dict(color="#0D9488")
    )

    st.plotly_chart(plotly_theme(fig), use_container_width=True)

    # Coefficient table
    st.subheader("Regression Coefficients")

    ci = model.conf_int()

    coefficients = pd.DataFrame({
        "Coefficient": model.params,
        "Standard Error": model.bse,
        "t-value": model.tvalues,
        "p-value": model.pvalues,
        "CI Lower 95%": ci.iloc[:, 0],
        "CI Upper 95%": ci.iloc[:, 1]
    })

    st.dataframe(coefficients.round(4))

    # ANOVA table
    st.subheader("ANOVA Table")

    anova = pd.DataFrame({
        "Source": ["Regression", "Error", "Total"],
        "DF": [model.df_model, model.df_resid, len(data)-1],
        "SS": [model.ess, model.ssr, model.centered_tss],
        "MS": [model.mse_model, model.mse_resid, np.nan],
        "F": [model.fvalue, np.nan, np.nan],
        "p-value": [model.f_pvalue, np.nan, np.nan]
    })

    st.dataframe(
        anova.round(4),
        use_container_width=True
    )

    # Interpretation
    st.subheader("Interpretation")

    direction = "increases" if slope >= 0 else "decreases"

    st.info(
        f"For every one-unit increase in {x}, "
        f"the estimated mean {y} {direction} "
        f"by {abs(slope):.4f} units."
    )

    st.caption("Statistical inference depends on model assumptions.")

    # Prediction
    st.subheader("Prediction")

    value = st.number_input(
        f"Enter {x}",
        value=float(data[x].mean())
    )

    prediction = intercept + slope * value

    st.metric(
        f"Predicted Mean {y}",
        f"{prediction:.4f}"
    )

    if value < data[x].min() or value > data[x].max():
        st.warning("Prediction is outside the observed data range.")
