import streamlit as st


def apply_styles():
    st.markdown("""
    <style>

    .stApp {
        background:
            radial-gradient(
                circle at 10% 15%,
                #BCEFE2 0%,
                transparent 35%
            ),
            radial-gradient(
                circle at 90% 80%,
                #C9E8EF 0%,
                transparent 40%
            ),
            #F2F8F7;
        color: #15352F;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.38);
        backdrop-filter: blur(24px);
        border-right: 1px solid rgba(255, 255, 255, 0.85);
        box-shadow: 8px 0 30px rgba(13, 148, 136, 0.08);
    }

    h1, h2, h3 {
        color: #15352F !important;
        letter-spacing: -0.5px;
    }

    .stButton > button {
        background: linear-gradient(
            135deg, #10B981, #047857
        );
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 16px;
        padding: 10px 22px;
        box-shadow: 0 5px 18px rgba(4, 120, 87, 0.22);
        transition: all 0.25s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(4, 120, 87, 0.32);
        color: white;
    }

    .crystal-card {
        background: rgba(255, 255, 255, 0.48);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.85);
        border-radius: 24px;
        padding: 28px;
        box-shadow: 0 8px 30px rgba(21, 53, 47, 0.08);
    }
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.45);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 22px;
    padding: 24px;
    box-shadow: 0 6px 24px rgba(13, 148, 136, 0.10);
}

[data-testid="stPlotlyChart"] {
    background: rgba(255, 255, 255, 0.55);
    border-radius: 24px;
    padding: 12px;
}
[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, 0.35);
    color: #15352F;
    border: 1px solid rgba(255, 255, 255, 0.65);
    border-radius: 16px;
    min-height: 50px;
    box-shadow: none;
    justify-content: flex-start;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(16, 185, 129, 0.15);
    color: #047857;
}

[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #10B981, #047857);
    color: white;
    box-shadow: 0 4px 18px rgba(4, 120, 87, 0.25);
}
    </style>
    """, unsafe_allow_html=True)