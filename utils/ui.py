import pandas as pd
import plotly.express as px
import streamlit as st


def inject_theme() -> None:
    light = st.session_state.get("light_mode", False)
    bg = "#f8fafc" if light else "#0F172A"
    text = "#0f172a" if light else "#E2E8F0"
    card = "rgba(255,255,255,0.72)" if light else "rgba(15,23,42,0.72)"
    border = "rgba(109,40,217,0.25)" if light else "rgba(139,92,246,0.35)"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                radial-gradient(circle at top left, rgba(6, 182, 212, 0.22), transparent 32rem),
                linear-gradient(135deg, {bg}, #111827 62%, #020617);
            color: {text};
        }}
        [data-testid="stSidebar"] {{
            background: rgba(2, 6, 23, 0.86);
            border-right: 1px solid rgba(139, 92, 246, 0.25);
        }}
        .hero {{
            min-height: 360px;
            display: flex;
            align-items: center;
            padding: 4rem 3rem;
            border: 1px solid {border};
            border-radius: 8px;
            background:
                linear-gradient(90deg, rgba(15,23,42,0.72), rgba(15,23,42,0.2)),
                url("https://images.unsplash.com/photo-1456324504439-367cee3b3c32?auto=format&fit=crop&w=1600&q=80");
            background-size: cover;
            background-position: center;
            box-shadow: 0 24px 70px rgba(2, 6, 23, 0.42);
        }}
        .hero h1 {{
            max-width: 840px;
            margin: 0.35rem 0 0.75rem 0;
            color: #F8FAFC;
            font-size: 3.7rem;
            line-height: 1.03;
            letter-spacing: 0;
        }}
        .hero p {{
            max-width: 680px;
            color: #CBD5E1;
            font-size: 1.08rem;
        }}
        .eyebrow {{
            color: #67E8F9;
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.78rem;
        }}
        .glass, .metric, .workflow, .empty-state {{
            background: {card};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 1rem;
            backdrop-filter: blur(18px);
            box-shadow: 0 12px 38px rgba(2, 6, 23, 0.24);
        }}
        .metric strong {{
            display: block;
            color: #06B6D4;
            font-size: 1.75rem;
            line-height: 1.15;
        }}
        .metric span, .metric small {{
            display: block;
        }}
        .metric small {{
            color: #94A3B8;
            margin-top: 0.35rem;
        }}
        .workflow {{
            min-height: 104px;
            text-align: center;
        }}
        .workflow b {{
            display: inline-grid;
            place-items: center;
            width: 34px;
            height: 34px;
            border-radius: 999px;
            background: linear-gradient(135deg, #6D28D9, #06B6D4);
            color: white;
        }}
        .workflow span {{
            display: block;
            margin-top: 0.7rem;
            font-weight: 700;
        }}
        .empty-state {{
            min-height: 180px;
            display: grid;
            place-items: center;
            color: #94A3B8;
            border-style: dashed;
        }}
        h2, h3 {{
            letter-spacing: 0;
        }}
        @media (max-width: 760px) {{
            .hero {{
                min-height: 310px;
                padding: 2.2rem 1.2rem;
            }}
            .hero h1 {{
                font-size: 2.2rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    st.caption(subtitle)


def metric_card(title: str, value: str, caption: str) -> None:
    st.markdown(
        f"<div class='metric'><span>{title}</span><strong>{value}</strong><small>{caption}</small></div>",
        unsafe_allow_html=True,
    )


def probability_chart(top_predictions: list[tuple[str, float]]) -> None:
    df = pd.DataFrame(top_predictions, columns=["Class", "Probability"])
    fig = px.bar(
        df,
        x="Class",
        y="Probability",
        text=df["Probability"].map(lambda value: f"{value:.1%}"),
        color="Probability",
        color_continuous_scale=["#6D28D9", "#8B5CF6", "#06B6D4"],
    )
    fig.update_layout(template="plotly_dark", height=320, yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
