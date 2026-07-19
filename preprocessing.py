import streamlit as st
import pandas as pd
import joblib
import base64

st.set_page_config(page_title="Car Market Intelligence", layout="wide")

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800;900&display=swap');
* { font-family: 'Poppins', sans-serif; }

/* Overall app background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #f5f5f5;
}

/* Remove Streamlit's default page padding so the hero image goes edge-to-edge */
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* Remove Streamlit's default bottom margin around markdown blocks */
div.element-container {
    margin-bottom: 0 !important;
}

/* Hide default Streamlit menu/footer clutter */
#MainMenu, footer, header {visibility: hidden;}

/* Titles */
h1 {
    font-weight: 800 !important;
    background: linear-gradient(90deg, #ff8a00, #e52e71);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Card-style containers (for metrics) */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

/* Buttons */
div.stButton > button {
    background: linear-gradient(90deg, #ff8a00, #e52e71);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 24px;
    font-weight: 600;
    font-size: 15px;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    width: 100%;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(229, 46, 113, 0.4);
    color: white;
}

/* Select boxes / number inputs */
div[data-baseweb="select"] > div, input {
    background-color: rgba(255,255,255,0.07) !important;
    border-radius: 10px !important;
    color: white !important;
}

/* Dataframe styling */
div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* Style Streamlit's native bordered container as a card */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 20px !important;
    box-shadow: 0 8px 30px rgba(0,0,0,0.3);
}
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 30px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------- HELPER: encode local image for CSS background ----------
def get_base64_image(path):
    with open(path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

car_banner_b64 = get_base64_image("car_banner.jpg")

# ---------- LOAD MODEL & DATA ----------
model = joblib.load("valuation_model.pkl")
scaler = joblib.load("cluster_scaler.pkl")
kmeans = joblib.load("kmeans_model.pkl")
segment_names = joblib.load("segment_names.pkl")
df = pd.read_csv("cars_final.csv")

if 'page' not in st.session_state:
    st.session_state.page = 'home'

# ---------- PAGE: HOME ----------
if st.session_state.page == 'home':
    st.markdown(f"""
    <div style='
        background-image: linear-gradient(rgba(15,12,41,0.55), rgba(15,12,41,0.85)), url("data:image/jpeg;base64,{car_banner_b64}");
        background-size: cover;
        background-position: center;
        height: 90vh;
        width: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 20px;
        box-sizing: border-box;
        margin-bottom: 0;
    '>
        <h1 style='font-size:56px; margin-bottom:0;'>
            <span style='font-weight:900;'>AI CAR</span>
            <span style='font-weight:400; -webkit-text-fill-color:#ffffff; background:none;'>Valuation</span>
            <br>
            <span style='font-weight:900;'>& Market</span>
            <span style='font-weight:400; -webkit-text-fill-color:#ffffff; background:none;'>Intelligence</span>
        </h1>
        <p style='font-size:18px; opacity:0.9; max-width:500px; margin-bottom:30px;'>
            Get an instant fair-price estimate and see where your car stands in the market.
        </p>
        <a href="?page=form" style='
            background: linear-gradient(90deg, #ff8a00, #e52e71);
            color: white;
            text-decoration: none;
            padding: 14px 36px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 16px;
        '>Get Started ➜</a>
    </div>
    """, unsafe_allow_html=True)

    if st.query_params.get("page") == "form":
        st.session_state.page = "form"
        st.query_params.clear()
        st.rerun()

# ---------- PAGE: FORM ----------
elif st.session_state.page == 'form':
    st.write("")
    st.write("")
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        with st.container(border=True):
            st.title("Enter Car Details")

            brand = st.selectbox("Brand", sorted(df['brand'].unique()))
            year = st.number_input("Year", min_value=1992, max_value=2020, value=2015)
            km_driven = st.number_input("Km Driven", min_value=0, value=40000)
            fuel = st.selectbox("Fuel", sorted(df['fuel'].unique()))
            seller_type = st.selectbox("Seller Type", sorted(df['seller_type'].unique()))
            transmission = st.selectbox("Transmission", sorted(df['transmission'].unique()))
            owner = st.selectbox("Owner", sorted(df['owner'].unique()))

            col1, col2 = st.columns(2)
            with col1:
                if st.button("⬅ Back"):
                    st.session_state.page = 'home'
                    st.rerun()
            with col2:
                if st.button("Predict Price ➜"):
                    car_age = 2020 - year
                    input_df = pd.DataFrame([{
                        'km_driven': km_driven,
                        'fuel': fuel,
                        'seller_type': seller_type,
                        'transmission': transmission,
                        'owner': owner,
                        'brand': brand,
                        'car_age': car_age
                    }])
                    predicted_price = model.predict(input_df)[0]
                    cluster_input = scaler.transform([[predicted_price, car_age, km_driven]])
                    segment = kmeans.predict(cluster_input)[0]
                    st.session_state.predicted_price = predicted_price
                    st.session_state.segment_name = segment_names[segment]
                    st.session_state.brand = brand
                    st.session_state.page = 'result'
                    st.rerun()

# ---------- PAGE: RESULT ----------
elif st.session_state.page == 'result':
    st.write("")
    st.write("")
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        with st.container(border=True):
            st.title("Valuation Result")
            st.metric("Predicted Fair Price", f"₹{st.session_state.predicted_price:,.0f}")
            st.metric("Market Segment", st.session_state.segment_name)
            st.write(f"This {st.session_state.brand} falls in the **{st.session_state.segment_name}** market tier.")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("⬅ Try Another Car"):
                    st.session_state.page = 'form'
                    st.rerun()
            with col2:
                if st.button("View Market Insights ➜"):
                    st.session_state.page = 'insights'
                    st.rerun()

# ---------- PAGE: MARKET INSIGHTS ----------
elif st.session_state.page == 'insights':
    st.write("")
    st.write("")
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        with st.container(border=True):
            st.title("Market Insights")

            st.subheader("Overall Market")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Listings", len(df))
            c2.metric("Avg Price", f"₹{df['selling_price'].mean():,.0f}")
            c3.metric("Segments", df['segment_name'].nunique())

            st.subheader("Segment Breakdown")
            segment_summary = df.groupby('segment_name')[['selling_price', 'car_age', 'km_driven']].mean().round(0)
            st.dataframe(segment_summary, use_container_width=True)

            st.subheader("Cars per Segment")
            st.bar_chart(df['segment_name'].value_counts())

            if st.button("⬅ Back to Home"):
                st.session_state.page = 'home'
                st.rerun()