import streamlit as st
import pandas as pd
import joblib
import base64
from datetime import datetime

st.set_page_config(page_title="Car Market Intelligence", layout="wide")

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800;900&display=swap');
* { font-family: 'Poppins', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #f5f5f5;
}

.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

div.element-container {
    margin-bottom: 0 !important;
}

#MainMenu, footer, header {visibility: hidden;}

/* Reduce Streamlit's blur/dim overlay during reruns */
div[data-testid="stAppViewContainer"],
div[data-testid="stMain"] {
    filter: none !important;
    opacity: 1 !important;
    transition: none !important;
}

h1 {
    font-weight: 800 !important;
    background: linear-gradient(90deg, #ff8a00, #e52e71);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

div.stButton > button, div.stDownloadButton > button {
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
div.stButton > button:hover, div.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(229, 46, 113, 0.4);
    color: white;
}

div[data-baseweb="select"] > div, input {
    background-color: rgba(255,255,255,0.07) !important;
    border-radius: 10px !important;
    color: white !important;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(20, 16, 45, 0.75) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 20px !important;
    box-shadow: 0 8px 30px rgba(0,0,0,0.5);
    backdrop-filter: blur(6px);
}
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 30px !important;
}
</style>
""", unsafe_allow_html=True)

def get_base64_image(path):
    with open(path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

car_banner_b64 = get_base64_image("car_banner.jpg")
page_bg_b64 = get_base64_image("page_background.jpg")

model = joblib.load("valuation_model.pkl")
scaler = joblib.load("cluster_scaler.pkl")
kmeans = joblib.load("kmeans_model.pkl")
segment_names = joblib.load("segment_names.pkl")
df = pd.read_csv("cars_final.csv")

if 'page' not in st.session_state:
    st.session_state.page = 'home'
if 'previous_page' not in st.session_state:
    st.session_state.previous_page = 'home'

# ---------- Apply the static background image on every page EXCEPT home ----------
if st.session_state.page != 'home':
    st.markdown(f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(10,8,25,0.82), rgba(10,8,25,0.88)), url("data:image/jpeg;base64,{page_bg_b64}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """, unsafe_allow_html=True)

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
    '>
        <h1 style='font-size:56px; margin-bottom:0;'>
            <span style='font-weight:900;'>AI CAR</span>
            <span style='font-weight:400; -webkit-text-fill-color:#ffffff; background:none;'>Valuation</span>
            <br>
            <span style='font-weight:900;'>& Market</span>
            <span style='font-weight:400; -webkit-text-fill-color:#ffffff; background:none;'>Intelligence</span>
        </h1>
        <p style='font-size:18px; opacity:0.9; max-width:560px; margin-bottom:30px;'>
            Get an instant fair-price estimate, discover your car's market segment, and know if a deal is worth it.
        </p>
        <a href="?page=form" target="_self" style='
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

elif st.session_state.page == 'form':
    st.write("")
    st.write("")
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        with st.container(border=True):
            st.title("Enter Car Details")
            brand = st.selectbox("Brand", sorted([b for b in df['brand'].unique() if b != 'Other']))
            year = st.number_input("Year", min_value=1992, max_value=2020, value=2015)
            km_driven = st.number_input("Km Driven", min_value=0, value=40000)
            fuel = st.selectbox("Fuel", sorted(df['fuel'].unique()))
            seller_type = st.selectbox("Seller Type", sorted(df['seller_type'].unique()))
            transmission = st.selectbox("Transmission", sorted(df['transmission'].unique()))
            owner = st.selectbox("Owner", sorted(df['owner'].unique()))

            asking_price = st.number_input(
                "Asking / Listed Price (₹) — optional, leave 0 to skip deal check",
                min_value=0, value=0, step=10000
            )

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
                    st.session_state.asking_price = asking_price
                    st.session_state.year = year
                    st.session_state.km_driven = km_driven
                    st.session_state.fuel = fuel
                    st.session_state.seller_type = seller_type
                    st.session_state.transmission = transmission
                    st.session_state.owner = owner
                    st.session_state.page = 'result'
                    st.rerun()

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

            deal_verdict_text = None
            if st.session_state.get("asking_price", 0) > 0:
                asking = st.session_state.asking_price
                predicted = st.session_state.predicted_price
                residual_pct = (asking - predicted) / predicted * 100

                if residual_pct <= -15:
                    verdict, color = "Underpriced (Good Deal)", "green"
                elif residual_pct >= 15:
                    verdict, color = "Overpriced", "red"
                else:
                    verdict, color = "Fair Price", "orange"

                deal_verdict_text = f"{verdict} ({residual_pct:+.1f}% vs predicted fair value)"

                st.subheader("Deal Verdict")
                st.markdown(f"### :{color}[{verdict}]")
                st.write(f"Asking price (₹{asking:,.0f}) is **{residual_pct:+.1f}%** vs predicted fair value.")

            st.subheader("Similar Cars in the Market")

            similar = df[
                (df['brand'] == st.session_state.brand) &
                (df['segment_name'] == st.session_state.segment_name)
            ]

            if len(similar) < 5:
                similar = df[df['segment_name'] == st.session_state.segment_name]

            sample_size = min(5, len(similar))
            similar_sample = similar[['brand', 'car_age', 'km_driven', 'fuel', 'transmission', 'selling_price']].sample(
                sample_size, random_state=None
            ).reset_index(drop=True)

            st.dataframe(similar_sample, use_container_width=True)

            report_lines = [
                "=" * 50,
                "AI CAR VALUATION REPORT",
                "=" * 50,
                f"Generated on: {datetime.now().strftime('%d %b %Y, %I:%M %p')}",
                "",
                "CAR DETAILS",
                "-" * 50,
                f"Brand:         {st.session_state.brand}",
                f"Year:          {st.session_state.year}",
                f"Km Driven:     {st.session_state.km_driven:,}",
                f"Fuel:          {st.session_state.fuel}",
                f"Seller Type:   {st.session_state.seller_type}",
                f"Transmission:  {st.session_state.transmission}",
                f"Owner:         {st.session_state.owner}",
                "",
                "VALUATION RESULT",
                "-" * 50,
                f"Predicted Fair Price:  Rs. {st.session_state.predicted_price:,.0f}",
                f"Market Segment:        {st.session_state.segment_name}",
            ]
            if deal_verdict_text:
                report_lines += [f"Deal Verdict:          {deal_verdict_text}"]
            report_lines += ["", "=" * 50, "Generated by AI Car Valuation & Market Intelligence System"]

            report_text = "\n".join(report_lines)

            st.download_button(
                label="📄 Download Valuation Report",
                data=report_text,
                file_name=f"car_valuation_{st.session_state.brand}_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain"
            )

            col1, col2 = st.columns(2)
            with col1:
                if st.button("⬅ Try Another Car"):
                    st.session_state.page = 'form'
                    st.rerun()
            with col2:
                if st.button("View Market Insights ➜"):
                    st.session_state.previous_page = 'result'
                    st.session_state.page = 'insights'
                    st.rerun()

elif st.session_state.page == 'insights':
    st.write("")
    st.write("")
    left, mid, right = st.columns([0.15, 0.7, 0.15])
    with mid:
        with st.container(border=True):
            st.title("Market Insights")

            st.subheader("Overall Market Snapshot")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Cars Analyzed", len(df))
            c2.metric("Average Selling Price", f"₹{df['selling_price'].mean():,.0f}")
            c3.metric("Market Tiers", df['segment_name'].nunique())

            st.write("")
            st.write("")
            st.subheader("Average Price by Market Tier")
            st.caption("Budget = oldest/cheapest cars, Premium = newest/most expensive.")
            segment_summary = df.groupby('segment_name')[['selling_price', 'car_age', 'km_driven']].mean().round(0)
            segment_summary.columns = ['Avg. Price (₹)', 'Avg. Age (yrs)', 'Avg. Km Driven']
            st.dataframe(segment_summary, use_container_width=True)

            st.write("")
            st.write("")
            st.subheader("Number of Listings per Tier")
            st.caption("How many cars in the dataset fall into each market tier.")
            st.bar_chart(df['segment_name'].value_counts())

            st.write("")
            st.write("")
            st.subheader("How Price Falls as Cars Get Older")
            st.caption("Average selling price by car age — shows the typical depreciation curve.")
            price_by_age = df.groupby('car_age')['selling_price'].mean().round(0)
            st.line_chart(price_by_age)

            st.write("")
            st.write("")
            st.subheader("Top 10 Factors the Model Uses to Set Price")
            st.caption("Longer bars = the model relies on this factor more heavily when predicting a car's price.")

            rf_model = model.named_steps['model']
            feature_names = model.named_steps['prep'].get_feature_names_out()

            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)

            def friendly_label(name):
                name = name.replace('cat__', '').replace('remainder__', '')
                if name == 'car_age':
                    return 'Car Age'
                if name == 'km_driven':
                    return 'Kilometers Driven'
                if name.startswith('brand_'):
                    return name.replace('brand_', '') + ' (Brand)'
                if name.startswith('fuel_'):
                    return name.replace('fuel_', '') + ' Fuel'
                if name.startswith('transmission_'):
                    return name.replace('transmission_', '') + ' Transmission'
                if name.startswith('seller_type_'):
                    return name.replace('seller_type_', '') + ' Seller'
                if name.startswith('owner_'):
                    return name.replace('owner_', '')
                return name

            importance_df['feature'] = importance_df['feature'].apply(friendly_label)

            st.bar_chart(importance_df.set_index('feature')['importance'])

            st.write("")
            st.write("")
            col1, col2 = st.columns(2)
            with col1:
                back_label = "⬅ Back to Result" if st.session_state.previous_page == 'result' else "⬅ Back"
                if st.button(back_label):
                    st.session_state.page = st.session_state.previous_page
                    st.rerun()
            with col2:
                if st.button("🏠 Back to Home"):
                    st.session_state.page = 'home'
                    st.rerun()