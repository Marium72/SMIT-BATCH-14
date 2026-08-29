"""AI-Powered Receipt Analyzer with Qwen Vision OCR & GPT-OSS LLM Insights.

Streamlit Dashboard for Receipt Preprocessing, Vision OCR (qwen/qwen3.6-27b),
Data Parsing, Expense Categorization, Spending Analytics, and Financial Advice (openai/gpt-oss-120b).
"""

import os
from typing import Optional
from PIL import Image
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables from .env
load_dotenv(override=True)

# Import pipeline modules from src package
from src.image_processor import preprocess_receipt
from src.ocr_engine import extract_text, is_groq_vision_available, get_ocr_api_key, get_vision_model, OCRError
from src.receipt_parser import parse_receipt_text
from src.categorizer import categorize_items
from src.analyzer import analyze_spending, to_category_dataframe
from src.llm_advisor import generate_financial_advice, get_groq_api_key, get_groq_model
from src.utils import format_currency

# Configure Streamlit page settings and title
st.set_page_config(
    page_title="AI Receipt Analyzer (Qwen Vision & GPT-OSS)",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for modern dashboard presentation
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 15px 20px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
    }
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-success { background-color: #DEF7EC; color: #03543F; }
    .badge-warning { background-color: #FEF08A; color: #854D0E; }
    .badge-danger { background-color: #FDE8E8; color: #9B1C1C; }
</style>
""", unsafe_allow_html=True)


def safe_display_image(img):
    """Display image with cross-version Streamlit stretch compatibility."""
    try:
        st.image(img, width="stretch")
    except TypeError:
        st.image(img, use_container_width=True)


def safe_display_chart(fig):
    """Display Plotly chart with cross-version Streamlit stretch compatibility."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def safe_display_dataframe(df):
    """Display DataFrame with cross-version Streamlit stretch compatibility."""
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ==============================================================================
# 1. SIDEBAR CONFIGURATION & DUAL MODEL SETTINGS
# ==============================================================================
st.sidebar.title("⚙️ AI Model Settings")

# Check OCR API Key (Loaded from model_1_ocr_api_key or GROQ_API_KEY)
env_ocr_key = get_ocr_api_key()
groq_ready, groq_msg = is_groq_vision_available(env_ocr_key)

if groq_ready:
    st.sidebar.markdown('<span class="badge-pill badge-success">✓ Models Configured (.env)</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="badge-pill badge-danger">⚠️ API Key Required</span>', unsafe_allow_html=True)

st.sidebar.markdown("---")

# Model 1: Vision OCR Settings
st.sidebar.subheader("👁️ Model 1: Vision OCR")
ocr_key_input = st.sidebar.text_input(
    "Model 1 OCR API Key",
    value=env_ocr_key if env_ocr_key else "",
    type="password",
    help="Auto-loaded from .env (model_1_ocr_api_key)."
)

vision_model_choices = [
    "qwen/qwen3.6-27b"
]
vision_model = st.sidebar.selectbox(
    "Vision OCR Model",
    options=vision_model_choices,
    index=0,
    help="Qwen vision model for reading and extracting receipt text."
)

st.sidebar.markdown("---")

# Model 2: Financial Advisor Settings
st.sidebar.subheader("🧠 Model 2: Financial Advisor")
env_txt_key = get_groq_api_key()
txt_key_input = st.sidebar.text_input(
    "Model 2 Advisor API Key",
    value=env_txt_key if env_txt_key else (ocr_key_input or ""),
    type="password",
    help="Auto-loaded from .env (model_2_txt_api_key)."
)

advisor_choices = [
    "openai/gpt-oss-120b"
]
advisor_model = st.sidebar.selectbox(
    "Advisor LLM Model",
    options=advisor_choices,
    index=0,
    help="LLM for analyzing expenditure and generating personalized budgeting advice."
)

st.sidebar.markdown("---")

# Image Preprocessing Controls
st.sidebar.subheader("🖼️ Image Preprocessing")
threshold_mode = st.sidebar.selectbox(
    "Enhancement Mode",
    options=["none", "otsu", "adaptive"],
    index=0,
    format_func=lambda x: {
        "none": "Full Fidelity (Recommended for Vision LLM)",
        "otsu": "Otsu Binarization (Black & White)",
        "adaptive": "Adaptive Threshold (For Shadows)"
    }.get(x, x),
    help="Vision LLMs perform best on standard full fidelity images."
)
enhance_contrast = st.sidebar.checkbox("CLAHE Contrast Enhancement", value=False)
deskew_opt = st.sidebar.checkbox("Auto-Deskew (Straighten)", value=False)

# Demo Mode Toggle for instant testing without uploading files
st.sidebar.markdown("---")
use_demo_data = st.sidebar.checkbox("🧪 Test with Sample Receipt Text", value=False)


# ==============================================================================
# 2. MAIN PAGE HEADER
# ==============================================================================
st.markdown('<div class="main-header">🧾 AI-Powered Receipt Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-header">Powered by <b>{vision_model}</b> (OCR) & <b>{advisor_model}</b> (Financial Advisor)</div>',
    unsafe_allow_html=True
)


# Sample receipt text for rapid demonstration
SAMPLE_OCR_TEXT = """WHOLE FOODS MARKET
Store # 10452 - Austin, TX
Tel: (512) 555-0199
Date: 08/20/2026 Time: 18:45

------------------------------------------------
ORGANIC STRAWBERRIES 1LB              $4.99
AVOCADO HASS 3 @ 1.25                 $3.75
ALMOND MILK UNSWEETENED 64OZ          $3.49
CHEDDAR CHEESE SHREDDED 8OZ           $3.99
FREE RANGE CHICKEN BREAST 1.8LB       $11.68
SOURDOUGH BREAD ARTISAN               $5.49
KETTLE COOKED POTATO CHIPS SEA SALT   $4.29
DARK CHOCOLATE ALMOND BAR 72%         $2.99
ORGANIC GREEN TEA 20CT                $4.50
SPARKLING WATER LEMON 8PK             $5.99
PLANT BASED DISH SOAP 25OZ            $3.79
ALL PURPOSE SURFACE CLEANER           $4.29
------------------------------------------------
SUBTOTAL                             $59.24
TAX (8.25%)                           $4.89
TOTAL                                $64.13
------------------------------------------------
MASTERCARD ENDING IN 8821
AUTH CODE: 98124
ITEMS SOLD: 12

THANK YOU FOR SHOPPING AT WHOLE FOODS!
"""


# ==============================================================================
# 3. RECEIPT UPLOAD & PREVIEW SECTION
# ==============================================================================
uploaded_file = st.file_uploader(
    "Upload a Receipt Image (JPG, JPEG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
    help="Select a photo or scan of your receipt."
)

raw_ocr_result: Optional[str] = None
processed_image_pil: Optional[Image.Image] = None

# Branch 1: User toggled built-in Demo Mode
if use_demo_data and not uploaded_file:
    st.info("💡 **Demo Mode Active**: Using built-in sample grocery receipt text.")
    raw_ocr_result = SAMPLE_OCR_TEXT

# Branch 2: User uploaded an image file
elif uploaded_file is not None:
    input_image = Image.open(uploaded_file)

    # Preprocess image
    with st.spinner("Preparing image..."):
        processed_image_pil = preprocess_receipt(
            input_image,
            threshold_method=threshold_mode,
            do_enhance_contrast=enhance_contrast,
            do_deskew=deskew_opt
        )

    # Display image preview
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📷 Uploaded Receipt")
        safe_display_image(input_image)

    with col2:
        st.subheader("⚙️ Processed Preview")
        safe_display_image(processed_image_pil)

    # Trigger Vision OCR Button
    analyze_clicked = st.button(f"🚀 Extract & Analyze with {vision_model}", type="primary", use_container_width=True)

    if analyze_clicked:
        active_key = ocr_key_input or env_ocr_key
        if not active_key:
            st.error("❌ Please provide a valid API Key in `.env` (model_1_ocr_api_key) or in the sidebar.")
        else:
            with st.spinner(f"Extracting receipt text with {vision_model}..."):
                try:
                    # Run Vision OCR on the preprocessed image
                    raw_ocr_result = extract_text(
                        processed_image_pil,
                        api_key=active_key,
                        model=vision_model
                    )
                    st.session_state["raw_ocr"] = raw_ocr_result
                    # Clear stale LLM advice cache on new analysis
                    st.session_state.pop("llm_advice_cache", None)
                except OCRError as err:
                    st.error(f"OCR Error: {str(err)}")
                except Exception as err:
                    st.error(f"Unexpected error during OCR: {str(err)}")

    # Retrieve from session state if already analyzed
    if "raw_ocr" in st.session_state and not raw_ocr_result:
        raw_ocr_result = st.session_state["raw_ocr"]


# ==============================================================================
# 4. PROCESSING PIPELINE: PARSING, CATEGORIZATION & ANALYTICS
# ==============================================================================
if raw_ocr_result:
    st.markdown("---")

    # Step 1: Raw OCR text output in an expandable viewer
    with st.expander(f"📄 View Extracted Receipt Text ({vision_model})", expanded=False):
        st.text_area("Extracted Text", raw_ocr_result, height=180)

    # Step 2: Parse items and categorize expenses
    with st.spinner("Parsing structured data & categorizing expenses..."):
        parsed_receipt = parse_receipt_text(raw_ocr_result)
        categorized_items = categorize_items(parsed_receipt.get("items", []))
        parsed_receipt["items"] = categorized_items
        analysis_data = analyze_spending(categorized_items, receipt_total=parsed_receipt.get("total"))

    # Step 3: Display Key Spending KPI Cards
    st.subheader("📊 Spending Summary")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    total_val = analysis_data["total_spending"]
    item_count = analysis_data["total_items_count"]
    top_cat = analysis_data["highest_spending_category"]
    avg_price = analysis_data["average_item_price"]

    with kpi1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Total Spending</div>'
            f'<div class="metric-value">{format_currency(total_val)}</div></div>',
            unsafe_allow_html=True
        )
    with kpi2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Total Items</div>'
            f'<div class="metric-value">{item_count}</div></div>',
            unsafe_allow_html=True
        )
    with kpi3:
        top_cat_label = f"{top_cat['category']}" if top_cat else "N/A"
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Top Category</div>'
            f'<div class="metric-value" style="font-size:1.3rem;">{top_cat_label}</div></div>',
            unsafe_allow_html=True
        )
    with kpi4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Average Item Price</div>'
            f'<div class="metric-value">{format_currency(avg_price)}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Step 4: Interactive Charts (Category Bar Chart & Percentage Donut Chart)
    cat_summary = analysis_data.get("category_summary", [])
    if cat_summary:
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("📈 Category Spending ($)")
            df_cat = to_category_dataframe(cat_summary)
            fig_bar = px.bar(
                df_cat,
                x="Category",
                y="Total Spent ($)",
                text="Total Spent ($)",
                color="Category",
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_bar.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
            fig_bar.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20))
            safe_display_chart(fig_bar)

        with chart_col2:
            st.subheader("🍩 Spending Breakdown (%)")
            fig_pie = px.pie(
                df_cat,
                names="Category",
                values="Total Spent ($)",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_pie.update_traces(textinfo="percent+label")
            fig_pie.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            safe_display_chart(fig_pie)

    # Step 5: Itemized Purchases Table
    st.subheader("🛒 Itemized Purchases & Categories")
    if categorized_items:
        items_df = pd.DataFrame(categorized_items)
        items_df = items_df.rename(columns={
            "name": "Item Description",
            "quantity": "Qty",
            "price": "Price ($)",
            "category": "Assigned Category"
        })
        items_df["Price ($)"] = items_df["Price ($)"].map(lambda p: f"${p:.2f}")
        safe_display_dataframe(items_df)

        # Export Buttons
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            csv_data = pd.DataFrame(categorized_items).to_csv(index=False)
            st.download_button(
                label="📥 Export Items as CSV",
                data=csv_data,
                file_name="receipt_items.csv",
                mime="text/csv",
                use_container_width=True
            )
        with exp_col2:
            import json
            json_export_data = {
                "receipt_metadata": {
                    "merchant": parsed_receipt.get("store_name"),
                    "date": parsed_receipt.get("date"),
                    "subtotal": parsed_receipt.get("subtotal"),
                    "tax": parsed_receipt.get("tax"),
                    "total": parsed_receipt.get("total")
                },
                "items": categorized_items,
                "spending_analysis": analysis_data
            }
            st.download_button(
                label="📥 Export Full Analysis as JSON",
                data=json.dumps(json_export_data, indent=2),
                file_name="receipt_analysis.json",
                mime="application/json",
                use_container_width=True
            )
    else:
        st.warning("⚠️ No individual line items could be parsed. You can check the extracted text above.")

    # Receipt Metadata Expander
    with st.expander("🧾 Receipt Metadata", expanded=False):
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.write(f"**Merchant:** {parsed_receipt.get('store_name') or 'Unknown'}")
        mcol2.write(f"**Date:** {parsed_receipt.get('date') or 'Unknown'}")
        mcol3.write(f"**Subtotal:** {format_currency(parsed_receipt.get('subtotal'))}")
        mcol4.write(f"**Tax:** {format_currency(parsed_receipt.get('tax'))}")

    # Display detected anomalies and overspending alerts
    anomalies = analysis_data.get("anomalies", []) + analysis_data.get("overspending_alerts", [])
    if anomalies:
        for alert in anomalies:
            st.info(f"💡 {alert}")

    st.markdown("---")

    # ==============================================================================
    # 5. PERSONALIZED BUDGETING ADVISOR
    # ==============================================================================
    st.subheader("🧠 AI-Powered Personalized Financial Advice")
    st.caption(f"Powered by {advisor_model}")

    advice_button = st.button("✨ Generate AI Financial Advice", type="primary")

    if advice_button or "llm_advice_cache" in st.session_state:
        if advice_button:
            active_txt_key = txt_key_input or env_txt_key
            with st.spinner(f"Querying {advisor_model} for customized budgeting insights..."):
                advice_text = generate_financial_advice(
                    analysis_data=analysis_data,
                    receipt_data=parsed_receipt,
                    api_key=active_txt_key,
                    model=advisor_model
                )
                st.session_state["llm_advice_cache"] = advice_text

        # Display cached or newly generated advice
        if "llm_advice_cache" in st.session_state:
            st.markdown(st.session_state["llm_advice_cache"])

elif not uploaded_file and not use_demo_data:
    st.info("👆 Upload a receipt image above or check 'Test with Sample Receipt Text' in the sidebar to begin!")
