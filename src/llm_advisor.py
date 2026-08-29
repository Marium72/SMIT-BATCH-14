"""LLM Advisor module for generating personalized budgeting insights.

Uses Model 2 (openai/gpt-oss-120b) and model_2_txt_api_key for generating
actionable, non-judgmental financial recommendations based on structured receipt data.
"""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

# Reload environment variables
load_dotenv(override=True)

# Default text advisor model
DEFAULT_MODEL = "openai/gpt-oss-120b"
SUPPORTED_LLM_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant"
]


def get_groq_api_key(custom_key: Optional[str] = None) -> Optional[str]:
    """Retrieve the text API key from custom input or environment variable."""
    return (
        custom_key
        or os.getenv("model_2_txt_api_key")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("model_1_ocr_api_key")
    )


def get_groq_model(custom_model: Optional[str] = None) -> str:
    """Retrieve the configured LLM model or default fallback."""
    env_model = (
        custom_model
        or os.getenv("model_2_txt")
        or os.getenv("GROQ_MODEL")
    )
    if env_model:
        return env_model
    return DEFAULT_MODEL


def build_analysis_prompt(
    analysis_data: Dict[str, Any],
    receipt_data: Dict[str, Any]
) -> str:
    """Construct a structured prompt incorporating verified receipt figures and analytics."""
    items = receipt_data.get("items", [])
    category_summary = analysis_data.get("category_summary", [])
    total_spend = analysis_data.get("total_spending", 0.0)
    top_cat = analysis_data.get("highest_spending_category", {})
    anomalies = analysis_data.get("anomalies", [])
    overspending_alerts = analysis_data.get("overspending_alerts", [])

    # Format the item list into structured bullet points
    items_str = "\n".join(
        [f"- {item['name']} (Qty: {item.get('quantity', 1)}, Price: ${item['price']:.2f}, Category: {item.get('category', 'Other')})"
         for item in items]
    )

    # Format category breakdown into structured bullet points
    cat_str = "\n".join(
        [f"- {c['category']}: ${c['total']:.2f} ({c['percentage']}%)" for c in category_summary]
    )

    # Construct the final contextual prompt
    prompt = f"""You are an objective, friendly, and practical financial budgeting advisor.
Analyze the following structured receipt data extracted from a single purchase:

--- RECEIPT SUMMARY ---
Store: {receipt_data.get('store_name') or 'Retail Store'}
Date: {receipt_data.get('date') or 'Recent Purchase'}
Total Spending: ${total_spend:.2f}
Total Items Count: {analysis_data.get('total_items_count', len(items))}
Average Item Price: ${analysis_data.get('average_item_price', 0.0):.2f}

--- CATEGORY BREAKDOWN ---
{cat_str if cat_str else 'No category breakdown available'}

--- ITEMIZED PURCHASES ---
{items_str if items_str else 'No individual items listed'}

--- NOTABLE SPENDING SIGNALS ---
- Top Category: {top_cat.get('category', 'N/A')} (${top_cat.get('total', 0.0):.2f}, {top_cat.get('percentage', 0.0)}%)
- Anomalies: {', '.join(anomalies) if anomalies else 'None'}
- Discretionary Alerts: {', '.join(overspending_alerts) if overspending_alerts else 'None'}

--- INSTRUCTIONS ---
Please provide a clear, concise, well-structured financial assessment formatted in clean Markdown with the following 5 sections:

### 1. 📊 Spending Overview
A brief 2-3 sentence executive summary of this purchase.

### 2. 🔍 Key Spending Drivers
Highlight the largest categories or individual items that drove up the total bill.

### 3. ✂️ Potential Savings & Optimization Areas
Identify specific items or categories where spending could easily be trimmed (e.g. store brands vs brand names, discretionary treats, bulk purchasing).

### 4. 💡 Practical Budgeting Strategies
Provide 2-3 actionable, realistic tips the user can apply on their next shopping trip.

### 5. 🎯 Smart Action Step
One concrete habit or immediate action to implement.

STRICT CONSTRAINTS:
- Base your analysis ONLY on the items and figures provided above.
- Do NOT make assumptions about the user's overall wealth, income, debt, or lifestyle.
- Do NOT invent items or prices not present in the data.
- Do NOT provide investment or formal financial planning advice.
"""
    return prompt


def generate_financial_advice(
    analysis_data: Dict[str, Any],
    receipt_data: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None
) -> str:
    """Call LLM API to produce personalized budgeting advice."""
    key = get_groq_api_key(api_key)

    if not key or key.strip() in ["", "your_text_api_key_here", "your_groq_api_key_here"]:
        return (
            "⚠️ **Advisor API Key Not Found**\n\n"
            "Please ensure `model_2_txt_api_key` or `GROQ_API_KEY` is present in your `.env` file,\n"
            "or enter it in the Streamlit sidebar."
        )

    target_model = model or get_groq_model()
    prompt = build_analysis_prompt(analysis_data, receipt_data)

    try:
        from groq import Groq

        # Initialize client with the API key
        client = Groq(api_key=key.strip())

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert personal finance coach who specializes in grocery "
                        "and retail receipt optimization. Provide concise, constructive, "
                        "and non-judgmental guidance."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            model=target_model,
            temperature=0.3,
            max_tokens=1024,
        )
        return chat_completion.choices[0].message.content or "No response received."

    except Exception as e:
        error_msg = str(e)
        if "authentication" in error_msg.lower() or "invalid_api_key" in error_msg.lower():
            return "❌ **Authentication Error**: The provided Advisor API key is invalid. Please check your key in `.env`."
        elif "rate_limit" in error_msg.lower():
            return "⏳ **Rate Limit Reached**: Please wait a few seconds before generating advice again."
        else:
            return f"❌ **Error generating AI advice**: {error_msg}"
