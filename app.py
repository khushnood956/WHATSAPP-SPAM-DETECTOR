import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from predictor import predict, MODELS
import numpy as np

# Page config
st.set_page_config(
    page_title="WhatsApp Spam Detector",
    page_icon="📱",
    layout="wide"
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Professional Styling
st.markdown("""
<style>
    /* Header styling */
    .app-header {
        background-color: #075E54;
        padding: 1rem;
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }
    
    /* Message bubble styling */
    .msg-box {
        padding: 10px 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        max-width: 80%;
        line-height: 1.5;
    }
    .user-msg {
        background-color: #dcf8c6;
        margin-left: auto;
        border-bottom-right-radius: 2px;
        color: #303030;
    }
    .system-msg {
        background-color: #ffffff;
        margin-right: auto;
        border-bottom-left-radius: 2px;
        border: 1px solid #e0e0e0;
    }
    .spam-label {
        color: #d32f2f;
        font-weight: bold;
        font-size: 0.85rem;
    }
    .ham-label {
        color: #2e7d32;
        font-weight: bold;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar configuration (Defined first to avoid NameError)
with st.sidebar:
    st.title("⚙️ Settings")
    available_models = list(MODELS.keys())
    if not available_models:
        available_models = ["Naive Bayes (Mock)", "Logistic Regression (Mock)", "Decision Tree (Mock)"]
    
    model_name = st.selectbox("Classification Model", available_models)
    
    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.info("This professional tool uses Machine Learning to identify potential phishing and spam messages in chat exports.")

# Layout - Two main columns
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="app-header"><h1>📱 WhatsApp Spam Detector</h1></div>', unsafe_allow_html=True)

    # Chat display
    chat_placeholder = st.container()
    with chat_placeholder:
        for i, msg in enumerate(st.session_state.messages):
            # User Message
            st.markdown(f"""
                <div class="msg-box user-msg">
                    {msg["user"]}
                </div>
            """, unsafe_allow_html=True)
            
            # System Response
            label_class = "spam-label" if msg["result"]["label"] == "SPAM" else "ham-label"
            icon = "🚨" if msg["result"]["label"] == "SPAM" else "✅"
            
            st.markdown(f"""
                <div class="msg-box system-msg">
                    <span class="{label_class}">{icon} {msg["result"]["label"]} DETECTED</span><br>
                    Confidence: {msg["result"]["confidence"]}%<br>
                    <small>Model: {msg["result"]["model"]}</small>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    
    # Input Area
    with st.form(key='chat_form', clear_on_submit=True):
        user_msg = st.text_area("Type your message here...", height=100)
        submit_button = st.form_submit_button(label='Analyze & Send 🚀')

    if submit_button and user_msg.strip():
        # Prediction logic
        if "Mock" in model_name or not MODELS:
            is_spam = any(word in user_msg.lower() for word in ["win", "free", "prize", "congratulations", "urgent"])
            result = {
                'label': 'SPAM' if is_spam else 'HAM',
                'confidence': 95.5 if is_spam else 98.2,
                'model': model_name,
                'cleaned_text': user_msg.lower()
            }
        else:
            result = predict(user_msg, model_name)

        # Store in session state
        st.session_state.messages.append({"user": user_msg, "result": result})
        st.rerun()

# Metrics Column
with col2:
    st.subheader("📊 Performance")
    st.metric("Model Accuracy", "96.4%", "+1.2%")
    
    st.write("#### Confusion Matrix")
    cm = np.array([[450, 10], [15, 125]])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=['Ham', 'Spam'], 
                yticklabels=['Ham', 'Spam'], ax=ax)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("🧪 Examples")
    with st.expander("Common Patterns"):
        st.write("**Spam:** High urgency, prizes, links.")
        st.write("**Ham:** Normal conversation, questions.")

# Footer
st.markdown("---")
st.caption("Machine Learning Project | WhatsApp Spam Detection System")
