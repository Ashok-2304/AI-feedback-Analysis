# app/streamlit_app.py
import streamlit as st
import pandas as pd
from pathlib import Path
import os
import sys

# Ensure project root is on sys.path so `from src...` imports work when
# running this script directly (python app/streamlit_app.py) as well as
# when running via `streamlit run`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.summarization import extractive_summarize
from src.chatbot_module import answer_query
st.set_page_config(layout='wide', page_title='Feedback AI Dashboard')

st.title('Intelligent Customer Feedback Analysis')

uploaded = st.file_uploader('Upload feedback CSV', type=['csv'])

# Try uploaded file first; if none provided, fall back to the repo dataset
# at data/synthetic_feedback.csv so the dashboard works without uploads.
df = None
if uploaded:
    df = pd.read_csv(uploaded)
else:
    default_csv = Path(__file__).resolve().parents[1] / 'data' / 'synthetic_feedback.csv'
    if default_csv.exists():
        df = pd.read_csv(default_csv)

if df is None:
    st.warning('No dataset provided. Upload a CSV or add data/synthetic_feedback.csv to the project.')
else:
    st.sidebar.write('Preview')
    st.sidebar.dataframe(df.head())

    if st.button('Run quick preprocess (remove weird chars)'):
        df['text_clean'] = df['text'].astype(str).str.replace(r'[^A-Za-z0-9\.,\?!\'"\s]', ' ', regex=True)
        df['text_clean'] = df['text_clean'].str.replace(r'\s+', ' ', regex=True).str.strip()
        st.success('Preprocessing done')

    if st.button('Summarize negative feedback (extractive)'):
        neg = df[df['label']=='negative'].text_clean.fillna('').tolist()[:20]
        shorts, longs = extractive_summarize(neg, short_k=1, long_k=3)
        st.write('### Short summaries (sample)')
        for i,s in enumerate(shorts[:10]):
            st.write(f"{i+1}. {s}")

    st.write('---')
    st.header('Chatbot (grounded on summaries)')
    q = st.text_input('Ask about feedback (e.g., "What are main complaints?")')
    if st.button('Ask'):
        with st.spinner('Thinking...'):
            ans = answer_query(q)
        st.success('Answer:')
        st.write(ans)
