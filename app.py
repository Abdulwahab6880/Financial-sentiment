"""Streamlit application for the NLP Lab Final project."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from download_dataset import DATA_PATH, ensure_dataset
from nlp_utils import clean_text, ensure_nltk_resources, named_entities, pos_tag_text, tokenize
from train_model import ARTIFACT_PATH, train_and_save

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="NLP Lab Final | BBC News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Preparing the NLP pipeline and loading the model...")
def load_project():
    ensure_nltk_resources()
    if not DATA_PATH.exists():
        ensure_dataset()
    if not ARTIFACT_PATH.exists():
        train_and_save()
    artifacts = joblib.load(ARTIFACT_PATH)
    dataset = pd.read_csv(DATA_PATH)
    return artifacts, dataset


st.title("📰 BBC News Multiclass NLP Pipeline")
st.caption("NLP in Business · MGT389 · Python + NLTK + scikit-learn + Streamlit")

try:
    artifacts, dataset = load_project()
except Exception as exc:
    st.error("The project could not prepare its dataset/model.")
    st.exception(exc)
    st.info("Check your internet connection and run install.bat again. On Streamlit Cloud, verify that requirements.txt is in the repository root.")
    st.stop()

metrics = artifacts["metrics"]
labels = artifacts["labels"]
model_names = list(artifacts["models"].keys())

with st.sidebar:
    st.header("Project Navigation")
    page = st.radio(
        "Open a task",
        ["Overview", "1. Text Preprocessing", "2. BoW & TF-IDF", "3. POS Tagging & NER", "4. Multiclass Classification", "5. Model Evaluation", "6. Live Deployment"],
    )
    st.divider()
    st.caption("Dataset: 2,225 BBC news articles in five topic classes (2004–2005).")
    st.caption("Train/test split: 80% / 20%, stratified, random_state=42.")

if page == "Overview":
    st.subheader("Complete NLP pipeline")
    st.write("This application demonstrates each practical stage listed in the lab-final exam document, from raw text cleaning through live category prediction.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Articles", f"{artifacts['dataset_rows']:,}")
    c2.metric("Categories", len(labels))
    c3.metric("Training examples", f"{artifacts['train_rows']:,}")
    c4.metric("Test examples", f"{artifacts['test_rows']:,}")

    st.markdown("**The five news categories**")
    counts = dataset["category"].value_counts().reindex(labels).fillna(0).astype(int)
    st.bar_chart(counts)
    st.markdown("**Task mapping to the exam**")
    st.dataframe(pd.DataFrame([
        {"Exam task": "1. Text Preprocessing", "What this project demonstrates": "Lowercasing, regex cleaning, punctuation removal, NLTK tokenization, stop-word removal, WordNet lemmatization"},
        {"Exam task": "2. Text Representation", "What this project demonstrates": "CountVectorizer (BoW) and TfidfVectorizer feature matrices"},
        {"Exam task": "3. Linguistic Analysis", "What this project demonstrates": "NLTK POS tagging and named-entity chunking"},
        {"Exam task": "4. Multiclass Classification", "What this project demonstrates": "Two trained models and predictions for unseen text"},
        {"Exam task": "5. Model Evaluation", "What this project demonstrates": "Accuracy, weighted precision/recall/F1, classification report, confusion matrix"},
        {"Exam task": "6. Model Deployment", "What this project demonstrates": "Interactive Streamlit prediction interface"},
    ]), use_container_width=True, hide_index=True)
    st.info(f"Best model selected from the held-out test set: **{artifacts['best_model_name']}** (selected by weighted F1).")

elif page == "1. Text Preprocessing":
    st.subheader("Task 1 — Text Preprocessing")
    sample = st.text_area(
        "Enter raw text",
        value=str(dataset.iloc[0]["text"]),
        height=180,
    )
    raw_tokens = tokenize(sample)
    cleaned = clean_text(sample)
    st.markdown("**Processing operations applied**")
    st.write("1. Lowercase conversion  →  2. HTML/URL/email/number removal with regular expressions  →  3. Punctuation and symbol removal  →  4. NLTK tokenization  →  5. English stop-word removal  →  6. WordNet lemmatization")
    left, right = st.columns(2)
    with left:
        st.markdown("**Original text**")
        st.text_area("Original", sample, height=220, disabled=True, label_visibility="collapsed")
        st.metric("Tokens before cleaning", len(raw_tokens))
    with right:
        st.markdown("**Preprocessed text**")
        st.text_area("Cleaned", cleaned, height=220, disabled=True, label_visibility="collapsed")
        st.metric("Tokens after cleaning", len(cleaned.split()))
    with st.expander("View token list"):
        st.write(raw_tokens)

elif page == "2. BoW & TF-IDF":
    st.subheader("Task 2 — Text Representation")
    st.write("The raw documents are preprocessed first. CountVectorizer represents each document using token counts (Bag of Words), while TfidfVectorizer scales token importance using term frequency and inverse document frequency.")
    count = st.slider("Number of sample articles", 2, 8, 4)
    max_features = st.slider("Maximum displayed vocabulary size", 10, 40, 20, step=5)
    sample_df = dataset.head(count)
    sample_clean = sample_df["text"].astype(str).map(clean_text).tolist()
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    bow = CountVectorizer(max_features=max_features)
    tfidf = TfidfVectorizer(max_features=max_features)
    bow_matrix = bow.fit_transform(sample_clean)
    tfidf_matrix = tfidf.fit_transform(sample_clean)
    st.markdown("**Bag of Words matrix (raw term counts)**")
    bow_frame = pd.DataFrame(bow_matrix.toarray(), columns=bow.get_feature_names_out(), index=[f"Article {i+1}" for i in range(count)])
    st.dataframe(bow_frame, use_container_width=True)
    st.caption(f"BoW matrix shape: {bow_matrix.shape[0]} documents × {bow_matrix.shape[1]} terms")
    st.markdown("**TF-IDF matrix (weighted term values)**")
    tfidf_frame = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out(), index=[f"Article {i+1}" for i in range(count)])
    st.dataframe(tfidf_frame.round(3), use_container_width=True)
    st.caption(f"TF-IDF matrix shape: {tfidf_matrix.shape[0]} documents × {tfidf_matrix.shape[1]} terms")

elif page == "3. POS Tagging & NER":
    st.subheader("Task 3 — Linguistic Analysis")
    sample = st.text_area(
        "Enter a sentence or short paragraph",
        value="The Bank of England announced a new policy in London on Monday.",
        height=130,
    )
    if st.button("Run POS tagging and NER", type="primary"):
        try:
            tags = pos_tag_text(sample)
            entities = named_entities(tags)
            st.markdown("**Part-of-Speech (POS) tags**")
            st.dataframe(pd.DataFrame(tags, columns=["Token", "POS tag"]), use_container_width=True, hide_index=True)
            st.markdown("**Named Entity Recognition (NER)**")
            if entities:
                st.dataframe(pd.DataFrame(entities), use_container_width=True, hide_index=True)
            else:
                st.write("No named entities were detected in this input.")
            with st.expander("How to interpret the results"):
                st.write("POS tagging assigns a grammatical label to each token (for example, NN = noun, NNP = proper noun, VB = verb, JJ = adjective). NER groups tokens into entity types such as PERSON, ORGANIZATION, and GPE (geopolitical entity).")
        except Exception as exc:
            st.error(str(exc))

elif page == "4. Multiclass Classification":
    st.subheader("Task 4 — Multiclass Text Classification")
    selected_model = st.selectbox("Choose a trained classification model", model_names, index=model_names.index(artifacts["best_model_name"]))
    model_bundle = artifacts["models"][selected_model]
    st.write(f"**Feature representation:** {model_bundle['feature_type']}  ")
    st.write(f"**Classifier:** {model_bundle['classifier'].__class__.__name__}")
    sample_text = st.text_area("Enter a new news article", "The company reported higher profits after a strong increase in online sales and international investment.", height=160)
    if st.button("Classify this text", type="primary"):
        processed = clean_text(sample_text)
        if not processed:
            st.warning("Please enter a longer text containing words.")
        else:
            vector = model_bundle["vectorizer"].transform([processed])
            prediction = model_bundle["classifier"].predict(vector)[0]
            st.success(f"Predicted category: {prediction.upper()}")
            if hasattr(model_bundle["classifier"], "predict_proba"):
                probs = model_bundle["classifier"].predict_proba(vector)[0]
                prob_df = pd.DataFrame({"Category": model_bundle["classifier"].classes_, "Model score": probs}).sort_values("Model score", ascending=False)
                st.markdown("**Class probabilities / model scores**")
                st.dataframe(prob_df.assign(**{"Model score": prob_df["Model score"].map(lambda x: f"{x:.1%}")}), use_container_width=True, hide_index=True)
                st.bar_chart(prob_df.set_index("Category"))
            st.caption("The input is preprocessed with the same NLTK steps used during training before it is vectorized and classified.")

elif page == "5. Model Evaluation":
    st.subheader("Task 5 — Model Evaluation")
    st.write("Evaluation uses a held-out, stratified 20% test set. The vectorizers are fitted only on training text to avoid vocabulary leakage from the test data.")
    comparison = pd.DataFrame([
        {"Model": name, "Accuracy": values["accuracy"], "Weighted precision": values["weighted_precision"], "Weighted recall": values["weighted_recall"], "Weighted F1": values["weighted_f1"]}
        for name, values in metrics.items()
    ]).set_index("Model")
    st.markdown("**Model comparison**")
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)
    st.bar_chart(comparison[["Accuracy", "Weighted F1"]])
    selected = st.selectbox("Detailed evaluation for", model_names, index=model_names.index(artifacts["best_model_name"]))
    detailed = metrics[selected]
    st.markdown("**Classification report**")
    report_df = pd.DataFrame(detailed["classification_report"]).T
    st.dataframe(report_df.round(3), use_container_width=True)
    st.markdown("**Confusion matrix**")
    cm_df = pd.DataFrame(detailed["confusion_matrix"], index=labels, columns=labels)
    st.dataframe(cm_df, use_container_width=True)
    st.caption("Rows represent actual classes; columns represent predicted classes. Larger diagonal values indicate correct classifications.")

elif page == "6. Live Deployment":
    st.subheader("Task 6 — Deployed Application")
    st.write("This is the interactive inference screen. Enter previously unseen news text and receive a category prediction from the selected trained model.")
    selected_model = st.selectbox("Model", model_names, index=model_names.index(artifacts["best_model_name"]), key="deployment_model")
    new_text = st.text_area("New text input", height=190, placeholder="Paste a news headline or article paragraph here...")
    if st.button("Predict category", type="primary"):
        bundle = artifacts["models"][selected_model]
        cleaned = clean_text(new_text)
        if len(cleaned.split()) < 3:
            st.warning("Please provide at least a few meaningful words for classification.")
        else:
            matrix = bundle["vectorizer"].transform([cleaned])
            result = bundle["classifier"].predict(matrix)[0]
            st.success(f"Application prediction: **{result.upper()}**")
            st.write("**Preprocessed input:**")
            st.code(cleaned)
            if hasattr(bundle["classifier"], "predict_proba"):
                scores = bundle["classifier"].predict_proba(matrix)[0]
                score_frame = pd.DataFrame({"Category": bundle["classifier"].classes_, "Confidence": scores}).sort_values("Confidence", ascending=False)
                st.bar_chart(score_frame.set_index("Category"))
    st.divider()
    st.markdown("**Deployment status**")
    st.write("The Streamlit interface is running with a locally loaded or automatically trained model. For a public URL, push this project to GitHub and deploy `app.py` through Streamlit Community Cloud; see `README.md`.")

st.divider()
st.caption("Academic NLP demonstration. Dataset article text is BBC-owned; see DATASET_NOTES.md for attribution and use notes.")
