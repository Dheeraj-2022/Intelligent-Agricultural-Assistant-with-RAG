"""Streamlit web interface tying together CV and RAG modules."""

from __future__ import annotations

from typing import List, Tuple

import streamlit as st
from PIL import Image

from cv_module import DiseaseClassifier, Prediction
from rag_module import Answer, RAGAssistant


@st.cache_resource(show_spinner=True)
def load_classifier() -> DiseaseClassifier:
    return DiseaseClassifier()


@st.cache_resource(show_spinner=True)
def load_assistant() -> RAGAssistant:
    return RAGAssistant()


def init_state() -> None:
    if "chat" not in st.session_state:
        st.session_state.chat: List[dict] = []
    if "latest_prediction" not in st.session_state:
        st.session_state.latest_prediction: Tuple[List[str], List[float]] | None = None


def render_predictions(preds: List[str], probs: List[float]) -> None:
    st.subheader("Predicted diseases")
    for label, prob in zip(preds, probs):
        nice = label.replace("_", " ").title()
        st.write(f"{nice}: {prob:.1%}")


def render_answer(answer: Answer) -> None:
    st.markdown(answer.text)
    if answer.citations:
        citations_text = ", ".join([f"[{idx}] {doc.title}" for idx, doc in answer.citations])
        st.caption(f"Sources: {citations_text}")


def add_turn(question: str, answer: Answer) -> None:
    st.session_state.chat.append({"role": "user", "text": question})
    st.session_state.chat.append({"role": "assistant", "text": answer.text, "citations": answer.citations})


def main() -> None:  # pragma: no cover
    st.set_page_config(page_title="Intelligent Agricultural Assistant", layout="wide")
    st.title("Intelligent Agricultural Assistant")
    st.write(
        "Upload a crop image for disease detection, then ask follow-up questions. "
        "Responses include citations from the knowledge base."
    )

    init_state()
    classifier = load_classifier()
    assistant = load_assistant()

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.header("Image Diagnosis")
        topk = st.slider("Number of predictions", min_value=1, max_value=5, value=3)
        uploaded_file = st.file_uploader("Upload a crop image (JPG/PNG)", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Uploaded Image", use_column_width=True)
                preds, probs = classifier.predict(image, topk=topk)
                st.session_state.latest_prediction = (preds, probs)
                render_predictions(preds, probs)

                if st.button("Ask for treatment based on top prediction"):
                    top_label = preds[0]
                    question = f"What are the symptoms and recommended management for {top_label.replace('_', ' ')}?"
                    try:
                        answer = assistant.ask(question)
                        add_turn(question, answer)
                        st.success("Treatment advice added to chat.")
                    except Exception as exc:  # pragma: no cover - runtime safety
                        st.error(f"Failed to query assistant: {exc}")
            except Exception as exc:  # pragma: no cover - user input errors
                st.error(f"Failed to process image: {exc}")

    with right_col:
        st.header("Chat with Assistant")
        for message in st.session_state.chat:
            prefix = "**You:**" if message["role"] == "user" else "**Assistant:**"
            st.markdown(f"{prefix} {message['text']}")
            if message.get("citations"):
                citations_text = ", ".join([f"[{idx}] {doc.title}" for idx, doc in message["citations"]])
                st.caption(f"Sources: {citations_text}")
            st.markdown("---")

        question = st.text_input("Ask a question", key="chat_input")
        if st.button("Send", key="send_question") and question:
            try:
                answer = assistant.ask(question)
                add_turn(question, answer)
                st.experimental_rerun()
            except Exception as exc:  # pragma: no cover - runtime safety
                st.error(f"Failed to generate answer: {exc}")


if __name__ == "__main__":
    main()
