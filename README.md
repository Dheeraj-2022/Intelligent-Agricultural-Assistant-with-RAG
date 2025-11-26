# Intelligent Agricultural Assistant with RAG

## Overview
An AI-powered assistant that pairs plant disease vision models with retrieval-augmented generation (RAG) to deliver grounded agronomic advice. Upload a crop image to detect likely diseases, then ask follow-up questions that cite evidence from a curated knowledge base.

## Features
- Crop image upload with top-k disease predictions and confidence scores
- Multi-turn conversational QA with retrieval-backed answers and explicit citations
- One-click follow-up to ask for treatment guidance based on the predicted disease
- Persistent vector index built from plain-text agronomy documents
- Streamlit web UI for rapid local deployment

## Tech Stack
- Python 3.8+
- PyTorch + torchvision (ResNet18 backbone)
- sentence-transformers + FAISS for embeddings and vector search
- Hugging Face text-to-text models for generation (default: `google/flan-t5-base`)
- Streamlit for the conversational web interface

## Repository Structure
```
agri-assistant/
+-- README.md
+-- requirements.txt
+-- data/
¦   +-- raw/
¦   +-- knowledge_base/
+-- models/
¦   +-- disease_model/
¦   +-- embeddings/
+-- src/
¦   +-- cv_module/
¦   +-- rag_module/
¦   +-- app.py
+-- notebooks/
```

## Installation
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows
# source .venv/bin/activate  # Linux/macOS
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage
1) Build or refresh the knowledge base index (optional; auto-builds on first run):
```bash
python -m src.rag_module.rag --build-index
```
2) Launch the web app:
```bash
streamlit run src/app.py
```
3) In the UI:
- Upload a crop image to get disease predictions and confidence scores.
- Click "Ask for treatment based on top prediction" to retrieve guidance for the top disease.
- Use the chat box for arbitrary farming questions; answers include source citations.

## Performance Notes
- Vision model: ResNet18 fine-tuned weights are expected at `models/disease_model/resnet18.pth`. If absent, ImageNet weights are used (lower accuracy but functional demo).
- Retrieval: FAISS inner-product search over sentence-transformer embeddings. Response latency is typically sub-second on CPU for the provided knowledge base.
- Generation: Default FLAN-T5-base; swap `llm_model_name` in `RAGAssistant` for larger/smaller models as needed.

## Dataset Information
- **PlantVillage** images (train/val folders) expected under `data/raw` for training. Example data is under `data/PlantVillage`.
- **Knowledge Base** consists of plain-text documents in `data/knowledge_base`. Add or edit files to expand coverage; rebuild the index afterwards.

## Development Tips
- Train a new classifier via `python -m src.cv_module.train --data_dir data/PlantVillage --epochs 10 --output models/disease_model/resnet18.pth`.
- Update dependencies in `requirements.txt` when swapping embedding or generation models.
