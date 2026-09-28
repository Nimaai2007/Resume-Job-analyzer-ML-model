# Job Trend Analyzer

An ML-first, offline-capable Resume Intelligence and Job Matching System.

## Features

- **Document Processing**: Parses PDF, DOCX, TXT, and image files. Automatically detects scanned PDFs and falls back to OCR.
- **NLP Extraction**: Extracts skills, experience, contact info, and education using a combination of regex, configurable skill dictionaries, and spaCy NER.
- **ML Matching**: Compares candidate profiles against a local job dataset using TF-IDF/SVD and LightGBM classification.
- **Explainability**: Identifies skill gaps and provides human-readable reasons for job match scores.
- **Offline First**: All ML inference and data processing runs locally without external API dependencies.

## Architecture

1. **Document Layer**: `app.document` (PyPDF, python-docx, Tesseract OCR)
2. **NLP Layer**: `app.nlp` (Regex, spaCy, Skill Dictionary)
3. **ML Layer**: `app.ml` (LightGBM, TF-IDF, Ranking)
4. **Service Layer**: `app.services` (Pipeline orchestration, Explanations, Skill Gaps)
5. **API Layer**: `app.api` (FastAPI routes)
6. **Frontend**: `app.static` (Vanilla JS dashboard)

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Optional dependencies for full features:*
   - `spacy` (for NER) + `python -m spacy download en_core_web_sm`
   - `pytesseract` + `Pillow` (for OCR)
   - `PyMuPDF` (for scanned PDF support)

2. **Configure environment**:
   ```bash
   cp .env.example .env
   ```
   (No API keys are required for core operation.)

3. **Train the matching model**:
   ```bash
   python training/train_models.py
   ```

4. **Run the API server**:
   ```bash
   uvicorn app.main:app --reload
   ```

## API Endpoints

- `POST /api/analyze` - Upload a resume (multipart/form-data) for analysis and matching.
- `GET /api/roles` - List available job roles in the dataset.
- `GET /api/skills` - List skills available in the dictionary.
- `GET /api/health` - Check API status.

## Training Pipeline

The training pipeline (`training/train_models.py`) uses a synthetic bootstrap mechanism (or a provided CSV) to train multiple models:
- Logistic Regression (baseline)
- Random Forest
- AdaBoost
- XGBoost (if installed)
- LightGBM

It automatically evaluates them on a validation set and saves the best performing model (by F1 score) to `models/matcher.joblib`.
