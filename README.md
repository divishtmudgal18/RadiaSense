# RadiaSense — Explainable Diagnostic Imaging Assistant for X-Ray & MRI

[![CI](https://github.com/your-org/radiasense/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![React 18](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Vite-61dafb.svg)](frontend/package.json)

**RadiaSense** is an end-to-end, HIPAA-aligned, explainable AI clinical decision support workstation built for regional hospital imaging networks processing high daily volumes (**2,000+ Chest X-Rays** and **500+ Brain MRIs** across **15 imaging centers**).

It combines multi-label CNN/ViT pathology classification, **Grad-CAM** visual explainability, **Mask R-CNN** instance segmentation, **BioWordVec + AIMR-MediTell** structured radiology report generation, and **MedXpert-CAD** multi-agent orchestration with optional **Google Gemini 2.5 Flash** zero-shot VLM correlation.

---

## Architecture

```mermaid
flowchart LR
    A["Hospital PACS / DICOM (.dcm, PNG, JPG)"] --> B["AWS Lambda Preprocessor & HIPAA PHI Scrubber"]
    B --> C["S3 De-identified Bucket (KMS Encrypted)"]
    C --> D["MedXpert-CAD 6-Agent Orchestrator (FastAPI on EC2 GPU)"]
    D --> E["Classifier: ResNet50 / VGG16 / ViT-B/16"]
    D --> F["Explainability: Grad-CAM + Mask R-CNN"]
    D --> G["Zero-Shot VLM: Google Gemini 2.5 Flash"]
    E & F & G --> H["AIMR-MediTell + BioWordVec Report Decoder"]
    H --> I["SHA-256 Hash-Chained HIPAA Audit Log"]
    H --> J["React Radiology Workstation & Triage Dashboard"]
```

---

## Performance Targets & Progressive Roadmap

| Level | Architecture & Capabilities | Target Benchmark | Module |
| :--- | :--- | :--- | :--- |
| **Basic (Weeks 1–2)** | ResNet50 / VGG16 ImageNet transfer learning for binary normal vs. abnormal Chest X-Ray classification | **85–90% validation accuracy** | `models/classifier.py`, `training/trainer.py` |
| **Intermediate (Week 3)** | Multi-label 14-pathology classification, **Grad-CAM** heatmaps, and **Vision Transformer (ViT-B/16)** backbone | Multi-label AUROC + visual saliency | `models/classifier.py`, `models/gradcam.py` |
| **Advanced (Weeks 4–5)** | **Mask R-CNN** instance segmentation + **AIMR-MediTell** encoder-decoder with **BioWordVec** embeddings + **React/FastAPI** UI | **Dice > 95%**, **BLEU-4 > 0.41** (SOTA `0.415`) | `models/segmentation.py`, `models/report_generator.py` |
| **SOTA Upgrades** | **MedXpert-CAD** 6-agent pipeline + **Google Gemini 2.5 Flash** zero-shot tumor & rare-pathology verification | Zero-shot correlation + HIPAA audit chain | `agents/medxpert_cad.py`, `agents/vlm_gemini.py` |

---

## Repository Structure

```text
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff, pytest, Vite build, Docker check)
├── backend/src/radiasense/
│   ├── agents/                     # MedXpert-CAD multi-agent orchestrator & Gemini 2.5 Flash VLM
│   ├── api/                        # FastAPI app & framework-agnostic service facade
│   ├── compliance/                 # HIPAA Safe Harbor PHI scrubber & SHA-256 hash-chained audit log
│   ├── data/                       # DICOM ingestion, dataset loaders, synthetic phantom studies
│   ├── evaluation/                 # BLEU-4, Dice Similarity Coefficient, IoU, multi-label F1
│   ├── models/                     # ResNet50, VGG16, ViT, Grad-CAM, Mask R-CNN, AIMR-MediTell
│   └── training/                   # Supervised PyTorch training harness
├── frontend/                       # React 18 + Vite + Tailwind radiology workstation UI
├── infra/
│   ├── lambda/                     # AWS Lambda S3-triggered DICOM PHI preprocessor
│   └── terraform/                  # AWS S3 (KMS), Lambda, IAM, and GPU EC2 (g5.xlarge) IaC
├── tests/                          # Unit & integration test suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Local Backend (FastAPI)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .

cp .env.example .env
# Optional: set GEMINI_API_KEY in .env for live Gemini 2.5 Flash zero-shot VLM calls

uvicorn radiasense.api.main:app --reload --port 8000
```

Interactive API docs will be available at `http://localhost:8000/docs`.

### 2. Local Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Built-in synthetic Chest X-Ray and Brain MRI phantom studies are preloaded so you can test Grad-CAM overlays, Mask R-CNN bounding contours, structured reports, and the Triage & Compliance dashboard immediately.

### 3. Docker Compose (Full Stack)

```bash
docker compose up --build
```

---

## Supported Research Datasets

Dataset loaders in `backend/src/radiasense/data/datasets.py` support:
- **NIH ChestX-ray14** (112,000 images, 14 pathologies)
- **Brain Tumor MRI Dataset** (Kaggle — Glioma, Meningioma, Pituitary, No Tumor)
- **COVID-19 Radiography Database** (Kaggle)
- **Open-I Chest X-ray Dataset** (radiographic images paired with findings/impression reports)

---

## HIPAA Compliance & AWS Deployment

- **PHI Scrubbing (`compliance/hipaa.py`)**: Automatically removes/pseudonymizes Safe Harbor DICOM tags (`PatientName`, `PatientID`, `PatientBirthDate`, `AccessionNumber`, `InstitutionName`, private tags, etc.) into deterministic salted `RS-...` study tokens.
- **Tamper-Evident Audit Chain (`compliance/audit.py`)**: Appends SHA-256 hash-chained JSONL records (`prev_hash` -> `entry_hash`) verifiable via `GET /api/v1/audit-logs`.
- **AWS Infrastructure (`infra/`)**: Terraform + AWS Lambda (`infra/lambda/dicom_preprocessor.py`) for KMS-encrypted S3 DICOM quarantine -> Lambda de-identification -> GPU EC2 (`g5.xlarge`) inference.

---

## Running Tests

```bash
pytest
```

> **Clinical Disclaimer**: RadiaSense is a clinical decision support and research system. It is not a standalone cleared medical device; all findings require review and sign-off by a board-certified radiologist.
