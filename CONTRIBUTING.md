# Contributing to RadiaSense

Thank you for contributing to **RadiaSense — Explainable Diagnostic Imaging Assistant for X-Ray & MRI**.

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements-dev.txt
   pip install -e .
   ```
2. Install frontend dependencies:
   ```bash
   cd frontend
   npm install
   ```
3. Run tests and linters before opening a pull request:
   ```bash
   ruff check backend tests infra
   pytest
   ```

## Clinical & Compliance Guidelines

- Never commit real patient DICOM files, Protected Health Information (PHI), or clinical credentials.
- All new endpoints processing medical images must route through the HIPAA PHI scrubbing & hash-chained audit logger.
- Preserve clear "Clinical Decision Support Only — Not a Standalone Medical Device" disclaimers in UI and generated reports.
