# 🚀 PatientTriage.ai — Deployment Guide

This guide covers deploying the **PatientTriage.ai** Streamlit web application to local environments, Docker containers, Streamlit Community Cloud, Hugging Face Spaces, and cloud PaaS providers.

---

## 💻 1. Local Deployment

### Prerequisites
- Python 3.9+ (Python 3.10 - 3.12 recommended)
- `pip` package manager

### Steps
```bash
# 1. Clone repository
git clone https://github.com/your-username/patienttriage-ai.git
cd patienttriage-ai

# 2. Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Launch Streamlit web application
streamlit run streamlit_app.py
```
The application will open automatically at `http://localhost:8501`.

---

## ☁️ 2. Streamlit Community Cloud (Recommended — Free & 1-Click)

Streamlit Community Cloud provides free, instant hosting directly from your GitHub repository:

1. Push your repository to GitHub:
   ```bash
   git add .
   git commit -m "Add Streamlit web app & deployment configurations"
   git push origin main
   ```
2. Navigate to [share.streamlit.io](https://share.streamlit.io/).
3. Click **"New app"**.
4. Select:
   - **Repository:** `your-username/patienttriage-ai`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
5. Click **"Deploy!"**.
6. Your app is live with a public URL (e.g. `https://patienttriage-ai.streamlit.app`)!

---

## 🤗 3. Hugging Face Spaces

1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/new-space).
2. Choose **Streamlit** as the Space SDK.
3. Push your repository files (`streamlit_app.py`, `requirements.txt`, `patienttriage/`, `.streamlit/`):
   ```bash
   git remote add space https://huggingface.co/spaces/your-username/patienttriage-ai
   git push space main
   ```
4. Hugging Face automatically installs dependencies and starts the app.

---

## 🐳 4. Docker Container Deployment

### Build & Run Container Locally
```bash
# Build Docker image
docker build -t patienttriage-ai:latest .

# Run container on port 8501
docker run -d -p 8501:8501 --name patienttriage patienttriage-ai:latest
```
Access the application at `http://localhost:8501`.

### Deploying Container to Google Cloud Run / AWS ECS / Render
```bash
# Tag for Google Container Registry / Artifact Registry
docker tag patienttriage-ai:latest gcr.io/your-project-id/patienttriage-ai:latest

# Push to registry
docker push gcr.io/your-project-id/patienttriage-ai:latest

# Deploy with Cloud Run
gcloud run deploy patienttriage-ai \
    --image gcr.io/your-project-id/patienttriage-ai:latest \
    --platform managed \
    --region us-central1 \
    --allow-unauthenticated \
    --port 8501
```

---

## 🌐 5. Render / Railway Deployment

### Render (Web Service)
1. Create a new **Web Service** on [Render](https://render.com/).
2. Connect your GitHub repository.
3. Configure:
   - **Environment:** `Python`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`
4. Click **Deploy Web Service**.

### Railway
1. Create a new project on [Railway.app](https://railway.app/).
2. Deploy from GitHub Repo. Railway will detect the `Procfile` and `requirements.txt` automatically.

---

## 🧪 6. Automated Testing & Verification

Run the complete integration and unit test suite before deploying to production:
```bash
python -m pytest tests/ -v
```

Expected output:
```
tests/test_triage.py::test_resolve_age_band PASSED                       [ 12%]
tests/test_triage.py::test_vital_severity_no_dilution PASSED             [ 25%]
tests/test_triage.py::test_shock_index PASSED                            [ 37%]
tests/test_triage.py::test_nlp_negation PASSED                           [ 50%]
tests/test_triage.py::test_fail_degraded_ingestion PASSED                [ 62%]
tests/test_triage.py::test_rule_layer_safety_floor PASSED                [ 75%]
tests/test_triage.py::test_audit_trail_and_override PASSED               [ 87%]
tests/test_triage.py::test_queue_deterioration_and_surge PASSED          [100%]
8 passed in 2.41s
```
