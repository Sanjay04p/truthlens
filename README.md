# 🛡️ TruthLens AI

**An Edge-Optimized, Fault-Tolerant Multimodal Misinformation Detection Framework**

TruthLens AI is a unified, real-time verification platform capable of assessing the authenticity of **text claims**, **images**, and **videos**. Designed with an edge-first philosophy, it prioritizes local in-memory deep learning inference and semantic caching to eliminate cloud latency and operational costs, backed by fault-tolerant commercial API fallbacks for zero-downtime reliability.

## 🏗️ System Architecture

TruthLens AI routes multimodal inputs through an asynchronous **FastAPI** gateway into specialized, modular forensics pipelines:

1. **Text Verification Engine (Two-Tier RAG):**

   * **Tier 1 (Edge Cache):** Uses `SentenceTransformers` (`all-MiniLM-L6-v2`) and a local **FAISS** vector index for sub-50ms semantic matching of previously verified claims.

   * **Tier 2 (Live Retrieval & Reasoning):** On a cache miss, triggers live web scraping via **DuckDuckGo** and contextual extraction via **Groq LLM**, evaluating domain authority, source consensus, and stance alignment through a deterministic mathematical scoring algorithm.

2. **Vision Forensics Engine (Dual-Strategy):**

   * **Primary Edge Inference:** Executes a local Vision Transformer (`dima806/ai_vs_real_image_detection`) to detect synthetic diffusion/GAN pixel artifacts with zero API costs.

   * **Fault-Tolerant Fallback:** Automatically routes ambiguous predictions (confidence between 40% and 65%) to the **Sightengine GenAI API**.

3. **Video Forensics Engine (Spatiotemporal & Face-Crop Analysis):**

   * **Keyframe & Face Extraction:** Uses **OpenCV** to sample evenly spaced keyframes and **YuNet (`FaceDetectorYN`)** to localize and crop primary faces with boundary padding.

   * **Two-Model Split:** Evaluates full frames via the local ViT model (catching fully AI-generated videos like Sora/Runway) while running cropped faces through a dedicated face-forgery classifier (`dima806/deepfake_vs_real_image_detection`) to catch face-swap deepfakes. Tracks temporal variance (jitter) across frames and includes a Sightengine keyframe fallback.

## 📂 Project Structure

```
TruthLens-AI/
├── backend_server/
│   ├── pipelines/
│   │   ├── text_pipeline.py          # Two-Tier RAG (FAISS + DuckDuckGo + Groq)
│   │   ├── image_pipeline.py         # Dual-Strategy Image Forensics (ViT + Sightengine)
│   │   ├── video_pipeline.py         # OpenCV + YuNet + Dual-Model Video Forensics
│   │   └── image_data.py             # Image preprocessing & metadata utilities
│   ├── .env                          # API keys and environment configuration
│   ├── main.py                       # FastAPI application and routing endpoints
│   └── requirements.txt              # Python dependencies
├── frontend/                         # User interface (React / Vite)
├── test_data/                        # Sample datasets for evaluation
├── benchmark_image.py                # Latency and accuracy benchmarking for images
├── benchmark_text.py                 # Cache hit-rate and RAG benchmarking for text
└── README.md                         # Project documentation

```

## 🛠️ Tech Stack

* **Backend Framework:** Python 3.10+, FastAPI, Uvicorn, Pydantic

* **Deep Learning & CV:** PyTorch, Hugging Face `transformers`, `sentence-transformers`, `faiss-cpu`, OpenCV (`opencv-python-headless`), Pillow, NumPy

* **External APIs & Retrieval:** Groq API (OpenAI SDK), `duckduckgo-search`, Sightengine API

## ⚙️ Setup & Installation

### 1. Prerequisites

* **Python:** Version 3.10 or higher

* **Hardware:** Multi-core CPU with at least **8GB RAM** (16GB recommended for running local ViT and face-forgery models simultaneously in-memory). Optional CUDA-compatible GPU for accelerated inference.

* **API Keys:** A free or paid API key from [Groq](https://console.groq.com/) and optional credentials from [Sightengine](https://sightengine.com/) for commercial image/video fallbacks.

### 2. Clone the Repository & Create Virtual Environment

```
git clone https://github.com/yourusername/TruthLens-AI.git
cd TruthLens-AI

# Create and activate virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate

```

### 3. Install Dependencies

```
pip install -r backend_server/requirements.txt

```

*(Ensure `opencv-python-headless`, `transformers`, `torch`, `faiss-cpu`, `sentence-transformers`, `duckduckgo-search`, `fastapi`, `uvicorn`, `python-dotenv`, and `pillow` are installed.)*

### 4. Configure Environment Variables

Create a `.env` file inside the `backend_server/` directory and add your API credentials:

```
GROQ_API_KEY=your_groq_api_key_here
SIGHTENGINE_USER=your_sightengine_api_user
SIGHTENGINE_SECRET=your_sightengine_api_secret

```

*(Note: On first launch, Hugging Face models will automatically download and cache locally to `~/.cache/huggingface` for offline reuse on subsequent runs.)*

## 🚀 Running the Application

### Start the Backend Server

Navigate to the `backend_server` directory (or run from the root) and start Uvicorn:

```
cd backend_server
python main.py

```

*Alternatively, run with Uvicorn hot-reload:*

```
uvicorn backend_server.main:app --host 0.0.0.0 --port 8000 --reload

```

Once running, the API server is accessible at `http://localhost:8000`, and the interactive Swagger UI documentation is available at **`http://localhost:8000/docs`**.

## 📡 API Endpoints

### 1. Verify Text Claim

* **Endpoint:** `POST /verify-text`

* **Payload (`application/json`):**

  ```
  {
    "text": "The Eiffel Tower grows up to 15 cm taller during the summer due to thermal expansion."
  }
  
  ```

* **Response:** Returns the RAG tier used (`1` for FAISS cache, `2` for live search), verdict label, deterministic confidence score, mathematical breakdown, explanation, and cited web sources.

### 2. Verify Image Authenticity

* **Endpoint:** `POST /verify-image`

* **Payload (`multipart/form-data`):** `file` (JPEG, PNG, or WebP)

* **Response:** Returns the classification verdict (`REAL` vs. `AI-GENERATED`), confidence percentage, and execution strategy (Local Edge ViT vs. Sightengine Fallback).

### 3. Verify Video Authenticity (AI vs. Deepfake vs. Real)

* **Endpoint:** `POST /verify-video`

* **Payload (`multipart/form-data`):** `file` (MP4, AVI, MOV, or WebM)

* **Response:**

  ```
  {
    "verdict": "AI-GENERATED VIDEO",
    "confidence": 98.75,
    "strategy": "Tier 1: Dual Local Edge Models (ViT + Face Forgery)",
    "metrics": {
      "frames_analyzed": 8,
      "faces_detected": 0,
      "duration_seconds": 10.0,
      "total_video_frames": 240,
      "full_frame_synthetic_score": 98.75,
      "face_crop_synthetic_score": 0.0,
      "temporal_variance": 0.0064
    },
    "explanation": "Full-frame spatial analysis detected synthetic textures across 8 keyframes (Avg Top-3 Score: 98.75%)."
  }
  
  ```

## 🧪 Benchmarking

You can evaluate latency, cache hit ratios, and model accuracy using the included benchmark scripts:

```
python benchmark_text.py
python benchmark_image.py

```
