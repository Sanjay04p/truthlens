# TruthLens AI

TruthLens AI is a multimodal verification application for checking text claims and uploaded images or videos. It consists of a FastAPI backend that runs the verification pipelines and a React/Vite frontend that provides the browser interface.

## Project structure

```text
.
|-- TruthLens-AI/
|   `-- backend_server/
|       |-- main.py
|       |-- pipelines/
|       `-- requirements.txt
|-- frontend/
|   |-- src/
|   |-- package.json
|   `-- .env.example
|-- benchmark_image.py
|-- benchmark_text.py
`-- README.md
```

## Prerequisites

Install the following before setting up the project:

- Python 3.10 or newer
- Node.js 18 or newer and npm
- Git
- At least 8 GB of RAM; 16 GB is recommended because the backend loads machine-learning models
- A CUDA-capable GPU is optional. The application can run on CPU, but model startup and inference will be slower.

The backend downloads model files from Hugging Face on first startup. Make sure the machine has internet access and enough disk space for the model cache.

## Setup

Complete the backend and frontend setup before starting either service.

### 1. Clone the repository

```bash
git clone <repository-url>
cd truthlens
```

If the repository was downloaded as an archive, open a terminal in the directory that contains `frontend/` and `TruthLens-AI/`.

### 2. Set up the backend

Create and activate a Python virtual environment from the repository root:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Install the backend dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r TruthLens-AI/backend_server/requirements.txt
```

Create `TruthLens-AI/backend_server/.env` with the credentials used by the verification pipelines:

```dotenv
GROQ_API_KEY=your_groq_api_key
HF_API_TOKEN=your_huggingface_token
SIGHTENGINE_USER=your_sightengine_user
SIGHTENGINE_SECRET=your_sightengine_secret

# Optional model overrides
# GROQ_MODEL_ID=openai/gpt-oss-20b
# HF_MODEL_ID=openai/gpt-oss-20b
```

Get credentials from [Groq](https://console.groq.com/), [Hugging Face](https://huggingface.co/settings/tokens), and [Sightengine](https://sightengine.com/), as applicable. The Hugging Face token is used for hosted inference/model access. Sightengine credentials are used for the fallback image and video analysis paths.

Do not commit `.env` files or API keys. The repository ignores environment files by default.

### 3. Set up the frontend

In a second terminal, from the repository root, install the JavaScript dependencies:

```bash
cd frontend
npm install
```

Create `frontend/.env` from the example file:

```bash
cp .env.example .env
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

The default frontend configuration is:

```dotenv
VITE_API_BASE_URL=http://localhost:8000
```

Change `VITE_API_BASE_URL` if the backend is running on another host or port. Vite reads this value when the development server starts, so restart the frontend after changing it.

## Run locally

Run the backend and frontend in separate terminals.

### Terminal 1: backend

From the repository root, activate the virtual environment and start FastAPI:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
cd TruthLens-AI/backend_server
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The backend is available at `http://localhost:8000`. Open `http://localhost:8000/docs` for the interactive API documentation.

The backend initializes the text and image engines during startup. The first launch may take several minutes while model files are downloaded and cached.

### Terminal 2: frontend

From the repository root:

```bash
cd frontend
npm run dev
```

Open the URL printed by Vite, normally `http://localhost:5173`.

The frontend sends requests to the backend configured by `VITE_API_BASE_URL`. The backend already allows requests from the default Vite origins `http://localhost:5173` and `http://127.0.0.1:5173`.

## Verify the setup

Check that the backend responds before opening the frontend:

```bash
curl http://localhost:8000/docs
```

You can also use the Swagger UI at `http://localhost:8000/docs` to try the endpoints:

- `POST /verify-text` accepts JSON such as `{ "text": "The Eiffel Tower grows taller in summer." }`.
- `POST /verify-image` accepts an image upload in the `file` form field. Supported formats are JPEG, PNG, and WebP.
- `POST /verify-video` accepts a video upload in the `file` form field. Supported formats are MP4, MOV, WebM, and AVI.

## Frontend production build

Build the frontend and serve the generated files with any static web server:

```bash
cd frontend
npm run build
npm run preview
```

If the backend is not at `http://localhost:8000`, set `VITE_API_BASE_URL` in `frontend/.env` before running `npm run build`.

## Benchmarks

The benchmark scripts are run from the repository root with the backend environment active:

```bash
python benchmark_text.py
python benchmark_image.py
```

## Troubleshooting

### `ModuleNotFoundError` when starting the backend

Make sure the virtual environment is active and dependencies were installed with:

```bash
python -m pip install -r TruthLens-AI/backend_server/requirements.txt
```

Start Uvicorn from `TruthLens-AI/backend_server` using `python -m uvicorn main:app ...`. Starting `backend_server.main:app` from the repository root can fail because the backend imports its `pipelines` package as a local module.

### The frontend cannot connect to the API

Confirm that the backend is running on port 8000, that `frontend/.env` contains the correct `VITE_API_BASE_URL`, and that the frontend dev server was restarted after changing the file.

### Model or API errors

Check that the required keys are present in `TruthLens-AI/backend_server/.env`. The first model request may also require internet access and additional time for Hugging Face downloads.
