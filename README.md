# CVPilot

An automated, AI-driven job-matching pipeline and interactive mock interview simulator. It analyzes a candidate's CV, scrapes and filters job postings from multiple remote platforms, and provides real-time voice-based mock interviews with feedback.

## Key Features

- **Multi-Source Job Scraping**: Fetches and processes jobs from multiple remote platforms in parallel.
- **Two-Stage Job Filtering**: Uses Hugging Face's MiniLM sentence-similarity endpoint for semantic ranking, followed by deep LLM analysis for precise alignment.
- **CV Optimization & Prep**: Identifies skills gaps and generates customized interview question banks based on target job roles.
- **Conversational Voice Interview Simulator**: Conducts speech-to-text (Whisper) and text-to-speech (Edge-TTS) enabled mock interviews with performance scoring.

## Architecture

The project is split into a Python backend pipeline and a FastAPI web application. The pipeline parses resumes, scrapes and processes job descriptions, runs semantic similarity filtering, and evaluates matches using LLMs. The FastAPI web server hosts the interactive dashboard, manages SSE (Server-Sent Events) communication, and runs local speech/audio generation APIs.

## Installation

1. Set up a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   source .venv/bin/activate  # On macOS/Linux
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and define the following variables:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   WEB3_CAREER_TOKEN=your_token
   HF_TOKEN=your_hugging_face_read_token
   ```

## How to Use

- **Start the Web Dashboard**:
  ```bash
  python main.py
  ```
  Open `http://127.0.0.1:8000` in your web browser.

- **Run the CLI Pipeline**:
  ```bash
  python main.py run
  ```
