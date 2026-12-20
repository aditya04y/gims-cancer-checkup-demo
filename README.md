# GIMS Cancer Health Checkup — Multimodal Clinical AI Demo

Interactive Streamlit application showcasing:
1. **Evaluation & Overview**: Strict & Clinically Normalized Precision, Recall, F1-Score, and Accuracy comparing Sarvam AI audio extraction against few-shot VLM photo ground truth (`53` schema keys).
2. **Patient Multimodal Explorer**: Playable consultation audio (`AudioFiles_wav/`), `CLINICIAN`/`RESPONDENT` diarized turns, EXIF-normalized clinical form photo (with 4-band VLM crop toggle), filterable 53-key comparison table, and 1-click `.xlsx`/`.json` downloads.
3. **Live Audio Pipeline**: Upload any consultation audio/video (`.mp4`, `.mpeg`, `.m4a`, `.wav`, `.mp3`) for 16 kHz resampling -> Sarvam AI `saaras:v4` STT -> clinical role attribution -> `transcript2record` validation.
4. **Live Photo Document Understanding**: Upload any GIMS Cancer Health Checkup form photo for 4-band section-cropped few-shot extraction (`gpt-4.1-2025-04-14`).

## Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** and select this repository, branch `main`, main file path `streamlit_app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   SARVAM_API_KEY = "your-sarvam-key"
   OPENAI_API_KEY = "your-openai-key"
   ```
4. Click **Deploy**.
   - Tabs 1 and 2 work immediately using precomputed artifacts.
   - Tabs 3 and 4 require the configured `SARVAM_API_KEY` and `OPENAI_API_KEY` secrets.

## Local Run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
