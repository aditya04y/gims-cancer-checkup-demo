"""
process_audio_dataset.py
========================
End-to-end Clinical Audio Processing, Sarvam AI Speech-to-Text (saaras:v4),
and Clinical Role Diarization Pipeline for Hindi/Hinglish Consultations.

Pipeline stages:
1. Ingests audio/video consultations from AudioFiles/ (or Kaggle dataset path)
2. Converts and resamples audio to 16 kHz mono 16-bit PCM WAV via ffmpeg (with PyAV fallback)
3. Performs Batch Speech-to-Text + acoustic speaker diarization via Sarvam AI API (saaras:v4)
4. Maps acoustic speaker segments to uppercase CLINICIAN / RESPONDENT roles
5. Serializes raw transcripts, Sarvam diarized JSONs, readable TXTs, JSONs, and all_audio_diarized.jsonl
"""

import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

try:
    import av
except ImportError:
    av = None
from openai import OpenAI

try:
    from sarvamai import SarvamAI
except ImportError:
    SarvamAI = None  # Handled gracefully or installed in notebook setup


# ---------------------------------------------------------------------
# Configuration & API Keys
# ---------------------------------------------------------------------
# Paste your Sarvam API key below when ready (or export SARVAM_API_KEY env var / Kaggle Secret):
MANUAL_SARVAM_API_KEY = ""
MANUAL_OPENAI_API_KEY = ""

DEFAULT_OPENAI_FALLBACK = ""

# Sarvam Speech-to-Text Configuration
SARVAM_MODEL = "saaras:v4"       # Latest Indic + English model (supports keyterms)
SARVAM_LANGUAGE = "hi-IN"        # Primary Hindi consultation language
SARVAM_MODE = "codemix"          # 'codemix' (Hindi Devanagari + English terms in Latin) | 'transcribe' (all Devanagari) | 'verbatim'
SARVAM_WITH_DIARIZATION = True   # Acoustic speaker separation via Batch API
SARVAM_NUM_SPEAKERS = 2          # Two-party consultation: CLINICIAN & RESPONDENT
SARVAM_BATCH_LIMIT = 20          # Sarvam Batch API max files per job
# Disabled Hindi keyterms by default: saaras:v4 already handles Hindi+English medical terms natively,
# whereas explicit Hindi keyterms can leak during silent/noisy gaps.
SARVAM_KEYTERMS: List[str] = []

# Diarization Role Attribution LLM Backend: 'openai' (gpt-4.1-mini-2025-04-14) or 'sarvam' (sarvam-105b)
DIARIZATION_BACKEND = "openai"

AUDIO_DIR = "AudioFiles" if os.path.exists("AudioFiles") else "/kaggle/input/datasets/sumanroyiisc/datacollector"
WAV_TEMP_DIR = "AudioFiles_wav"
OUTPUT_DIR = "dataset_diarized_output"
SCHEMA_CANDIDATES = [
    "cancer_checkup_schema.json",
    "vendor/transcript2record/examples/cancer_checkup_schema.json",
    "/kaggle/input/cancer-checkup-schema/cancer_checkup_schema.json",
]
TRANSCRIPT2RECORD_CANDIDATES = [
    "vendor/transcript2record",
    "transcript2record",
    "/kaggle/input/transcript2record",
]
SUPPORTED_EXTENSIONS = {".mp4", ".mpeg", ".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg"}


def resolve_secret(secret_name: str, manual_value: str = "", default_value: str = "") -> str:
    """Resolve an API key from explicit override, environment, Streamlit Secrets, .env, or Kaggle Secrets."""
    if manual_value and not manual_value.startswith("YOUR_"):
        return manual_value.strip()
    env_val = os.getenv(secret_name, "").strip()
    if env_val and not env_val.startswith("YOUR_"):
        return env_val
    try:
        import streamlit as st
        if secret_name in st.secrets:
            st_val = str(st.secrets[secret_name]).strip()
            if st_val and not st_val.startswith("YOUR_"):
                os.environ[secret_name] = st_val
                return st_val
    except Exception:
        pass
    if os.path.exists(".env"):
        try:
            with open(".env", "r", encoding="utf-8") as ef:
                for raw_line in ef:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == secret_name:
                        cleaned = v.strip().strip('"').strip("'")
                        if cleaned and not cleaned.startswith("YOUR_"):
                            os.environ[secret_name] = cleaned
                            return cleaned
        except Exception:
            pass
    try:
        from kaggle_secrets import UserSecretsClient
        kaggle_val = UserSecretsClient().get_secret(secret_name)
        if kaggle_val:
            return kaggle_val.strip()
    except Exception:
        pass
    return default_value


class LLMChatAdapter:
    """Unified chat completion wrapper supporting both OpenAI and Sarvam chat clients."""

    def __init__(self, provider: str, client: Any, model: str):
        self.provider = provider
        self.client = client
        self.model = model

    def __call__(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 8192,
        eos_token_id: Any = None,
        do_sample: bool = True,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repetition_penalty: Any = None,
    ) -> List[Dict[str, Any]]:
        if self.provider == "openai":
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        elif self.provider == "sarvam":
            completion = self.client.chat.completions(
                model=self.model,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

        text = (completion.choices[0].message.content or "").strip()
        return [{"generated_text": list(messages) + [{"role": "assistant", "content": text}]}]


def build_clients(
    manual_sarvam_key: str = MANUAL_SARVAM_API_KEY,
    manual_openai_key: str = MANUAL_OPENAI_API_KEY,
    diarization_backend: str = DIARIZATION_BACKEND,
):
    """Initialize Sarvam AI client and diarization LLM pipeline."""
    sarvam_key = resolve_secret("SARVAM_API_KEY", manual_sarvam_key)
    openai_key = resolve_secret("OPENAI_API_KEY", manual_openai_key, DEFAULT_OPENAI_FALLBACK)

    s_client = None
    if sarvam_key and SarvamAI is not None:
        s_client = SarvamAI(api_subscription_key=sarvam_key)
        print("[Sarvam] Initialized SarvamAI client.")
    elif not sarvam_key:
        print(
            "[Sarvam] Waiting for SARVAM_API_KEY. Set MANUAL_SARVAM_API_KEY, "
            "env var SARVAM_API_KEY, or Kaggle Secret 'SARVAM_API_KEY' before running ASR."
        )

    o_client = OpenAI(api_key=openai_key) if openai_key else None

    if diarization_backend == "sarvam" or (diarization_backend == "openai" and o_client is None and s_client is not None):
        llm = LLMChatAdapter("sarvam", s_client, "sarvam-105b") if s_client is not None else None
    else:
        llm = LLMChatAdapter("openai", o_client, "gpt-4.1-mini-2025-04-14") if o_client is not None else None

    return s_client, o_client, llm


# ---------------------------------------------------------------------
# Audio Preprocessing Utility (16 kHz Mono PCM WAV)
# ---------------------------------------------------------------------
def prepare_wav_16k_mono(input_path: str, output_wav_path: str) -> str:
    """Convert any audio/video container into 16 kHz mono 16-bit PCM WAV for Sarvam STT."""
    if os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 10000:
        return output_wav_path

    os.makedirs(os.path.dirname(os.path.abspath(output_wav_path)), exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-i", input_path,
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            output_wav_path,
        ]
        subprocess.run(cmd, check=True)
        return output_wav_path

    # Pure-Python fallback via PyAV if ffmpeg binary is unavailable
    if av is None:
        raise RuntimeError("Audio conversion requires either `ffmpeg` on PATH or the `av` (PyAV) package.")
    container = av.open(input_path)
    if not container.streams.audio:
        raise ValueError(f"No audio stream found in {input_path}")

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with wave.open(output_wav_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        for frame in container.decode(audio=0):
            for r_frame in resampler.resample(frame):
                wav_file.writeframes(r_frame.to_ndarray().tobytes())
    return output_wav_path


def get_wav_duration_seconds(wav_path: str) -> float:
    """Read exact audio duration in seconds from a PCM WAV header."""
    try:
        with wave.open(wav_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 2) if rate else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------
# Sarvam AI Batch Speech-to-Text Engine (saaras:v4 + Diarization)
# ---------------------------------------------------------------------
def format_diarized_entries(entries: List[Dict[str, Any]]) -> str:
    """Merge consecutive entries from the same speaker into clean speaker-labeled lines."""
    if not entries:
        return ""

    merged: List[Dict[str, str]] = []
    for entry in entries:
        spk = str(entry.get("speaker_id", "0")).strip()
        txt = str(entry.get("transcript", "")).strip()
        if not txt:
            continue
        if merged and merged[-1]["speaker_id"] == spk:
            merged[-1]["text"] += " " + txt
        else:
            merged.append({"speaker_id": spk, "text": txt})

    return "\n".join(f"SPEAKER_{item['speaker_id']}: {item['text']}" for item in merged)


def parse_sarvam_stt_json(
    json_path: str,
    original_audio_path: str,
    wav_path: str,
    fallback_language: str = SARVAM_LANGUAGE,
) -> Dict[str, Any]:
    """Parse a downloaded Sarvam Batch STT JSON response into standardized fields."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = str(data.get("transcript", "")).strip()
    diarized_obj = data.get("diarized_transcript") or {}
    entries = diarized_obj.get("entries") or []
    timestamps = data.get("timestamps") or {}
    metrics = data.get("metrics") or {}
    duration = float(metrics.get("audio_duration") or 0.0)
    if duration <= 0.0:
        duration = get_wav_duration_seconds(wav_path)

    speaker_tagged = format_diarized_entries(entries)
    if not transcript and entries:
        transcript = " ".join(str(e.get("transcript", "")).strip() for e in entries if e.get("transcript"))

    return {
        "audio_file": original_audio_path,
        "wav_file": wav_path,
        "duration_seconds": round(duration, 2),
        "language_code": data.get("language_code") or fallback_language,
        "transcript": transcript,
        "diarized_entries": entries,
        "speaker_tagged_transcript": speaker_tagged,
        "timestamps": timestamps,
        "sarvam_metrics": metrics,
        "raw_sarvam_response": data,
    }


def batch_audio2transcript_agent(
    audio_paths: List[str],
    sarvam_client: Any = None,
    wav_dir: str = WAV_TEMP_DIR,
    sarvam_json_dir: Optional[str] = None,
    model: str = SARVAM_MODEL,
    mode: str = SARVAM_MODE,
    language_code: str = SARVAM_LANGUAGE,
    with_diarization: bool = SARVAM_WITH_DIARIZATION,
    num_speakers: Optional[int] = SARVAM_NUM_SPEAKERS,
    keyterms: Optional[List[str]] = None,
    poll_interval: int = 5,
    timeout: int = 600,
) -> List[Dict[str, Any]]:
    """
    Transcribe and acoustically diarize one or more audio/video files using Sarvam AI Batch STT.

    Automatically converts inputs to 16 kHz mono WAV, chunks into batches of <= 20 files,
    polls completion, verifies file-level results, and returns aligned parsed results.
    """
    sarvam_client = sarvam_client or globals().get("sarvam_client")
    if sarvam_client is None:
        raise ValueError(
            "SarvamAI client is not initialized. Set MANUAL_SARVAM_API_KEY, env var SARVAM_API_KEY, "
            "or Kaggle Secret 'SARVAM_API_KEY' and re-run API setup."
        )

    if not audio_paths:
        return []

    os.makedirs(wav_dir, exist_ok=True)
    if sarvam_json_dir is None:
        sarvam_json_dir = os.path.join(wav_dir, "sarvam_raw_json")
    os.makedirs(sarvam_json_dir, exist_ok=True)

    active_keyterms = SARVAM_KEYTERMS if keyterms is None else keyterms

    # Convert every consultation file to unique 16 kHz mono WAV
    prepared_items = []
    seen_wav_names = set()
    for src_path in audio_paths:
        base_stem = os.path.splitext(os.path.basename(src_path))[0].replace(".m4a", "").replace(".mp4", "")
        wav_name = f"{base_stem}.wav"
        if wav_name in seen_wav_names:
            wav_name = f"{base_stem}_{len(seen_wav_names)}.wav"
        seen_wav_names.add(wav_name)

        wav_path = os.path.join(wav_dir, wav_name)
        print(f"  [Audio] Preparing 16kHz mono WAV: {os.path.basename(src_path)} -> {wav_name}")
        prepare_wav_16k_mono(src_path, wav_path)
        prepared_items.append({"src": src_path, "wav": wav_path, "wav_name": wav_name, "stem": base_stem})

    results_by_wav = {}
    for start_idx in range(0, len(prepared_items), SARVAM_BATCH_LIMIT):
        chunk = prepared_items[start_idx:start_idx + SARVAM_BATCH_LIMIT]
        chunk_wavs = [item["wav"] for item in chunk]

        job_kwargs: Dict[str, Any] = {
            "model": model,
            "mode": mode,
            "language_code": language_code,
            "with_diarization": with_diarization,
            "with_timestamps": True,
        }
        if with_diarization and num_speakers:
            job_kwargs["num_speakers"] = num_speakers
        if active_keyterms and model == "saaras:v4":
            job_kwargs["keyterms"] = active_keyterms[:50]

        print(f"  [Sarvam STT] Creating batch job ({model}, mode={mode}, diarization={with_diarization}, files={len(chunk_wavs)})...")
        t0 = time.time()
        job = sarvam_client.speech_to_text_job.create_job(**job_kwargs)
        print(f"  [Sarvam STT] Job ID: {job.job_id} | Uploading {len(chunk_wavs)} WAV file(s)...")
        for attempt in range(1, 4):
            try:
                job.upload_files(file_paths=chunk_wavs, timeout=300.0)
                break
            except Exception as up_err:
                if attempt == 3:
                    raise
                print(f"  [Sarvam STT] Upload retry {attempt}/3 after: {up_err}")
                time.sleep(2 * attempt)
        job.start()

        print(f"  [Sarvam STT] Waiting for Sarvam batch transcription...")
        job.wait_until_complete(poll_interval=poll_interval, timeout=timeout)

        file_results = job.get_file_results()
        failed_files = file_results.get("failed", [])
        if failed_files:
            raise RuntimeError(f"Sarvam Batch STT failed for files: {failed_files}")

        # Download with extended 60s timeout & retries to avoid httpx default 5s TLS handshake timeouts
        for attempt in range(1, 5):
            try:
                if hasattr(job, "_client") and hasattr(job, "get_output_mappings"):
                    import urllib.request
                    mappings = job.get_output_mappings()
                    file_names = [m["output_file"] for m in mappings]
                    links = job._client.get_download_links(job_id=job.job_id, files=file_names)
                    for m in mappings:
                        out_url = links.download_urls[m["output_file"]].file_url
                        out_path = os.path.join(sarvam_json_dir, f"{m['input_file']}.json")
                        with urllib.request.urlopen(out_url, timeout=60) as resp:
                            with open(out_path, "wb") as out_f:
                                out_f.write(resp.read())
                else:
                    job.download_outputs(output_dir=sarvam_json_dir)
                break
            except Exception as dl_err:
                if attempt == 4:
                    raise
                print(f"  [Sarvam STT] Download retry {attempt}/4 after: {dl_err}")
                time.sleep(2 * attempt)

        print(f"  [Sarvam STT] Batch completed in {time.time() - t0:.1f}s.")

        for item in chunk:
            candidate_paths = [
                os.path.join(sarvam_json_dir, f"{item['wav_name']}.json"),
                os.path.join(sarvam_json_dir, f"{item['stem']}.json"),
            ]
            out_json = next((p for p in candidate_paths if os.path.exists(p)), None)
            if out_json is None:
                raise FileNotFoundError(
                    f"Expected Sarvam output JSON not found for {item['wav_name']} in {sarvam_json_dir}"
                )
            results_by_wav[item["wav"]] = parse_sarvam_stt_json(
                json_path=out_json,
                original_audio_path=item["src"],
                wav_path=item["wav"],
                fallback_language=language_code,
            )

    return [results_by_wav[item["wav"]] for item in prepared_items]


def audio2transcript_agent(
    audio_path: str,
    sarvam_client: Any = None,
    wav_dir: str = WAV_TEMP_DIR,
    **kwargs,
) -> Dict[str, Any]:
    """Transcribe a single audio/video consultation using the unified Sarvam Batch STT engine."""
    return batch_audio2transcript_agent(
        audio_paths=[audio_path],
        sarvam_client=sarvam_client,
        wav_dir=wav_dir,
        **kwargs,
    )[0]


# ---------------------------------------------------------------------
# Diarization Agent (CLINICIAN / RESPONDENT + 4-Stage JSON Deserializer)
# ---------------------------------------------------------------------
def _extract_first_json_object(text: str) -> str:
    """Recover the outermost balanced JSON object/array if conversational prose surrounds it."""
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return text[start:]


def parse_llm_json_response(response: str) -> Any:
    """Four-stage fault-tolerant JSON deserializer for messy Hindi/Hinglish LLM outputs."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", response.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        parsed = json.loads(_extract_first_json_object(cleaned), strict=False)
    if isinstance(parsed, list) and len(parsed) > 0:
        parsed = parsed[0]
    return parsed


def diarization_agent(
    transcript: str,
    llm_pipeline: Any = None,
    diarized_entries: Optional[List[Dict[str, Any]]] = None,
    terminators: Any = None,
    max_new_tokens: int = 8192,
    temperature: float = 0.1,
    top_p: float = 0.9,
) -> Dict[str, Any]:
    """
    Assign uppercase CLINICIAN / RESPONDENT speaker labels to an ASR transcript.

    Uses Sarvam acoustic segments as soft turn boundaries, splits merged Q&A turns,
    and resolves CLINICIAN vs RESPONDENT strictly from clinical dialogue context.
    """
    llm_pipeline = llm_pipeline or globals().get("pipeline_8b_instruct") or globals().get("pipeline_llm")
    if llm_pipeline is None:
        raise ValueError("Diarization LLM pipeline is not initialized (provide OpenAI or Sarvam API key).")

    acoustic_transcript = format_diarized_entries(diarized_entries or [])
    input_conversation = acoustic_transcript if acoustic_transcript else transcript

    system_prompt = (
        "You are an expert clinical conversation diarizer for Hindi and Hinglish doctor-patient "
        "consultations. Output valid JSON strictly adhering to the requested schema."
    )

    user_prompt_template = """
You are given a two-party medical screening consultation generated by Sarvam AI ASR.
Lines prefixed with SPEAKER_0 / SPEAKER_1 are noisy acoustic clusters and MAY contain:
1) Rapid question+answer pairs merged into one SPEAKER block (for example: "आपका नाम क्या है? काजल। उम्र क्या होगा? 26 साल।"), OR "नहीं"/"हाँ" attached at the end of a question.
2) Mid-call acoustic speaker swaps where SPEAKER_0 and SPEAKER_1 flip roles temporarily.

Critical Rules:
- ALWAYS assign roles by clinical semantics, NOT blindly trusting SPEAKER_0 vs SPEAKER_1:
  * CLINICIAN: Asks questions (name, age, DOB, education, occupation, marital status, address, phone, income, insurance, weight, height, diseases, cancer screening, family history, tobacco/alcohol, diet, exercise, symptoms, mouth/oral exam) or gives closing thanks.
  * RESPONDENT: Supplies answers (name, numbers, city, phone digits, 'नहीं', 'हाँ', 'शाकाहारी', symptoms, duration).
- ALWAYS split merged question-and-answer sentences inside a single segment into separate alternating CLINICIAN and RESPONDENT turns!
- Preserve ALL original Hindi and English words verbatim. Do NOT drop answers or add extra words. Do NOT emit SPEAKER_0 or SPEAKER_1.

Return strictly a valid JSON object matching this schema:
{
    "text": "<newline-separated turns with 'CLINICIAN: ...\\nRESPONDENT: ...'>",
    "turns": [
        {"speaker": "CLINICIAN", "text": "<utterance>"},
        {"speaker": "RESPONDENT", "text": "<utterance>"}
    ]
}

Medical Conversation:
__CONVERSATION__
"""

    sample_input = (
        "SPEAKER_0: आपका नाम क्या है? काजल। उम्र क्या होगा? 26 साल। कितना पढ़ी हैं B.Sc. Nursing?\n"
        "SPEAKER_1: Occupation Care Nursing Officer.\n"
        "SPEAKER_0: शराब भी कभी नहीं पी।\n"
        "SPEAKER_1: exercise वगैरह daily करती हैं कभी-कभी।\n"
        "SPEAKER_0: Daily."
    )

    sample_output = json.dumps({
        "text": (
            "CLINICIAN: आपका नाम क्या है?\n"
            "RESPONDENT: काजल।\n"
            "CLINICIAN: उम्र क्या होगा?\n"
            "RESPONDENT: 26 साल।\n"
            "CLINICIAN: कितना पढ़ी हैं?\n"
            "RESPONDENT: B.Sc. Nursing.\n"
            "CLINICIAN: Occupation क्या है?\n"
            "RESPONDENT: Nursing Officer.\n"
            "RESPONDENT: शराब भी कभी नहीं पी।\n"
            "CLINICIAN: exercise वगैरह daily करती हैं, कभी-कभी?\n"
            "RESPONDENT: Daily."
        ),
        "turns": [
            {"speaker": "CLINICIAN", "text": "आपका नाम क्या है?"},
            {"speaker": "RESPONDENT", "text": "काजल।"},
            {"speaker": "CLINICIAN", "text": "उम्र क्या होगा?"},
            {"speaker": "RESPONDENT", "text": "26 साल।"},
            {"speaker": "CLINICIAN", "text": "कितना पढ़ी हैं?"},
            {"speaker": "RESPONDENT", "text": "B.Sc. Nursing."},
            {"speaker": "CLINICIAN", "text": "Occupation क्या है?"},
            {"speaker": "RESPONDENT", "text": "Nursing Officer."},
            {"speaker": "RESPONDENT", "text": "शराब भी कभी नहीं पी।"},
            {"speaker": "CLINICIAN", "text": "exercise वगैरह daily करती हैं, कभी-कभी?"},
            {"speaker": "RESPONDENT", "text": "Daily."},
        ],
    }, ensure_ascii=False)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_template.replace("__CONVERSATION__", sample_input)},
        {"role": "assistant", "content": sample_output},
        {"role": "user", "content": user_prompt_template.replace("__CONVERSATION__", input_conversation)},
    ]

    outputs = llm_pipeline(
        messages,
        max_new_tokens=max_new_tokens,
        eos_token_id=terminators,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )

    response = outputs[0]["generated_text"][-1]["content"].strip()

    try:
        parsed = parse_llm_json_response(response)
        full_text = parsed.get("text", "")
        turns = parsed.get("turns", [])

        if not turns and full_text:
            turns = []
            for line in full_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                match = re.match(r"^(Clinician|Respondent|Doctor|Patient|डॉक्टर|मरीज़):\s*(.*)", line, re.IGNORECASE)
                if match:
                    spk_raw = match.group(1).lower()
                    spk = "CLINICIAN" if any(k in spk_raw for k in ["clinician", "doctor", "डॉक्टर"]) else "RESPONDENT"
                    turns.append({"speaker": spk, "text": match.group(2).strip()})
                else:
                    turns.append({"speaker": "RESPONDENT", "text": line})
        else:
            for turn in turns:
                spk_raw = str(turn.get("speaker", "")).lower()
                if any(k in spk_raw for k in ["clinician", "doctor", "doc", "dr"]):
                    turn["speaker"] = "CLINICIAN"
                elif any(k in spk_raw for k in ["respondent", "patient", "pt"]):
                    turn["speaker"] = "RESPONDENT"
                else:
                    turn["speaker"] = str(turn.get("speaker", "RESPONDENT")).upper()

        if turns:
            full_text = "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)
        elif full_text:
            full_text = re.sub(r"(?im)^\s*(doctor|clinician)\s*:", "CLINICIAN:", full_text)
            full_text = re.sub(r"(?im)^\s*(patient|respondent)\s*:", "RESPONDENT:", full_text)

        return {"text": full_text, "turns": turns}
    except Exception as e:
        raise RuntimeError(f"Unable to parse diarization response.\n\nLLM Output:\n{response}\n\nError: {e}")


# ---------------------------------------------------------------------
# Structured Form Extraction (cancer_checkup_schema.json + transcript2record)
# ---------------------------------------------------------------------
def resolve_existing_path(candidates: List[str]) -> Optional[str]:
    """Return the first existing filesystem path from candidate locations."""
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return None


def llm_refine_needs_review_fields(
    record: Dict[str, Any],
    audit: Dict[str, Any],
    specs: List[Any],
    diarized_text: str,
    llm_pipeline: Any,
    validate_fn: Any,
) -> Dict[str, Any]:
    """Use LLM selectively on flagged needs_review/missing fields, then strictly re-validate."""
    if llm_pipeline is None:
        return record

    by_id = {s.field_id: s for s in specs}
    skip_header_fields = {"form_id", "cr_no", "form_date", "participant_code"}
    target_fids = [
        fid for fid in audit.get("needs_review", [])
        if fid in by_id and fid not in skip_header_fields
    ]
    # Also include fields where a question WAS asked but deterministic parser left it unanswered/rejected,
    # NEVER touch 'not_asked' fields (such as unmeasured vitals or unasked foh_mobile_no)
    for s in specs:
        fid = s.field_id
        if fid in skip_header_fields or fid in target_fids or fid == "bmi":
            continue
        cell = audit["fields"].get(fid, {})
        if cell.get("status") in ("unanswered", "rejected") and record.get(fid) in (None, []):
            target_fids.append(fid)

    if not target_fids:
        return record

    field_descriptions = []
    for fid in target_fids:
        spec = by_id[fid]
        cell = audit["fields"].get(fid, {})
        desc = {"field_id": fid, "label": spec.label, "type": spec.type}
        if spec.values:
            desc["allowed_values"] = spec.values
        if spec.pattern:
            desc["pattern"] = spec.pattern
        if spec.fmt:
            desc["format"] = spec.fmt
        if spec.show_if:
            desc["show_if"] = spec.show_if
        if cell.get("question") or cell.get("answer"):
            desc["matched_qa"] = f"Q: {cell.get('question', '')} | A: {cell.get('answer', '')}"
        desc["current_value"] = record.get(fid)
        field_descriptions.append(desc)

    prompt = (
        "You are verifying a structured Cancer Health Check up record extracted from a Hindi/Hinglish medical interview.\n"
        "Inspect the full diarized transcript and fill or correct ONLY the listed target fields.\n"
        "Strict Rules:\n"
        "- Follow exact schema types, allowed_values, patterns (DD/MM/YYYY, 10-digit phone), and show_if dependencies.\n"
        "- NEVER copy the participant's own phone number (self_mobile_no) into foh_mobile_no unless father/husband's separate mobile was explicitly spoken.\n"
        "- NEVER change a negative ('N') or null binary screening/diet field to 'Y'/true unless the RESPONDENT clearly affirmed it ('हाँ'/'जी'/stated frequency).\n"
        "- If a field was not genuinely answered or is unclear, keep null (or current_value).\n"
        "- Convert names and free text cleanly to English (e.g. Breast cancer (mother), Bareilly, Kajal, Virendra Kumar).\n"
        "- Return strictly a JSON object mapping field_id -> updated value.\n\n"
        f"Target Fields Schema:\n{json.dumps(field_descriptions, ensure_ascii=False, indent=2)}\n\n"
        f"Transcript:\n{diarized_text}\n"
    )

    try:
        out = llm_pipeline(
            [
                {"role": "system", "content": "Output strictly valid JSON mapping requested field_ids to schema-compliant values."},
                {"role": "user", "content": prompt},
            ],
            max_new_tokens=2048,
            temperature=0.0,
        )
        updates = parse_llm_json_response(out[0]["generated_text"][-1]["content"])
        if not isinstance(updates, dict):
            return record
    except Exception:
        return record

    refined = dict(record)
    for fid in target_fids:
        if fid not in updates:
            continue
        new_val = updates[fid]
        if new_val == refined.get(fid):
            continue
        candidate = dict(refined)
        candidate[fid] = new_val
        # Recompute BMI if weight/height changed
        w, h = candidate.get("weight"), candidate.get("height")
        if isinstance(w, (int, float)) and isinstance(h, (int, float)) and h > 0:
            candidate["bmi"] = round(w / ((h / 100.0) ** 2), 1)
        # Keep only schema-valid field updates
        if not validate_fn(candidate, specs):
            refined = candidate
            if fid in audit.get("fields", {}):
                audit["fields"][fid]["value"] = new_val
                audit["fields"][fid]["status"] = "llm_refined"
                audit["fields"][fid]["confidence"] = 0.85
                audit["fields"][fid]["note"] = (
                    (audit["fields"][fid].get("note") or "") + "; refined & schema-validated by LLM"
                ).strip("; ")

    audit["validation_errors"] = validate_fn(refined, specs)
    return refined


def extract_clinical_records(
    output_dir: str = OUTPUT_DIR,
    schema_path: Optional[str] = None,
    reference_date: Optional[dt.date] = None,
    enable_llm_refinement: bool = True,
    llm_pipeline: Any = None,
) -> List[Dict[str, Any]]:
    """
    Run transcript2record + cancer_checkup_schema.json extraction across all diarized transcripts.

    Saves per-patient validated JSON records, audit trails, Draft 2020-12 JSON schema,
    and combined all_cancer_checkup_records.jsonl under {output_dir}/structured_records/.
    """
    t2r_root = resolve_existing_path(globals().get("TRANSCRIPT2RECORD_CANDIDATES", TRANSCRIPT2RECORD_CANDIDATES))
    if not t2r_root:
        print("[Schema Extraction] transcript2record package directory not found; skipping record generation.")
        return []
    if t2r_root not in sys.path:
        sys.path.insert(0, t2r_root)

    resolved_schema = schema_path or resolve_existing_path(globals().get("SCHEMA_CANDIDATES", SCHEMA_CANDIDATES))
    if not resolved_schema:
        print("[Schema Extraction] cancer_checkup_schema.json not found; skipping record generation.")
        return []

    from transcript2record import Options, run as run_t2r
    from transcript2record.schema import build_json_schema, flatten, load_schema, validate

    specs = flatten(load_schema(resolved_schema))
    compiled_schema = build_json_schema(specs)
    records_dir = os.path.join(output_dir, "structured_records")
    os.makedirs(records_dir, exist_ok=True)

    with open(os.path.join(records_dir, "cancer_checkup.schema.json"), "w", encoding="utf-8") as sf:
        json.dump(compiled_schema, sf, indent=2, ensure_ascii=False)

    llm_pipeline = llm_pipeline or globals().get("pipeline_8b_instruct") or globals().get("pipeline_llm")
    diarized_files = sorted(glob.glob(os.path.join(output_dir, "*_diarized.txt")))
    ref_date = reference_date or dt.date(2025, 11, 25)

    extracted_summaries = []
    master_records_path = os.path.join(records_dir, "all_cancer_checkup_records.jsonl")

    print("\n" + "=" * 80)
    print(f"SCHEMA-VALIDATED RECORD EXTRACTION ({os.path.basename(resolved_schema)})")
    print("=" * 80)

    t_schema = time.time()

    def _extract_one(txt_path: str) -> Dict[str, Any]:
        patient_id = os.path.basename(txt_path).replace("_diarized.txt", "")
        with open(txt_path, "r", encoding="utf-8") as tf:
            diarized_text = tf.read()

        rec, audit = run_t2r(
            txt_path,
            resolved_schema,
            opts=Options(reference_date=ref_date, name_hint=patient_id),
        )
        if enable_llm_refinement and llm_pipeline is not None:
            rec = llm_refine_needs_review_fields(rec, audit, specs, diarized_text, llm_pipeline, validate)

        rec_path = os.path.join(records_dir, f"{patient_id}_record.json")
        audit_path = os.path.join(records_dir, f"{patient_id}_record.audit.json")
        with open(rec_path, "w", encoding="utf-8") as rf:
            json.dump(rec, rf, indent=2, ensure_ascii=False)
        with open(audit_path, "w", encoding="utf-8") as af:
            json.dump(audit, af, indent=2, ensure_ascii=False, default=str)
        return {"patient_id": patient_id, "record": rec, "audit": audit}

    results_by_path: Dict[str, Dict[str, Any]] = {}
    max_workers = max(1, min(5, len(diarized_files)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_extract_one, p): p for p in diarized_files}
        for fut in as_completed(futures):
            p = futures[fut]
            results_by_path[p] = fut.result()

    extracted_summaries = [results_by_path[p] for p in diarized_files]
    with open(master_records_path, "w", encoding="utf-8") as mf:
        for item in extracted_summaries:
            patient_id = item["patient_id"]
            rec = item["record"]
            audit = item["audit"]
            mf.write(json.dumps({"patient_id": patient_id, "record": rec}, ensure_ascii=False) + "\n")
            non_null = sum(1 for v in rec.values() if v not in (None, []))
            status = "PASS" if not audit["validation_errors"] else f"FAIL ({audit['validation_errors']})"
            print(f"  - {patient_id:<10s} | Schema: {status} | Populated: {non_null}/{len(rec)} | Remaining review: {audit['needs_review']}")

    print(f"Structured records saved to: {records_dir}/ (in {time.time() - t_schema:.1f}s)")
    return extracted_summaries


# ---------------------------------------------------------------------
# Batch Consultation Processor
# ---------------------------------------------------------------------
def process_all_audio_files(
    audio_dir: str = AUDIO_DIR,
    output_dir: str = OUTPUT_DIR,
    wav_dir: str = WAV_TEMP_DIR,
    run_record_extraction: bool = True,
) -> List[Dict[str, Any]]:
    """Run Sarvam AI transcription + CLINICIAN/RESPONDENT diarization + schema extraction."""
    t_total = time.time()
    s_client = globals().get("sarvam_client")
    l_pipe = globals().get("pipeline_8b_instruct") or globals().get("pipeline_llm")
    if s_client is None or l_pipe is None:
        s_client, _, l_pipe = build_clients(
            globals().get("MANUAL_SARVAM_API_KEY", MANUAL_SARVAM_API_KEY),
            globals().get("MANUAL_OPENAI_API_KEY", MANUAL_OPENAI_API_KEY),
            globals().get("DIARIZATION_BACKEND", DIARIZATION_BACKEND),
        )
    sarvam_client, llm_pipeline = s_client, l_pipe
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(wav_dir, exist_ok=True)

    all_files = sorted(glob.glob(os.path.join(audio_dir, "*")))
    valid_files = [f for f in all_files if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS]

    print("=" * 80)
    print("CLINICAL AUDIO DATASET PROCESSOR (SARVAM AI saaras:v4 + DIARIZATION)")
    print(f"Input Directory: {audio_dir} | Discovered {len(valid_files)} consultation file(s)")
    print("=" * 80)
    if not valid_files:
        return []

    sarvam_results = batch_audio2transcript_agent(
        audio_paths=valid_files,
        sarvam_client=sarvam_client,
        wav_dir=wav_dir,
        sarvam_json_dir=os.path.join(output_dir, "sarvam_raw_json"),
    )

    def _structure_one(idx_and_pair) -> Dict[str, Any]:
        idx, (fpath, asr_res) = idx_and_pair
        t_one = time.time()
        patient_name = os.path.splitext(os.path.basename(fpath))[0].replace(".m4a", "").replace(".mp4", "")
        raw_transcript = asr_res["transcript"]
        diarized_entries = asr_res["diarized_entries"]

        raw_txt_path = os.path.join(output_dir, f"{patient_name}_raw_transcript.txt")
        with open(raw_txt_path, "w", encoding="utf-8") as f:
            f.write(raw_transcript)

        sarvam_json_out = os.path.join(output_dir, f"{patient_name}_sarvam_raw.json")
        with open(sarvam_json_out, "w", encoding="utf-8") as f:
            json.dump(asr_res["raw_sarvam_response"], f, ensure_ascii=False, indent=2)

        diar_result = diarization_agent(
            transcript=raw_transcript,
            llm_pipeline=llm_pipeline,
            diarized_entries=diarized_entries,
        )

        record = {
            "patient_id": patient_name,
            "original_file": fpath,
            "wav_file": asr_res["wav_file"],
            "asr_provider": "sarvam",
            "asr_model": SARVAM_MODEL,
            "asr_mode": SARVAM_MODE,
            "language_code": asr_res["language_code"],
            "duration_seconds": asr_res["duration_seconds"],
            "raw_transcript": raw_transcript,
            "sarvam_diarized_entries": diarized_entries,
            "diarized_text": diar_result["text"],
            "total_turns": len(diar_result["turns"]),
            "turns": diar_result["turns"],
        }

        diar_txt_path = os.path.join(output_dir, f"{patient_name}_diarized.txt")
        with open(diar_txt_path, "w", encoding="utf-8") as f:
            f.write(diar_result["text"])

        diar_json_path = os.path.join(output_dir, f"{patient_name}_diarized.json")
        with open(diar_json_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

        return {"idx": idx, "record": record, "elapsed": round(time.time() - t_one, 1)}

    t_diar = time.time()
    print(f"\n[Diarization] Structuring {len(valid_files)} consultation(s) concurrently...")
    diarized_by_idx: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(5, len(valid_files)))) as pool:
        futures = [pool.submit(_structure_one, item) for item in enumerate(zip(valid_files, sarvam_results), 1)]
        for fut in as_completed(futures):
            res_item = fut.result()
            idx = res_item["idx"]
            diarized_by_idx[idx] = res_item["record"]
            r = res_item["record"]
            print(
                f"  [{idx}/{len(valid_files)}] {r['patient_id']:<10s} | "
                f"Audio: {r['duration_seconds']:5.1f}s | Turns: {r['total_turns']:2d} | {res_item['elapsed']:.1f}s"
            )
    print(f"[Diarization] All {len(valid_files)} consultations completed in {time.time() - t_diar:.1f}s.")

    master_jsonl = os.path.join(output_dir, "all_audio_diarized.jsonl")
    records = [diarized_by_idx[i] for i in range(1, len(valid_files) + 1)]
    with open(master_jsonl, "w", encoding="utf-8") as master_f:
        for record in records:
            master_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if run_record_extraction and "extract_clinical_records" in globals():
        extract_clinical_records(output_dir=output_dir, llm_pipeline=llm_pipeline)

    print("\n" + "=" * 80)
    print(f"SUCCESS: Processed all {len(records)} consultations in {time.time() - t_total:.1f}s total!")
    print(f"Master JSONL: {master_jsonl}")
    print("=" * 80)
    return records


if __name__ == "__main__":
    process_all_audio_files()
