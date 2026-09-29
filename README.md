# Scalable Concurrent Real-Time Speech-to-Text

This project is a local web app that accepts common audio formats, converts the
upload to WAV internally, splits it into consecutive 5-second WAV chunks, and
transcribes each chunk with Faster Whisper. The chunks do not overlap, and the
final chunk may be shorter than 5 seconds.

## Requirements

- Python 3.10 or newer
- An audio file to try, such as MP3, WAV, M4A, AAC, FLAC, OGG, OPUS, or WMA

## Project structure

```text
app/
    __init__.py       Marks the application as a Python package
    main.py           Defines the web pages, upload flow, and download route
    audio.py          Converts, chunks, and transcribes audio
templates/
    index.html        Shows the upload form, chunks, and transcripts
tests/
    test_audio.py     Tests conversion, chunk timing, and transcription flow
uploads/              Stores original uploaded files (ignored by Git)
chunks/               Stores generated WAV chunks (ignored by Git)
requirements.txt      Lists the Python packages to install
```

## Set up the project

Open a terminal in this project directory. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the server

Start the FastAPI development server:

```bash
uvicorn app.main:app --reload
```

Leave that terminal open while using the app. Open this address in a web
browser:

```text
http://127.0.0.1:8000
```

The app uses the multilingual Faster Whisper `small` model on CPU with `int8`
compute. The model downloads automatically on the first upload and is then
cached on your computer. To try a smaller model, set this before starting the
server:

```powershell
$env:STT_MODEL_SIZE = "tiny"
```

## Upload and inspect audio

1. Select **Choose an audio file**.
2. Choose an audio file from your computer.
3. Select **Upload and transcribe**.
4. Wait for each 5-second chunk to be transcribed in order.
5. Inspect the full transcript and the text, timing, and filename of each chunk.
6. Select a chunk filename to download that generated WAV chunk.

Uploaded files are saved under `uploads/`. Generated chunks are saved in a
separate subdirectory under `chunks/` for each upload. These generated audio
files are ignored by Git. Audio decoding is provided by the FFmpeg executable
included with `imageio-ffmpeg`, so no separate FFmpeg installation is needed.
Exact format support depends on the codecs included in that FFmpeg build.
All generated chunks are saved as WAV files for consistent playback and download.

## Run the tests

```bash
python -m pytest
```
