# Scalable Concurrent Real-Time Speech-to-Text

This first project phase is a small local web app that accepts a WAV audio file,
splits it into consecutive 5-second chunks, and displays the chunk details. The
chunks do not overlap, and the final chunk may be shorter than 5 seconds.

## Requirements

- Python 3.10 or newer
- A WAV audio file to try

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

## Upload and inspect audio

1. Select **Choose a WAV file**.
2. Choose a `.wav` file from your computer.
3. Select **Upload**.
4. Inspect the original filename, audio duration, number of chunks, and the
   start time, end time, duration, and filename of each chunk.
5. Select a chunk filename to download that generated WAV chunk.

Uploaded files are saved under `uploads/`. Generated chunks are saved in a
separate subdirectory under `chunks/` for each upload. These generated audio
files are ignored by Git.

## Run the tests

```bash
python -m pytest
```
