from pathlib import Path
from uuid import uuid4
import wave

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

from app.audio.chunker import split_audio


app = FastAPI(title="Scalable Concurrent Real-Time Speech-to-Text")

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
CHUNK_DIR = BASE_DIR / "chunks"
TEMPLATE_DIR = BASE_DIR / "templates"

UPLOAD_DIR.mkdir(exist_ok=True)
CHUNK_DIR.mkdir(exist_ok=True)
templates = Jinja2Templates(directory=TEMPLATE_DIR)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"error": None},
    )


@app.post("/upload", response_class=HTMLResponse)
async def upload_audio(request: Request, file: UploadFile | None = File(default=None)):
    if file is None or not file.filename:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "Please choose a WAV file."},
            status_code=400,
        )

    original_filename = Path(file.filename).name
    if Path(original_filename).suffix.lower() != ".wav":
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "Only WAV files are supported."},
            status_code=400,
        )

    upload_id = uuid4().hex
    stored_filename = f"{upload_id}_{original_filename}"
    destination = UPLOAD_DIR / stored_filename
    destination.write_bytes(await file.read())
    await file.close()

    try:
        chunks = split_audio(destination, CHUNK_DIR / upload_id)
    except (EOFError, ValueError, wave.Error):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "The uploaded file is not a valid WAV file."},
            status_code=400,
        )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "error": None,
            "uploaded_filename": original_filename,
            "original_duration": chunks[-1]["end_time"] if chunks else 0.0,
            "chunks": chunks,
            "upload_id": upload_id,
        },
    )


@app.get("/chunks/{upload_id}/{filename}", response_class=FileResponse)
def download_chunk(upload_id: str, filename: str):
    if (
        len(upload_id) != 32
        or not all(character in "0123456789abcdef" for character in upload_id)
        or not filename.startswith("chunk_")
        or not filename.endswith(".wav")
    ):
        raise HTTPException(status_code=404, detail="Chunk not found")

    chunk_path = CHUNK_DIR / upload_id / filename
    if not chunk_path.is_file():
        raise HTTPException(status_code=404, detail="Chunk not found")

    return FileResponse(chunk_path, media_type="audio/wav", filename=filename)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
