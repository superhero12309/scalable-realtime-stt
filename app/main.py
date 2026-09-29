from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates


app = FastAPI(title="Scalable Concurrent Real-Time Speech-to-Text")

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
TEMPLATE_DIR = BASE_DIR / "templates"

UPLOAD_DIR.mkdir(exist_ok=True)
templates = Jinja2Templates(directory=TEMPLATE_DIR)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"error": None, "uploaded_filename": None},
    )


@app.post("/upload", response_class=HTMLResponse)
async def upload_audio(request: Request, file: UploadFile | None = File(default=None)):
    if file is None or not file.filename:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "Please choose a WAV file.", "uploaded_filename": None},
            status_code=400,
        )

    original_filename = Path(file.filename).name
    if Path(original_filename).suffix.lower() != ".wav":
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "Only WAV files are supported.", "uploaded_filename": None},
            status_code=400,
        )

    stored_filename = f"{uuid4().hex}_{original_filename}"
    destination = UPLOAD_DIR / stored_filename
    destination.write_bytes(await file.read())
    await file.close()

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"error": None, "uploaded_filename": original_filename},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
