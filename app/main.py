from fastapi import FastAPI


app = FastAPI(title="Scalable Concurrent Real-Time Speech-to-Text")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

