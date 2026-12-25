from fastapi import FastAPI

app = FastAPI(title="AUDIYA AI Server")


# 서버가 살아 있는지 확인
@app.get("/health")
def health():
    return {"status": "ok"}
