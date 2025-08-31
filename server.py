from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from cnn_call_process import score_grid, list_available_dates, date_range

app = FastAPI()

# Allow local Next.js dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GridRequest(BaseModel):
    lat: float
    lon: float
    date: str
    grid_size: int = 25
    step_deg: float = 0.1


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/score")
def score(req: GridRequest):
    try:
        heat, top3 = score_grid(
            req.lat,
            req.lon,
            req.date,
            out_size=req.grid_size,
            out_step_deg=req.step_deg,
        )
        return {"top3": top3, "heatmap": heat.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dates")
def dates(limit: int | None = None):
    try:
        if limit is None:
            return {
                "summary": date_range(),
                "dates": list_available_dates(100),  # default preview
            }
        return {"dates": list_available_dates(limit)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
