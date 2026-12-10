import os
import io
from typing import Optional
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from app.processing import process_attendance

app = FastAPI(title="Attendance Processing")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"message": None})

@app.post("/upload")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    salary_file: Optional[UploadFile] = File(None),
):
    # **Label:** Validate file type
    if not file.filename.lower().endswith(".csv"):
        return templates.TemplateResponse(request, "index.html", {
            "message": "Please upload a valid CSV file."
        })

    # **Label:** Optional salary list (CSV or Excel)
    salary_obj, salary_name = None, ""
    if salary_file is not None and salary_file.filename:
        salary_name = salary_file.filename
        if not salary_name.lower().endswith((".csv", ".xlsx", ".xls")):
            return templates.TemplateResponse(request, "index.html", {
                "message": "Salary file must be a CSV or Excel file."
            })
        salary_obj = salary_file.file

    try:
        # **Label:** Process attendance (returns Excel bytes)
        content = process_attendance(file.file, salary_obj, salary_name)

        # **Label:** Stream file back to client
        return StreamingResponse(
            io.BytesIO(content),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": "attachment; filename=attendance_final.xlsx"
            }
        )
    except Exception as e:
        return templates.TemplateResponse(request, "index.html", {
            "message": f"Error: {str(e)}"
        })
