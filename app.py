"""Serve the single-case visa prediction form."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from us_visa.constants import APP_PORT
from us_visa.exception import USvisaException
from us_visa.pipeline.prediction_pipeline import USvisaClassifier, USvisaData
from us_visa.utils.main_utils import load_object

BASE_DIR = Path(__file__).resolve().parent
OPTIONS = {
    "continent": ("Africa", "Asia", "Europe", "North America", "Oceania", "South America"),
    "education_of_employee": ("High School", "Bachelor's", "Master's", "Doctorate"),
    "region_of_employment": ("Midwest", "Northeast", "South", "West", "Island"),
    "unit_of_wage": ("Hour", "Week", "Month", "Year"),
}
FORM_FIELDS = set(OPTIONS) | {
    "has_job_experience", "requires_job_training", "full_time_position",
    "no_of_employees", "company_age", "prevailing_wage",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(BASE_DIR / ".env", override=False)
    # EC2 can mount a trusted, read-only release snapshot without giving the web process AWS keys.
    model_path = os.getenv("US_VISA_MODEL_FILE")
    snapshot = load_object(model_path) if model_path else None
    app.state.classifier = USvisaClassifier(snapshot=snapshot)
    yield


app = FastAPI(title="US Visa Case Prediction", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def render_form(request, *, values=None, prediction=None, error=None, status_code=200):
    return templates.TemplateResponse(
        request=request,
        name="usvisa.html",
        context={
            "options": OPTIONS,
            "values": values or {},
            "prediction": prediction,
            "error": error,
        },
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/healthz")
def health():
    """Check the web process without polling S3 or disclosing configuration."""
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def show_form(request: Request):
    return render_form(request)


@app.post("/", response_class=HTMLResponse)
async def predict(request: Request):
    async with request.form(max_files=0) as form:
        values = {key: form[key] for key in FORM_FIELDS if key in form}
        if set(form) != FORM_FIELDS or len(form.multi_items()) != len(FORM_FIELDS):
            return render_form(request, values=values, error="Provide each case detail once.", status_code=422)

    for name, choices in OPTIONS.items():
        if values[name] not in choices:
            message = f"Choose a valid {name.replace('_', ' ')}."
            return render_form(request, values=values, error=message, status_code=422)

    try:
        case = USvisaData(**values)
    except ValueError as error:
        return render_form(request, values=values, error=str(error).replace("_", " ").capitalize(), status_code=422)

    try:
        # Loading from S3 and running the estimator are both blocking operations.
        features = case.get_usvisa_input_data_frame()
        label = await run_in_threadpool(request.app.state.classifier.predict, features)
    except USvisaException:
        logging.exception("Visa prediction failed")
        return render_form(
            request, values=values, status_code=503,
            error="Prediction is temporarily unavailable. Please try again in a moment.",
        )
    return render_form(request, values=values, prediction=label)


if __name__ == "__main__":
    uvicorn.run(app, port=APP_PORT)
