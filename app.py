from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pandas as pd
import pickle

app = FastAPI()
templates = Jinja2Templates(directory="templates")

with open("house_price_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": None}
    )


@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    area: int = Form(...),
    bedrooms: int = Form(...),
    bathrooms: int = Form(...),
    stories: int = Form(...),
    mainroad_yes: int = Form(...),
    guestroom_yes: int = Form(...),
    basement_yes: int = Form(...),
    hotwaterheating_yes: int = Form(...),
    airconditioning_yes: int = Form(...),
    parking: int = Form(...),
    prefarea_yes: int = Form(...),
    furnishingstatus: str = Form(...)
):
    semi_furnished = 1 if furnishingstatus == "semi-furnished" else 0
    unfurnished = 1 if furnishingstatus == "unfurnished" else 0

    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad_yes": mainroad_yes,
        "guestroom_yes": guestroom_yes,
        "basement_yes": basement_yes,
        "hotwaterheating_yes": hotwaterheating_yes,
        "airconditioning_yes": airconditioning_yes,
        "parking": parking,
        "prefarea_yes": prefarea_yes,
        "furnishingstatus_semi-furnished": semi_furnished,
        "furnishingstatus_unfurnished": unfurnished
    }])

    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": round(prediction, 2)}
    )