from fastapi import FastAPI
from pydantic import BaseModel

from prediction import predict

app = FastAPI(
    title="Agro FinTech API",
    description="Farmer Lending Risk & Loan Approval Prediction API",
    version="1.0"
)

from pydantic import BaseModel
class FarmerData(BaseModel):
    Gender: str
    Age: int
    Soil_Type: str
    Irrigation_Type: str
    Crop: str
    Season: str
    Crop_Area_Acres: float
    Production_Cost: float
    Yield_Ton: float
    Existing_Loan: float
    Outstanding_Loan: float
    Previous_Default: str
    Insurance_Claim_Count: int
    Rainfall_mm: float
    Temperature_C: float
    Humidity_Percent: float
    Soil_Moisture: float
    Market_Price_Per_Ton: float
    MSP: float
    Price_Volatility: float
    Weather_Risk_Score: float
    District_Risk_Score: float
    Profit: float
    Profit_Margin: float
    Loan_Income_Ratio: float
    Yield_per_Acre: float
    Price_Gap: float
    Weather_Severity: float
    Farm_Size: str
    Income_Category: str
    Credit_Category: str


@app.get("/")
def home():
    return {
        "message": "Welcome to Agro FinTech Prediction API"
    }


@app.post("/predict")
def predict_farmer(data: FarmerData):

    result = predict(data.dict())

    return {
        "Prediction": result
    }
