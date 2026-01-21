from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from keras.models import load_model
from keras.losses import MeanSquaredError
from keras.metrics import MeanAbsoluteError

app = Flask(__name__)

print("\nInitializing models...")

# =============================
# Load Encoders + Scalers
# =============================
encoders = joblib.load("preprocessing_objects/label_encoders.pkl")
scalers = joblib.load("preprocessing_objects/scalers.pkl")

# =============================
# Load ML Models
# =============================
models = {
    "module1": joblib.load("module1_models/LightGBM.pkl"), 
    "module2": joblib.load("module2_models/CatBoost.pkl"),
    "module3": load_model("module3_models/LSTM.h5", compile=False,
        custom_objects={"mse": MeanSquaredError(), "mae": MeanAbsoluteError()}
    ),
    "module4": joblib.load("module4_models/CatBoost.pkl")
}

print("Models loaded successfully!")

# ===========================================
# Safe Encoder Wrappers
# ===========================================
def safe_encode(le, value):
    """Encode unseen labels safely."""
    if value in le.classes_:
        return le.transform([value])[0]
    return le.transform([le.classes_[0]])[0]

def safe_inverse(le, code):
    """Decode predicted numeric label safely."""
    code = int(round(code))
    code = max(0, min(code, len(le.classes_) - 1))
    return le.inverse_transform([code])[0]


# ===========================================
# Master Prediction Pipeline
# ===========================================
def full_pipeline(user):
    result = {}

    # ============================
    # MODULE 1 → Crop + Fertilizer
    # ============================
    m1_scaler = scalers["crop_fertilizer"]
    m1_enc = encoders["crop_fertilizer"]

    X1 = pd.DataFrame([{
        "Nitrogen": user["Nitrogen"],
        "Phosphorus": user["Phosphorus"],
        "Potassium": user["Potassium"],
        "pH": user["pH"],
        "Rainfall": user["Rainfall"],
        "Temperature": user["Temperature"]
    }])

    X1_scaled = m1_scaler.transform(X1)

    soil_color_encoded = safe_encode(m1_enc["Soil_Color"], user["Soil_Color_le"])

    X1_final = np.concatenate([X1_scaled, [[soil_color_encoded]]], axis=1)

    pred = models["module1"].predict(X1_final)[0]
    crop_label = safe_inverse(m1_enc["Crop"], pred)
    fert_label = safe_inverse(m1_enc["Fertilizer"], pred)

    result["Predicted_Crop"] = crop_label
    result["Predicted_Fertilizer"] = fert_label

    # ============================
    # MODULE 2 → Water Requirement
    # ============================
    m2_enc = encoders["crop_water"]

    X2 = pd.DataFrame([{
        "Temperature_scaled": user["Temperature"],
        "Soil_Type_le": user["Soil_Type_le"],
        "Region_le": user["Region_le"],
        "Weather_Condition_le": user["Weather_Condition_le"],
        "Crop_le": safe_encode(m2_enc["Crop"], crop_label)
    }])

    water = models["module2"].predict(X2)[0]
    result["Water_Requirement_LPD"] = round(float(water), 3)

    # ============================
    # MODULE 3 → Yield Prediction
    # ============================
    m3_enc = encoders["crop_yield"]

    X3 = pd.DataFrame([{
        "Crop_Year_scaled": user["Crop_Year"],
        "Area_scaled": user["Area"],
        "Rainfall_scaled": user["Rainfall"],
        "Crop_le": safe_encode(m3_enc["Crop"], crop_label),
        "Season_le": user["Season_le"],
        "State_le": user["State_le"]
    }])

    X3_arr = np.array(X3).reshape((1, 1, X3.shape[1]))

    yld = models["module3"].predict(X3_arr)[0][0]
    result["Yield_t/ha"] = round(float(yld), 3)

    # ============================
    # MODULE 4 → Price Prediction
    # ============================
    m4_enc = encoders["final_price"]

    X4 = pd.DataFrame([{
        "Crop_Year_scaled": user["Crop_Year"],
        "Month_le": user["Month_le"],
        "Commodities_le": safe_encode(m4_enc["Commodities"], crop_label),
        "State_le": user["State_le"]
    }])

    price = models["module4"].predict(X4)[0]
    result["Price_₹/kg"] = round(float(price), 2)

    # ============================
    # PROFIT CALCULATION
    # ============================
    production_kg = yld * user["Area"] * 1000
    income = production_kg * price
    investment = user["Seed_Cost"] + user["Fertilizer_Cost"]
    profit = income - investment

    result["Production_kg"] = round(float(production_kg), 2)
    result["Income_₹"] = round(float(income), 2)
    result["Investment_₹"] = round(float(investment), 2)
    result["Profit_₹"] = round(float(profit), 2)

    return result


# ===========================================
# Flask Routes
# ===========================================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.to_dict()

        numeric_fields = [
            "Nitrogen", "Phosphorus", "Potassium", "pH", "Rainfall", "Temperature",
            "Area", "Crop_Year", "Seed_Cost", "Fertilizer_Cost"
        ]

        int_fields = [
            "Soil_Type_le", "Weather_Condition_le", "Region_le",
            "Season_le", "State_le", "Month_le"
        ]

        user = {}

        for k, v in data.items():
            if k in numeric_fields:
                user[k] = float(v)
            elif k in int_fields:
                user[k] = int(v)
            elif k == "Soil_Color_le":
                user["Soil_Color_le"] = v  # Soil_Color only

        print("\nProcessed User Input:", user)

        result = full_pipeline(user)
        return jsonify(result)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)
