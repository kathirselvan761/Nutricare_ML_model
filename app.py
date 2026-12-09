
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# --------------------------------------------------
# 1. Load trained model and preprocessing assets
# --------------------------------------------------

try:
    model = joblib.load("best_dietary_model.joblib")
    scaler = joblib.load("scaler.joblib")
    label_encoder = joblib.load("label_encoder.joblib")
    metadata = joblib.load("feature_columns.joblib")

    train_cols = metadata["train_cols"]
    num_cols = metadata["num_cols"]

    print("Model assets loaded successfully!")

except Exception as e:
    raise RuntimeError(
        f"Failed to load model assets: {e}"
    )


# --------------------------------------------------
# 2. Prediction API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get JSON request data
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "message": "Request body must be valid JSON."
            }), 400

        # --------------------------------------------------
        # 3. Map API input fields to training dataset columns
        # --------------------------------------------------

        patient_metrics = {
            "1. What is your age group?":
                data.get("age_group"),

            "2. What is your sex?":
                data.get("sex"),

            "3. What is your height? (in cm)":
                data.get("height"),

            "4. What is your current weight? (in kg)":
                data.get("weight"),

            "5. What is your waist measurement?":
                data.get("waist"),

            "6. Have you been diagnosed with any of the following health conditions by a healthcare professional?":
                data.get("diagnosed_conditions"),

            "8. Are you currently taking any medicine for your health condition?":
                data.get("taking_medicine"),

            "9. Do you have any food allergies or foods that a doctor has asked you to avoid?":
                data.get("food_allergies"),

            "10.What food do you eat regularly as your main meal?":
                data.get("regular_main_meal"),

            "11. How often do you eat vegetables?":
                data.get("veg_freq"),

            "12. How often do you eat fruits?":
                data.get("fruit_freq"),

            "13.How often do you eat dal, beans, or pulses?":
                data.get("dal_freq"),

            "14. How often do you eat fried or oily foods?":
                data.get("fried_freq"),

            "15. How often do you eat sweets, bakery foods, or sugary drinks?":
                data.get("sweets_freq"),

            "16. How often do you eat food from restaurants or outside?":
                data.get("restaurant_freq"),

            "17. How active are you in your daily life?":
                data.get("activity_level"),

            "18. Do you drink alcohol?":
                data.get("alcohol_consumption"),

            "19. What type of meal plan would be easiest for you to follow?":
                data.get("preferred_meal_plan"),

            "20. What would help you follow a diet plan more easily?":
                data.get("helpful_tools")
        }

        # Convert dictionary into DataFrame
        single_df = pd.DataFrame([patient_metrics])

        # --------------------------------------------------
        # 4. Convert height, weight, and waist to numbers
        # --------------------------------------------------

        numeric_columns = [
            "3. What is your height? (in cm)",
            "4. What is your current weight? (in kg)",
            "5. What is your waist measurement?"
        ]

        for col in numeric_columns:

            single_df[col] = pd.to_numeric(
                single_df[col].astype(str).str.extract(
                    r"(\d+(?:\.\d+)?)"
                )[0],
                errors="coerce"
            )

        # --------------------------------------------------
        # 5. Calculate BMI
        # --------------------------------------------------

        height_cm = single_df[
            "3. What is your height? (in cm)"
        ]

        weight_kg = single_df[
            "4. What is your current weight? (in kg)"
        ]

        height_m = height_cm / 100.0

        bmi = weight_kg / (height_m ** 2)

        # Invalid BMI values become missing
        bmi = bmi.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Do not silently replace missing BMI with an arbitrary value
        single_df["BMI"] = bmi

        # --------------------------------------------------
        # 6. One-hot encoding
        # --------------------------------------------------

        encoded_single = pd.get_dummies(
            single_df,
            dtype=int
        )

        # --------------------------------------------------
        # 7. Match training feature columns
        # --------------------------------------------------

        encoded_single = encoded_single.reindex(
            columns=train_cols,
            fill_value=0
        )

        # --------------------------------------------------
        # 8. Handle missing numerical values
        # --------------------------------------------------

        for col in num_cols:

            if col not in encoded_single.columns:
                continue

            if encoded_single[col].isna().any():

                return jsonify({
                    "status": "error",
                    "message": (
                        f"Missing numerical input for feature: {col}"
                    )
                }), 400

        # --------------------------------------------------
        # 9. Apply the saved scaler
        # --------------------------------------------------

        if num_cols:

            encoded_single[num_cols] = scaler.transform(
                encoded_single[num_cols]
            )

        # --------------------------------------------------
        # 10. Predict dietary plan
        # --------------------------------------------------

        predicted_value = model.predict(
            encoded_single
        )[0]

        recommendation = label_encoder.inverse_transform(
            [predicted_value]
        )[0]

        # --------------------------------------------------
        # 11. Return prediction
        # --------------------------------------------------

        return jsonify({
            "status": "success",
            "predicted_dietary_plan": str(recommendation)
        }), 200

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


# --------------------------------------------------
# 12. Run Flask application
# --------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=True
    )
