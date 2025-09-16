from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import MeanSquaredError

# Créer l'application Flask
app = Flask(__name__)

# Charger les LabelEncoders
label_encoders = {
    'CodeMag': joblib.load('label_encoder_CodeMag.joblib'),
    'Pays': joblib.load('label_encoder_Pays.joblib'),
    'Ville': joblib.load('label_encoder_Ville.joblib'),
    'Couleur': joblib.load('label_encoder_Couleur.joblib'),
    'Famille': joblib.load('label_encoder_Famille.joblib'),
    'SousFamille': joblib.load('label_encoder_SousFamille.joblib'),
    'Saison': joblib.load('label_encoder_Saison.joblib')
}

# Charger les modèles
rf_qty_model = joblib.load('random_forest_model.joblib')  # Modèle Random Forest pour la quantité
xgb_qty_model = joblib.load('xgboost_model.joblib')  # Modèle XGBoost pour la quantité
lstm_qty_model = load_model('lstm_model.h5', custom_objects={'mse': MeanSquaredError()})  # Modèle LSTM pour la quantité

rf_total_model = joblib.load('random_forest_model_total.joblib')  # Modèle Random Forest pour le total
xgb_total_model = joblib.load('xgboost_model_total.joblib')  # Modèle XGBoost pour le total


# Fonction pour effectuer la prédiction avec Random Forest pour la quantité
def predict_rf_qty(features):
    df_input = pd.DataFrame([features], columns=['Total', 'Pays', 'Ville', 'Couleur', 'Famille', 'SousFamille', 'Saison'])
    prediction = rf_qty_model.predict(df_input)
    return prediction[0]

# Fonction pour effectuer la prédiction avec XGBoost pour la quantité
def predict_xgb_qty(features):
    df_input = pd.DataFrame([features], columns=['Total', 'Pays', 'Ville', 'Couleur', 'Famille', 'SousFamille', 'Saison'])
    prediction = xgb_qty_model.predict(df_input)
    return prediction[0]

# Fonction pour effectuer la prédiction avec LSTM pour la quantité
def predict_lstm_qty(features):
    features = np.array(features).reshape(1, 1, -1)  # Reshape pour LSTM
    prediction = lstm_qty_model.predict(features)
    return prediction[0][0]

# Fonction pour effectuer la prédiction pour le total (idem que pour la quantité)
def predict_rf_total(features):
    df_input = pd.DataFrame([features], columns=['Total', 'Pays', 'Ville', 'Couleur', 'Famille', 'SousFamille', 'Saison'])
    prediction = rf_total_model.predict(df_input)
    return prediction[0]

def predict_xgb_total(features):
    df_input = pd.DataFrame([features], columns=['Total', 'Pays', 'Ville', 'Couleur', 'Famille', 'SousFamille', 'Saison'])
    prediction = xgb_total_model.predict(df_input)
    return prediction[0]

def predict_lstm_total(features):
    features = np.array(features).reshape(1, 1, -1)  # Reshape pour LSTM
    prediction = lstm_total_model.predict(features)
    return prediction[0][0]

# Route Flask pour la prédiction
@app.route('/predict', methods=['POST'])
def api_predict():
    data = request.json
    features = data['features']
    model_type = data.get('model_type', 'rf')  # "rf", "xgb", "lstm"
    prediction_type = data.get('prediction_type', 'quantity')  # "quantity" ou "total"
    
    # Encodage des features catégorielles
    for col, le in label_encoders.items():
        features[col] = le.transform([features[col]])

    # Effectuer la prédiction selon le modèle et le type de prédiction
    prediction = None
    if prediction_type == 'quantity':
        if model_type == 'rf':
            prediction = predict_rf_qty(features)
        elif model_type == 'xgb':
            prediction = predict_xgb_qty(features)
        elif model_type == 'lstm':
            prediction = predict_lstm_qty(features)
        else:
            return jsonify({"error": "Model type for quantity prediction is not supported"}), 400
    elif prediction_type == 'total':
        if model_type == 'rf':
            prediction = predict_rf_total(features)
        elif model_type == 'xgb':
            prediction = predict_xgb_total(features)
        else:
            return jsonify({"error": "Model type for total prediction is not supported"}), 400
    else:
        return jsonify({"error": "Prediction type is not supported"}), 400

    # Retourner la prédiction
    return jsonify({"prediction": prediction})

# Lancer l'application Flask
if __name__ == '__main__':
    app.run(debug=True)

