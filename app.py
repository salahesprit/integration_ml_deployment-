from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import json

from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from flask import abort

# =========================
# APP CONFIG
# =========================
app = Flask(__name__)
app.secret_key = "cle_secrete_session"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.login_view = "login_register"
login_manager.init_app(app)

# =========================
# USER MODEL
# =========================
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != "admin":
            abort(403)
        return f(*args, **kwargs)
    return decorated_function

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    nom = db.Column(db.String(100))
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default="staff") 

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# =========================
# LOAD MODELS & METRICS
# =========================
clv_pipeline = joblib.load("clv_pipeline.pkl")
cluster_pipeline = joblib.load("flight_cluster_pipeline.pkl")
plane_cluster_pipeline = joblib.load("cluster_pipeline.pkl")
pipeline = joblib.load("rul_pipeline.pkl")
features = joblib.load("features_all.pkl") 
feature_labels = {
    'setting1': 'Operating Setting 1',
    'setting2': 'Operating Setting 2',
    's2': 'Compressor Inlet Temperature',#
    's3': 'Fan Speed',#
    's4': 'Oil Pressure',#
    's6': 'Turbine Temperature',#
    's7': 'Fuel Flow Rate',
    's8': 'Vibration Sensor 1',
    's9': 'Vibration Sensor 2',
    's11': 'Exhaust Gas Temperature',#
    's12': 'Pressure Ratio',#
    's13': 'Throttle Position',
    's14': 'Intake Pressure',
    's15': 'Rotor Speed',
    's17': 'Cooling Airflow',
    's20': 'Oil Temperature',#
    's21': 'Vibration Sensor 3'
}
cluster_description = {
    0: "⚠️ Highly Degraded Engine (Critical – Immediate Maintenance)",
    1: "✅ Normal Operating Condition",
    2: "🟡 Progressive Degradation (Monitor Closely)",
    3: "🔴 Advanced Degradation (High Risk)"
}
print("🔹 Loading Churn pipeline...")
churn_model_package = joblib.load("churn_pipeline.pkl")
churn_pipeline = churn_model_package['pipeline']
churn_transformers = churn_model_package['transformers']
print("✅ Churn pipeline loaded.")



print("🔹 Loading Cluster Activity pipeline...")
cluster_activity_pipeline = joblib.load("cluster_activity_pipeline.pkl")
cluster_activity_info = joblib.load("cluster_activity_info.pkl")
print("✅ Cluster Activity pipeline loaded (k=3).")
with open("metrics.json", "r") as f:
    MODEL_METRICS = json.load(f)


churn_metrics_data = joblib.load("churn_metrics.pkl")
CHURN_METRICS = churn_metrics_data['all_models_comparison']
print("✅ Churn metrics loaded.")

print("✅ All models loaded successfully!")
# =========================
# LOGIN / REGISTER SINGLE PAGE
# =========================
from flask import send_from_directory
import os
@app.route('/assets/<path:filename>')
def custom_static(filename):
    return send_from_directory(os.path.join(app.root_path, 'assets'), filename)
@app.route("/auth", methods=["GET", "POST"])
def login_register():
    error = None

    if request.method == "POST":

        # LOGIN
        if "login-submit" in request.form:
            email = request.form["email"]
            password = request.form["password"]

            user = User.query.filter_by(email=email).first()
            if user and check_password_hash(user.password, password):
                login_user(user)
                if user.role == "admin":
                    return redirect(url_for("admin"))
                return redirect(url_for("index"))
            error = "Invalid email or password"

        # REGISTER (STAFF ONLY)
        elif "register-submit" in request.form:
            nom = request.form["nom"]
            email = request.form["email"]
            password = generate_password_hash(request.form["password"])

            if User.query.filter_by(email=email).first():
                error = "Email already registered"
            else:
                user = User(
                    nom=nom,
                    email=email,
                    password=password,
                    role="staff"
                )
                db.session.add(user)
                db.session.commit()
                login_user(user)
                return redirect(url_for("index"))

    return render_template("login_register.html", error=error)
# =========================
# LOGOUT
# =========================
@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login_register"))

@app.route("/")
@login_required
def index():
    return render_template("index.html")
# =========================
# PREDICTION PAGE (BOTH)
# =========================

@app.route("/predict/rul", methods=["GET", "POST"])
@login_required
def predict_rul():
    prediction = None
    error_msg = None

    if request.method == "POST":
        try:
            # Collect numeric inputs from the form
            input_data = {}
            for f in features:
                value = request.form.get(f, None)
                if value is None or value.strip() == "":
                    raise ValueError(f"Missing input for {feature_labels[f]}")
                

                # Only pass the model features to the pipeline
                input_data = {f: float(request.form[f]) for f in features}
                X = pd.DataFrame([input_data], columns=features)
                prediction = pipeline.predict(X)[0]


        except Exception as e:
            error_msg = str(e)

    return render_template(
        "predict_rul.html",
        features=features,
        feature_labels=feature_labels,
        prediction=prediction,
        error_msg=error_msg
    )

@app.route("/predict/clv", methods=["GET", "POST"])
@login_required
def predict_clv():
    clv = None

    if request.method == "POST":
        X = pd.DataFrame([{
            "Salary": float(request.form["salary"]),
            "Enrollment Month": int(request.form["enroll_month"]),
            "Enrollment Year": int(request.form["enroll_year"]),
            "Education": request.form["education"],
            "Gender": request.form["gender"],
            "Marital Status": request.form["marital"],
            "Loyalty Card": request.form["loyalty_card"]
        }])

        y = clv_pipeline.predict(X)
        clv = float(np.expm1(y[0]))

    return render_template("predict_clv.html", clv=clv)

# ---- CHURN ----
@app.route("/predict/churn", methods=["GET", "POST"])
@login_required
def predict_churn():
    churn = None
    score = None
    interpretation = None
    churn_proba = None

    if request.method == "POST":
        try:
            X = pd.DataFrame([{
                'Total Flights': float(request.form["total_flights"]),
                'Distance': float(request.form["distance"]),
                'Points Accumulated': float(request.form["points_accumulated"]),
                'Points Redeemed': float(request.form["points_redeemed"]),
                'Dollar Cost Points Redeemed': float(request.form["dollar_cost"]),
                'Enrollment Year': int(request.form["enrollment_year"]),
                'Active_Years': int(request.form["active_years"]),
                'CLV': float(request.form["clv"]),
                'Month': int(request.form.get("month", 1)),
                'Education_encoded': int(request.form["education_encoded"]),
                'Gender_Female': int(request.form["gender_female"]),
                'Gender_Male': int(request.form["gender_male"]),
                'Marital Status_Single': int(request.form["marital_single"]),
                'Enrollment Type_Standard': int(request.form["enrollment_standard"]),
                'Enrollment Type_2018 Promotion': int(request.form["enrollment_promo"])
            }])

            # Réorganisation des colonnes
            expected_order = churn_model_package["selected_features"]
            X = X[expected_order]

            # Probabilité
            churn_proba = churn_pipeline.predict_proba(X)[:, 1][0]

            # Seuil réaliste
            churn_threshold = 0.12

            # Décision
            if churn_proba >= churn_threshold:
                churn = 1
            else:
                churn = 0

            # Score pour compatibilité UI
            score = min(churn_proba / churn_threshold, 1.0)

            # =========================
            # 🎯 INTERPRÉTATION
            # =========================
            if churn == 1:
                if churn_proba >= 0.20:
                    interpretation = f"""
                    <div style="text-align:center;">
                        <div style="font-size:4rem;">🚨</div>
                        <h2 style="color:#dc2626;">YES - Customer Will Churn</h2>
                        <p>Churn Probability: <strong>{churn_proba*100:.1f}%</strong></p>
                        <div style="background:#fee2e2;padding:15px;border-left:4px solid #dc2626;">
                            <strong>Very High Risk</strong><br>
                            Immediate action required.
                        </div>
                    </div>
                    """
                else:
                    interpretation = f"""
                    <div style="text-align:center;">
                        <div style="font-size:4rem;">⚠️</div>
                        <h2 style="color:#ea580c;">YES - Customer Will Churn</h2>
                        <p>Churn Probability: <strong>{churn_proba*100:.1f}%</strong></p>
                        <div style="background:#ffedd5;padding:15px;border-left:4px solid #ea580c;">
                            <strong>High Risk</strong><br>
                            Consider retention actions.
                        </div>
                    </div>
                    """
            else:
                if churn_proba >= 0.08:
                    interpretation = f"""
                    <div style="text-align:center;">
                        <div style="font-size:4rem;">✅</div>
                        <h2 style="color:#ca8a04;">NO - Customer Will Stay</h2>
                        <p>Churn Probability: <strong>{churn_proba*100:.1f}%</strong></p>
                        <div style="background:#fef3c7;padding:15px;border-left:4px solid #ca8a04;">
                            <strong>Moderate Risk</strong><br>
                            Monitor engagement.
                        </div>
                    </div>
                    """
                else:
                    interpretation = f"""
                    <div style="text-align:center;">
                        <div style="font-size:4rem;">😊</div>
                        <h2 style="color:#16a34a;">NO - Customer Will Stay</h2>
                        <p>Churn Probability: <strong>{churn_proba*100:.1f}%</strong></p>
                        <div style="background:#dcfce7;padding:15px;border-left:4px solid #16a34a;">
                            <strong>Low Risk</strong><br>
                            Loyal customer.
                        </div>
                    </div>
                    """

            print(f"🔍 Probability: {churn_proba*100:.2f}%")
            print(f"🔍 Result: {'WILL CHURN' if churn else 'WILL STAY'}")

        except Exception as e:
            print(f"❌ Churn error: {e}")
            interpretation = f"Error: {str(e)}"

    return render_template(
        "predict_churn.html",
        churn=churn,
        score=score,
        interpretation=interpretation,
        churn_proba=(churn_proba * 100) if churn_proba is not None else None
    )
@app.route("/predict/plane-cluster", methods=["GET", "POST"])
@login_required
def predict_plane_cluster():
    rul_prediction = None
    cluster = None
    description = None
    error_msg = None

    if request.method == "POST":
        try:
            # 1️⃣ Collect raw user inputs and convert to float
            input_data = {}
            for f in features:
                value = request.form.get(f)
                if value is None or value.strip() == "":
                    raise ValueError(f"Missing value for {feature_labels[f]}")
                input_data[f] = float(value)

            # 2️⃣ Create DataFrame with correct feature order
            X = pd.DataFrame([input_data], columns=features)

            # 3️⃣ Make predictions
            rul_prediction = float(pipeline.predict(X)[0])
            cluster = int(plane_cluster_pipeline.predict(X)[0])
            description = cluster_description.get(cluster, "Unknown engine state")

        except Exception as e:
            error_msg = str(e)
            print("Error in plane cluster prediction:", error_msg)  # 🔹 Print error to console

    # 4️⃣ Render template and pass error_msg to show in HTML
    return render_template(
        "predict_plane_cluster.html",
        features=features,
        feature_labels=feature_labels,
        rul_prediction=rul_prediction,
        cluster=cluster,
        description=description,
        error_msg=error_msg
    )

@app.route("/predict/flight-cluster", methods=["GET", "POST"])
@login_required
def predict_flight_cluster():
    cluster = None

    if request.method == "POST":
        X = pd.DataFrame([{
            "Airline": request.form["airline"],
            "Flight": int(request.form["flight"]),
            "AirportFrom": request.form["airport_from"],
            "AirportTo": request.form["airport_to"],
            "DayOfWeek": int(request.form["day"]),
            "Time": int(request.form["time"]),
            "Length": int(request.form["length"]),
            "Delay": int(request.form["delay"])
        }])

        cluster = int(cluster_pipeline.predict(X)[0])

    return render_template("predict_flight_cluster.html", cluster_flight=cluster)

# ---- CUSTOMER CLUSTER ----
@app.route("/predict/customer_cluster", methods=["GET", "POST"])
@login_required
def predict_customer_cluster():
    cluster = None
    name = None
    description = None

    if request.method == "POST":
        X = pd.DataFrame([{
            'Month': 6,
            'Total Flights': float(request.form["total_flights"]),
            'Distance': float(request.form["distance"]),
            'Points Accumulated': float(request.form["points_accumulated"]),
            'Points Redeemed': float(request.form["points_redeemed"]),
            'Dollar Cost Points Redeemed': float(request.form["dollar_cost"]),
            'Year': int(request.form["year"])
        }])

        cluster = int(cluster_activity_pipeline.predict(X)[0])
        name = cluster_activity_info["cluster_names"][cluster]
        description = {
            0: "Clients très engagés",
            1: "Grands voyageurs",
            2: "Clients peu actifs"
        }[cluster]

    return render_template(
        "predict_customer_cluster.html",
        cluster=cluster,
        name=name,
        description=description
    )

# =========================
# MODELS PAGE (ADMIN ONLY)
# =========================
@app.route("/models")
@login_required
def models():
    '''if current_user.role != "admin":
        return "Access Denied", 403'''
    selected_model = request.args.get("model", "RandomForest")
    metrics = MODEL_METRICS.get(selected_model, {})
    return render_template(
        "models.html",
        models=list(MODEL_METRICS.keys()),
        selected_model=selected_model,
        metrics=metrics
    )
@app.route("/models_churn", methods=["GET"])
def models_churn():
    selected_model = request.args.get("model", "Random Forest")
    metrics = {}
    if selected_model in CHURN_METRICS:
        model_metrics = CHURN_METRICS[selected_model]
        if 'Error' not in model_metrics:
            metrics = {
                'Accuracy': f"{model_metrics.get('Accuracy', 0):.4f}",
                'Precision': f"{model_metrics.get('Precision', 0):.4f}",
                'Recall': f"{model_metrics.get('Recall', 0):.4f}",
                'F1-Score': f"{model_metrics.get('F1-Score', 0):.4f}",
                'ROC-AUC': f"{model_metrics.get('ROC-AUC', 0):.4f}"
            }
        else:
            metrics = {'Error': model_metrics['Error']}
    return render_template(
        "models_churn.html",
        models=list(CHURN_METRICS.keys()),
        selected_model=selected_model,
        metrics=metrics
    )
# =========================
# SATISFACTION ANALYSIS
# =========================
# -*- coding: utf-8 -*-
"""
Application Flask - Airline ML Project - VERSION ADAPTÉE (fichiers directs)
"""

from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np
import pandas as pd
import os
import plotly.graph_objects as go
from collections import Counter
MODELS_DIR = 'models'
UNSUPERVISED_DIR = os.path.join(MODELS_DIR, 'unsupervised')

# FEATURES SUPERVISÉS (23 features) - ORDRE EXACT DU SCALER
SUPERVISED_FEATURES_SATISFIED = [
    "Age", "Flight Distance", "Seat comfort", "Departure/Arrival time convenient",
    "Food and drink", "Gate location", "Inflight wifi service", "Inflight entertainment",
    "Online support", "Ease of Online booking", "On-board service", "Leg room service",
    "Baggage handling", "Checkin service", "Cleanliness", "Online boarding",
    "Departure Delay in Minutes", "Arrival Delay in Minutes",
    "Gender_Female", "Gender_Male", "Customer_loyalty",
    "Type of Travel_Personal Travel", "Class_encoded"
]

# FEATURES NON SUPERVISÉS (13 features)
UNSUPERVISED_FEATURES_SATISFIED = [
    "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes",
    "Seat comfort", "Food and drink", "Inflight wifi service", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling", "Checkin service",
    "Cleanliness", "Online boarding"
]

# ============================================================================
# CHARGEMENT DES MODÈLES
# ============================================================================

def load_scaler():
    """Charger le StandardScaler utilisé lors de l'entraînement"""
    scaler_path = os.path.join(MODELS_DIR, 'supervised', 'scaler.pkl')
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        if hasattr(scaler, 'feature_names_in_'):
            print(f"✅ Scaler chargé avec {len(scaler.feature_names_in_)} features")
        else:
            print(f"✅ Scaler chargé (ancien format)")
        
        return scaler
    else:
        print(f"⚠️  Scaler non trouvé")
        return None

def load_supervised_models():
    """Charger tous les modèles supervisés"""
    models_info = {}
    supervised_path = os.path.join(MODELS_DIR, 'supervised')
    
    model_names = {
        'logistic_regression': 'Logistic Regression',
        'knn': 'K-Nearest Neighbors',
        'svm': 'Support Vector Machine',
        'random_forest': 'Random Forest',
        'xgboost': 'XGBoost'
    }
    
    for model_file, display_name in model_names.items():
        try:
            model_path = os.path.join(supervised_path, f'{model_file}.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                
                metrics_path = os.path.join(supervised_path, f'{model_file}_metrics.json')
                if os.path.exists(metrics_path):
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)
                else:
                    metrics = {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.82, 'f1_score': 0.82}
                
                models_info[model_file] = {
                    'model': model,
                    'name': display_name,
                    'metrics': metrics
                }
                print(f"   ✅ {display_name} chargé")
        except Exception as e:
            print(f"   ❌ Erreur {model_file}: {e}")
    
    return models_info

def load_best_clustering_model():
    """Charger le modèle de clustering (fichiers directs dans unsupervised/)"""
    print(f"\n🏆 Chargement du modèle de clustering")
    
    if not os.path.exists(UNSUPERVISED_DIR):
        print(f"   ❌ Dossier {UNSUPERVISED_DIR} non trouvé")
        return None, None, None
    
    try:
        # Charger les métadonnées
        metadata_path = os.path.join(UNSUPERVISED_DIR, 'metadata.json')
        if not os.path.exists(metadata_path):
            print(f"   ❌ metadata.json non trouvé dans {UNSUPERVISED_DIR}")
            return None, None, None
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        model_name = metadata.get('model_name', 'unknown')
        print(f"   📊 Modèle: {model_name.upper()}")
        
        # Charger le modèle
        model_path = os.path.join(UNSUPERVISED_DIR, 'model.pkl')
        if not os.path.exists(model_path):
            print(f"   ❌ model.pkl non trouvé")
            return None, None, None
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"   ✅ Modèle chargé")
        
        # Charger le PCA
        pca_path = os.path.join(UNSUPERVISED_DIR, 'pca.pkl')
        if not os.path.exists(pca_path):
            print(f"   ❌ pca.pkl non trouvé")
            return None, None, None
        
        with open(pca_path, 'rb') as f:
            pca = pickle.load(f)
        print(f"   ✅ PCA chargé")
        
        # Charger les labels
        labels_path = os.path.join(UNSUPERVISED_DIR, 'labels.pkl')
        if not os.path.exists(labels_path):
            print(f"   ❌ labels.pkl non trouvé")
            return None, None, None
        
        with open(labels_path, 'rb') as f:
            labels = pickle.load(f)
        print(f"   ✅ Labels chargés: {len(labels)} points")
        
        best_model_info = {
            'model': model,
            'pca': pca,
            'labels': labels,
            'metadata': metadata,
            'model_name': model_name,
            'model_dir': UNSUPERVISED_DIR
        }
        
        return best_model_info, metadata, labels
    
    except Exception as e:
        print(f"   ❌ Erreur chargement: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

# Charger tous les modèles au démarrage
print("\n" + "="*60)
print("🔄 CHARGEMENT DES MODÈLES")
print("="*60)

supervised_models = load_supervised_models()
scaler = load_scaler()
best_clustering_model, best_clustering_metadata, best_clustering_labels = load_best_clustering_model()

print("="*60 + "\n")



@app.route('/supervised')  # ← NOUVELLE ROUTE
def supervisedSATIFACTION():
    """Page XGBoost Premium (sans mentionner XGBoost)"""
    return render_template('supervised_satistaction.html')

@app.route('/unsupervised')
def unsupervisedSATIFACTION():
    """Page du meilleur modèle non supervisé"""
    return render_template('unpervised_satifaction.html')

# ============================================================================
# API - SUPERVISED LEARNING
# ============================================================================

@app.route('/api/predict/satisfaction', methods=['POST'])
def predictsatifaction():
    """Prédiction avec modèles supervisés"""
    try:
        data = request.json
        model_name = data.get('model')
        features = data.get('features')
        
        if model_name not in supervised_models:
            return jsonify({'error': 'Modèle non trouvé'}), 404
        
        if scaler is None:
            return jsonify({'error': 'Scaler non disponible'}), 500
        
        model = supervised_models[model_name]['model']
        
        # Traitement des features (dict ou list)
        if isinstance(features, dict):
            if hasattr(scaler, 'feature_names_in_'):
                expected_features = list(scaler.feature_names_in_)
            else:
                expected_features = SUPERVISED_FEATURES_SATISFIED
            
            try:
                feature_values = [features[col] for col in expected_features]
                X = pd.DataFrame([feature_values], columns=expected_features)
            except KeyError as e:
                return jsonify({
                    'error': f'Feature manquante: {str(e)}',
                    'expected_features': expected_features
                }), 400
        
        elif isinstance(features, list):
            if len(features) != len(SUPERVISED_FEATURES_SATISFIED):
                return jsonify({
                    'error': f'Nombre de features incorrect. Attendu: {len(SUPERVISED_FEATURES_SATISFIED)}, Reçu: {len(features)}'
                }), 400
            
            if hasattr(scaler, 'feature_names_in_'):
                expected_features = list(scaler.feature_names_in_)
            else:
                expected_features = SUPERVISED_FEATURES_SATISFIED
            
            X = pd.DataFrame([features], columns=expected_features)
        
        else:
            return jsonify({'error': 'Format de features invalide'}), 400
        
        # Normalisation et prédiction
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        
        prediction_proba = None
        if hasattr(model, 'predict_proba'):
            prediction_proba = model.predict_proba(X_scaled)[0].tolist()
        
        result = {
            'prediction': int(prediction),
            'prediction_label': 'Satisfait' if prediction == 1 else 'Non Satisfait',
            'probabilities': prediction_proba,
            'model': supervised_models[model_name]['name']
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"❌ Erreur prédiction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_info/<model_name>')
def model_info(model_name):
    """Obtenir les informations d'un modèle supervisé"""
    if model_name in supervised_models:
        return jsonify({
            'name': supervised_models[model_name]['name'],
            'metrics': supervised_models[model_name]['metrics']
        })
    return jsonify({'error': 'Modèle non trouvé'}), 404

# ============================================================================
# API - UNSUPERVISED LEARNING
# ============================================================================

@app.route('/api/best_model_info')
def best_model_info():
    """Retourne les informations du modèle de clustering"""
    try:
        if best_clustering_metadata is None:
            return jsonify({'error': 'Modèle non disponible'}), 404
        
        return jsonify({
            'model_name': best_clustering_metadata.get('model_name', 'unknown'),
            'n_clusters': best_clustering_metadata.get('n_clusters', 0),
            'n_samples': best_clustering_metadata.get('n_samples', 0),
            'n_features': best_clustering_metadata.get('n_features', 0),
            'silhouette_score': best_clustering_metadata.get('silhouette_score', 0),
            'davies_bouldin_score': best_clustering_metadata.get('davies_bouldin_score', 0),
            'calinski_harabasz_score': best_clustering_metadata.get('calinski_harabasz_score', 0),
            'global_score': best_clustering_metadata.get('global_score', 0),
            'noise_percentage': best_clustering_metadata.get('noise_percentage', 0),
            'saved_date': best_clustering_metadata.get('saved_date', 'N/A')
        })
    
    except Exception as e:
        print(f"❌ Erreur best_model_info: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/cluster_predict/satisfaction', methods=['POST'])
def cluster_predictsatifaction():
    """Prédiction de cluster"""
    try:
        if best_clustering_model is None:
            return jsonify({'error': 'Modèle non disponible'}), 404
        
        data = request.json
        features = data.get('features')
        
        if not features or len(features) != len(UNSUPERVISED_FEATURES_SATISFIED):
            return jsonify({
                'error': f'Attendu {len(UNSUPERVISED_FEATURES_SATISFIED)} features, reçu {len(features) if features else 0}',
                'expected_features': UNSUPERVISED_FEATURES_SATISFIED
            }), 400
        
        X = np.array([features])
        model_name = best_clustering_model['model_name']
        model = best_clustering_model['model']
        
        print(f"\n🔍 Prédiction cluster - Modèle: {model_name.upper()}")
        
        # Prédiction selon le type de modèle
        if model_name in ['dbscan', 'hac']:
            labels = best_clustering_model['labels']
            valid_labels = [l for l in labels if l != -1]
            
            if len(valid_labels) == 0:
                return jsonify({'error': 'Aucun cluster valide'}), 400
            
            cluster = Counter(valid_labels).most_common(1)[0][0]
            print(f"   ⚠️  {model_name.upper()} ne supporte pas predict() - cluster le plus fréquent: {cluster}")
        else:
            cluster = model.predict(X)[0]
            print(f"   ✅ Cluster prédit: {cluster}")
        
        # Obtenir les infos du cluster
        cluster_info = None
        if 'cluster_statistics' in best_clustering_metadata:
            cluster_key = f'cluster_{cluster}' if cluster != -1 else 'noise'
            if cluster_key in best_clustering_metadata['cluster_statistics']:
                cluster_info = best_clustering_metadata['cluster_statistics'][cluster_key]
        
        result = {
            'cluster': int(cluster),
            'cluster_info': cluster_info,
            'model': model_name.upper()
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"❌ Erreur cluster_predict: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/pca_data/<model_name>')
def pca_data(model_name):
    """Obtenir les données PCA 3D"""
    try:
        if best_clustering_model is None:
            return jsonify({'error': 'Modèle non disponible'}), 404
        
        pca = best_clustering_model['pca']
        labels = best_clustering_model['labels']
        
        # Chercher pca_data.pkl
        pca_data_path = os.path.join(UNSUPERVISED_DIR, 'pca_data.pkl')
        
        if os.path.exists(pca_data_path):
            print(f"   📂 Chargement PCA data depuis: {pca_data_path}")
            with open(pca_data_path, 'rb') as f:
                X_pca_3d = pickle.load(f)
        else:
            # Générer à partir du dataset
            print(f"   ⚠️  PCA data non trouvé, génération à partir du dataset...")
            
            possible_paths = [
                'data/preprocessed_data.csv',  # Dataset prétraité (préféré)
                'preprocessed_data.csv',
                'data/Invistico_Airline.csv',  # Dataset brut (sera nettoyé)
                'Invistico_Airline.csv',
                '../data/preprocessed_data.csv',
                'data/processed/preprocessed_data.csv'
            ]
            
            dataset_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    dataset_path = path
                    break
            
            if dataset_path is None:
                return jsonify({
                    'error': 'Dataset non trouvé. Placez preprocessed_data.csv dans le dossier data/',
                    'searched_paths': possible_paths
                }), 404
            
            print(f"   📂 Dataset trouvé: {dataset_path}")
            df = pd.read_csv(dataset_path)
            print(f"   📊 Dataset chargé: {df.shape}")
            
            # Vérifier les features
            missing_features = [f for f in UNSUPERVISED_FEATURES_SATISFIED if f not in df.columns]
            if missing_features:
                return jsonify({
                    'error': f'Features manquantes: {missing_features}'
                }), 500
            
            # Extraire les features
            X_unsupervised = df[UNSUPERVISED_FEATURES_SATISFIED].copy()
            
            # Nettoyer les valeurs manquantes
            n_missing_before = X_unsupervised.isnull().sum().sum()
            if n_missing_before > 0:
                print(f"   ⚠️  Valeurs manquantes détectées: {n_missing_before}")
                # Remplir avec la médiane de chaque colonne
                X_unsupervised = X_unsupervised.fillna(X_unsupervised.median())
                print(f"   ✅ Valeurs manquantes remplacées par la médiane")
            
            X_unsupervised = X_unsupervised.values
            
            # Appliquer PCA
            X_pca_3d = pca.transform(X_unsupervised)
            print(f"   ✅ PCA généré: {X_pca_3d.shape}")
            
            # IMPORTANT : Utiliser seulement les N premières lignes correspondant aux labels
            n_labels = len(labels)
            if len(X_pca_3d) > n_labels:
                print(f"   ⚠️  Dataset ({len(X_pca_3d)}) > Labels ({n_labels})")
                print(f"   ✂️  Troncature à {n_labels} lignes")
                X_pca_3d = X_pca_3d[:n_labels]
        
        # Vérifier la cohérence
        if len(X_pca_3d) != len(labels):
            return jsonify({
                'error': f'Incompatibilité taille: PCA={len(X_pca_3d)}, Labels={len(labels)}',
                'help': 'Le dataset utilisé diffère de celui utilisé pour entraîner le modèle'
            }), 500
        
        # Échantillonner
        max_points = 1500
        if len(X_pca_3d) > max_points:
            np.random.seed(42)
            indices = np.random.choice(len(X_pca_3d), max_points, replace=False)
            X_pca_3d_sample = X_pca_3d[indices]
            labels_sample = labels[indices]
        else:
            X_pca_3d_sample = X_pca_3d
            labels_sample = labels
        
        print(f"   ✅ Visualisation: {len(X_pca_3d_sample)} points")
        
        # Créer visualisation Plotly
        fig = go.Figure(data=[go.Scatter3d(
            x=X_pca_3d_sample[:, 0],
            y=X_pca_3d_sample[:, 1],
            z=X_pca_3d_sample[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=labels_sample,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Cluster"),
                line=dict(color='white', width=0.3)
            ),
            text=[f'Cluster: {label}' for label in labels_sample],
            hovertemplate='<b>PC1:</b> %{x:.2f}<br><b>PC2:</b> %{y:.2f}<br><b>PC3:</b> %{z:.2f}<br>%{text}<extra></extra>'
        )])
        
        fig.update_layout(
            title=f'PCA 3D - {model_name.upper()}',
            scene=dict(
                xaxis_title='Composante Principale 1',
                yaxis_title='Composante Principale 2',
                zaxis_title='Composante Principale 3',
                bgcolor='rgba(240, 240, 255, 0.9)'
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12),
            height=650,
            margin=dict(l=0, r=0, t=50, b=0)
        )
        
        return jsonify({'plotly_json': fig.to_json()})
    
    except Exception as e:
        print(f"❌ Erreur PCA data: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/cluster_statistics/<model_name>')
def cluster_statistics(model_name):
    """Obtenir les statistiques des clusters"""
    try:
        if best_clustering_metadata is None:
            return jsonify({'error': 'Métadonnées non disponibles'}), 404
        
        if 'cluster_statistics' not in best_clustering_metadata:
            return jsonify({'error': 'Statistiques non disponibles'}), 404
        
        cluster_stats = {}
        for cluster_name, stats in best_clustering_metadata['cluster_statistics'].items():
            if cluster_name != 'noise':
                cluster_id = cluster_name.replace('cluster_', '')
                cluster_stats[cluster_id] = {
                    'cluster_name': f'Profil {int(cluster_id) + 1}',
                    'size': stats['size'],
                    'percentage': stats['percentage'],
                    'satisfaction_rate': stats.get('satisfaction_rate', 0)
                }
        
        return jsonify(cluster_stats)
    
    except Exception as e:
        print(f"❌ Erreur statistiques: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ROUTES DE DIAGNOSTIC
# ============================================================================

@app.route('/api/models_status')
def models_status():
    """Diagnostic"""
    supervised_status = {}
    for name, info in supervised_models.items():
        supervised_status[name] = {
            'name': info['name'],
            'loaded': True,
            'has_metrics': 'metrics' in info
        }
    
    clustering_status = {
        'loaded': best_clustering_model is not None,
        'model_name': best_clustering_model['model_name'] if best_clustering_model else None,
        'n_clusters': best_clustering_metadata.get('n_clusters') if best_clustering_metadata else None
    }
    
    return jsonify({
        'supervised_models': supervised_status,
        'clustering_model': clustering_status,
        'scaler_loaded': scaler is not None,
        'unsupervised_directory': UNSUPERVISED_DIR
    })

# ============================================================================
# GESTION DES ERREURS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Route non trouvée'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Erreur interne du serveur'}), 500

# =========================
# POWER BI (ADMIN ONLY)
# =========================
# ADMIN DASHBOARD
# =========================
@app.route("/admin")
@login_required
@admin_required
def admin():
    return render_template("bi_dashboard.html")

# =========================
# INIT DB
# =========================
with app.app_context():
    db.create_all()

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)
