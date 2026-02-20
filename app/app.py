# ================================
# IMPORT REQUIRED LIBRARIES
# ================================

import os
import numpy as np
import sqlite3
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    session,
    url_for,
    send_from_directory,
    jsonify
)

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

from google import genai


#
print("API KEY:", os.getenv("GEMINI_API_KEY"))
#


# ================================
# INITIALIZE FLASK APP
# ================================

app = Flask(__name__)

# Secret key for session management
app.secret_key = "secret_key_for_project"


# ================================
# CONFIGURE GEMINI AI (CHATBOT)
# ================================

# Create Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


#
# DEBUG: List available models
models = client.models.list()
for m in models:
    print("AVAILABLE MODEL:", m.name)

#



# ================================
# DEFINE PROJECT PATHS
# ================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "weed_resnet50_model.keras")
DB_PATH = os.path.join(BASE_DIR, "predictions.db")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure uploads folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ================================
# LOAD WEED CLASSIFICATION MODEL
# ================================

# IMPORTANT:
# We rename ML model to avoid conflict with chatbot model
weed_model = load_model(MODEL_PATH)

# Class labels (must match training order)
class_labels = {
    0: "Black-grass",
    1: "Charlock",
    2: "Cleavers",
    3: "Common Chickweed",
    4: "Common wheat",
    5: "Fat Hen",
    6: "Loose Silky-bent",
    7: "Maize",
    8: "Scentless Mayweed",
    9: "Shepherd’s Purse",
    10: "Small-flowered Cranesbill",
    11: "Sugar beet"
}

weed_details = {
    "Black-grass": {
        "type": "Weed",
        "description": "Black-grass is a competitive weed commonly found in cereal crops.",
        "damage": "Reduces crop yield by competing for nutrients and water.",
        "control": "Use crop rotation, manual removal, and selective herbicides."
    },
    "Charlock": {
        "type": "Weed",
        "description": "Charlock is a fast-growing weed found in cultivated fields.",
        "damage": "Competes with crops and reduces soil nutrients.",
        "control": "Early removal and appropriate herbicide application."
    },
    "Cleavers": {
        "type": "Weed",
        "description": "Cleavers cling to crops and grow rapidly.",
        "damage": "Lodges crops and makes harvesting difficult.",
        "control": "Manual weeding and pre-emergent herbicides."
    },
    "Common Chickweed": {
        "type": "Weed",
        "description": "A low-growing weed that spreads quickly.",
        "damage": "Reduces crop growth by nutrient competition.",
        "control": "Mulching and shallow cultivation."
    },
    "Fat Hen": {
        "type": "Weed",
        "description": "A broad-leaved weed common in farmlands.",
        "damage": "High nutrient uptake reduces crop productivity.",
        "control": "Hand weeding and organic mulching."
    },
    "Loose Silky-bent": {
        "type": "Weed",
        "description": "A grass weed affecting cereal crops.",
        "damage": "Competes strongly for nitrogen.",
        "control": "Crop rotation and herbicide control."
    },
    "Scentless Mayweed": {
        "type": "Weed",
        "description": "A daisy-like weed common in disturbed soils.",
        "damage": "Reduces yield and spreads rapidly.",
        "control": "Mechanical removal and herbicides."
    },
    "Shepherd’s Purse": {
        "type": "Weed",
        "description": "A small weed with heart-shaped seed pods.",
        "damage": "Competes with crops during early stages.",
        "control": "Manual removal and field sanitation."
    },
    "Small-flowered Cranesbill": {
        "type": "Weed",
        "description": "A spreading weed with small flowers.",
        "damage": "Interferes with crop establishment.",
        "control": "Hand weeding and shallow tillage."
    },
    "Common wheat": {
        "type": "Crop",
        "description": "Wheat is a major cereal crop cultivated worldwide.",
        "damage": "Healthy crop – no action required.",
        "control": "Maintain proper irrigation and fertilization."
    },
    "Maize": {
        "type": "Crop",
        "description": "Maize is a staple food crop grown globally.",
        "damage": "Healthy crop – no action required.",
        "control": "Ensure good soil nutrition and weed-free fields."
    },
    "Sugar beet": {
        "type": "Crop",
        "description": "Sugar beet is grown for sugar production.",
        "damage": "Healthy crop – no action required.",
        "control": "Regular field monitoring and irrigation."
    }
}


# Home page route
@app.route("/")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")

# Image Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    # Ensure user is logged in
    if "user" not in session:
        return redirect(url_for("login"))
    
    if "image" not in request.files:
        return "No file uploaded"

    file = request.files["image"]
    if file.filename == "":
        return "No file selected"

    # Save uploaded image
    img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(img_path)

    # Preprocess image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    predictions = weed_model.predict(img_array)
    predicted_class = np.argmax(predictions)
    confidence = np.max(predictions)

    result = class_labels[predicted_class]
    details = weed_details.get(result, {})

    # Save prediction to database (USER-WISE)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (username, image_name, prediction, confidence, timestamp)
        VALUES (?, ?, ?, ?, ?)
    """, (
        session["user"],          #USER LINKED HERE
        file.filename,
        result,
        f"{confidence * 100:.2f}%",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        prediction=result,
        confidence=f"{confidence * 100:.2f}%",
        image_filename=file.filename,
        details=details
    )

#Server Uploads Images
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

#History route
@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT image_name, prediction, confidence, timestamp
        FROM predictions
        WHERE username = ?
        ORDER BY id DESC
    """, (session["user"],))
    records = cursor.fetchall()
    conn.close()

    return render_template("history.html", records=records)

# ================================
# CHATBOT PAGE ROUTE (UI)
# ================================

@app.route("/chatbot")
def chatbot():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("chatbot.html")


# ================================
# CHATBOT API ROUTE (AJAX)
# ================================

@app.route("/chat", methods=["POST"])
def chat():

    if "user" not in session:
        return jsonify({"reply": "Please login to use the chatbot."})

    try:
        user_message = request.json.get("message")

        prompt = f"""
        You are an AI agricultural assistant specialized in weed control.
        Keep answers short and practical.
        Question: {user_message}
        """

        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )

        return jsonify({"reply": response.text})

    except Exception as e:
        print("FULL ERROR:", e)
        return jsonify({"reply": "AI service is temporarily unavailable."})


#Register route
@app.route("/register", methods=["GET", "POST"])
def register():
    message = ""
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, password)
            )
            conn.commit()
            conn.close()
            message = "Registration successful. Please login."
        except:
            message = "Username already exists."

    return render_template("register.html", message=message)

#Login route
@app.route("/login", methods=["GET", "POST"])
def login():
    message = ""
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        )
        user = cursor.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("index"))
        else:
            message = "Invalid username or password"

    return render_template("login.html", message=message)

#Logout route
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ================================
# DATABASE INITIALIZATION
# ================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    """)

    # Predictions table (USER-WISE)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            image_name TEXT,
            prediction TEXT,
            confidence TEXT,
            timestamp TEXT
        )
    """)

    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    app.run(debug=True, use_reloader=False)

