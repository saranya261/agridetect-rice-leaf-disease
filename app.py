from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from dotenv import load_dotenv
from database import (save_scan, get_user_history, get_user_profile,
                      update_user_profile, register_user, login_user,
                      clear_user_history, get_user_stats)
import os, io, uuid
import numpy as np
import tensorflow as tf
from PIL import Image, ImageStat
from scipy.ndimage import convolve
from groq import Groq
import requests

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "agridetect-secret-2026")

client_groq     = Groq(api_key=os.getenv("GROQ_API"))
WEATHER_API_KEY = os.getenv("WEATHER_API")

# ── Load Model ────────────────────────────────────────────────
print("Loading MobileNetV3 model...")
MODEL_PATH = "rice_model_v3.keras"
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    url = "https://github.com/saranya261/agridetect-rice-leaf-disease/releases/download/v1.0/rice_model_v3.keras"
    r = requests.get(url, stream=True)
    r.raise_for_status()
    with open(MODEL_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Model downloaded!")

model = tf.keras.models.load_model(MODEL_PATH)
print("✅ MobileNetV3 model loaded")

# ── Disease Info ──────────────────────────────────────────────
DISEASE_INFO = {
    "Bacterial Leaf Blight": {
        "fertilizer": "Streptomycin Spray",
        "about"     : "Bacterial Leaf Blight is a major disease that causes wilting and death of leaves and stems in rice crops.",
        "why"       : "Triggered by bacteria Xanthomonas oryzae entering through wounds, spreading quickly during heavy rain and flooding.",
        "tips"      : "Use disease-free seeds, sanitize farm equipment regularly, and remove infected plant debris immediately.",
        "symptoms"  : ["Yellow to white stripes along leaf margins","Leaves turn yellow and dry from tips","Wilting of leaves and seedlings","Milky or opaque droplets on young leaves in morning","Leaves roll inward and dry out"]
    },
    "Brown Spot": {
        "fertilizer": "Potassium Fertilizer + Mancozeb Spray",
        "about"     : "Brown spot appears as small oval to dark brown lesions on leaves, reducing crop yield significantly.",
        "why"       : "Caused by fungus Bipolaris oryzae, heavily prevalent in nutrient-deficient and poorly drained soils.",
        "tips"      : "Ensure balanced soil nutrition, apply adequate potassium, and treat seeds before sowing.",
        "symptoms"  : ["Small oval or circular brown spots on leaves","Spots have yellow halo around brown center","Spots appear on leaf blades and leaf sheaths","Severe infection causes leaves to turn brown","Seeds may also show brown discoloration"]
    },
    "Healthy Rice Leaf": {
        "fertilizer": "No treatment needed",
        "about"     : "The plant is perfectly healthy with no signs of fungal, bacterial, or viral infections.",
        "why"       : "Optimal environmental conditions, good soil quality, and proper farming practices.",
        "tips"      : "Continue your current watering schedule, maintain regular weeding, and keep monitoring for early disease signs.",
        "symptoms"  : ["Leaves are uniformly bright green","No spots, lesions or discoloration","Leaf edges are smooth and intact","Plant stands upright with no wilting","No unusual odor or pest presence"]
    },
    "Leaf Blast": {
        "fertilizer": "Tricyclazole Fungicide",
        "about"     : "Leaf Blast is one of the most destructive diseases of rice worldwide, affecting leaves, nodes, and panicles.",
        "why"       : "Caused by fungus Magnaporthe oryzae, thriving in high humidity and prolonged leaf wetness.",
        "tips"      : "Avoid excessive nitrogen fertilizer, plant resistant varieties, and maintain proper field spacing.",
        "symptoms"  : ["Diamond or spindle-shaped lesions on leaves","Spots have gray or white center with brown border","Lesions may have yellow halo","Affected areas dry out and die","Nodes turn black and break easily"]
    },
    "Leaf scald": {
        "fertilizer": "Copper Fungicide Spray",
        "about"     : "Leaf scald causes large zonate lesions on leaves, starting from the tips, reducing photosynthesis.",
        "why"       : "Caused by fungus Microdochium oryzae, common in high rainfall and high humidity conditions.",
        "tips"      : "Improve drainage, avoid water stress, and apply fungicide at early infection stage.",
        "symptoms"  : ["Large elongated lesions starting from leaf tips","Alternating light tan and dark brown bands","Affected area looks scalded or burned","Lesions spread from tip toward leaf base","Leaves dry out rapidly from tip downward"]
    },
    "Narrow Brown Leaf Spot": {
        "fertilizer": "Propiconazole Fungicide",
        "about"     : "Narrow Brown Leaf Spot causes small, narrow brown streaks on leaves reducing overall plant health.",
        "why"       : "Caused by fungus Cercospora janseana, spreading rapidly in warm and humid conditions.",
        "tips"      : "Use certified disease-free seeds, apply foliar fungicide, and avoid over-irrigation.",
        "symptoms"  : ["Narrow brown linear streaks on leaves","Streaks run parallel to leaf veins","Spots are very thin and elongated","Multiple streaks may merge together","Leaves turn yellow where streaks are dense"]
    },
    "Rice Hispa": {
        "fertilizer": "Chlorpyrifos Insecticide",
        "about"     : "Rice Hispa is an insect pest that scrapes the upper surface of leaf blades leaving white streaks.",
        "why"       : "Caused by the beetle Dicladispa armigera, thriving during the wet season and dense planting.",
        "tips"      : "Clip and destroy affected leaves, avoid dense planting, and apply insecticide at early stage.",
        "symptoms"  : ["White irregular streaks running along the leaf","Transparent or blister-like patches on leaves","Small beetles visible on the underside of leaves","Leaves turn whitish and wither","Damage more visible in young crop stage"]
    },
    "Sheath Blight": {
        "fertilizer": "Hexaconazole Fungicide",
        "about"     : "Sheath Blight causes oval or irregular greenish-grey lesions on the leaf sheath near water level.",
        "why"       : "Caused by fungus Rhizoctonia solani, thriving in high humidity and dense crop canopy conditions.",
        "tips"      : "Avoid excessive nitrogen, maintain proper spacing, drain fields periodically, and apply fungicide early.",
        "symptoms"  : ["Oval or irregular lesions on leaf sheath near waterline","Lesions are greenish-grey with brown margins","White cotton-like fungal growth visible","Lesions spread upward to upper leaves","Infected tillers lodge or fall over"]
    },
}

CLASS_NAMES = sorted(DISEASE_INFO.keys())
IMG_SIZE    = (224, 224)

# ── Helper: current user ──────────────────────────────────────
def current_user():
    return session.get("username", "guest")

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ── Image Validation ──────────────────────────────────────────
def validate_image(img):
    width, height = img.size
    if width < 100 or height < 100:
        return False, "Image is too small. Please upload a clear close-up photo of the rice leaf."
    gray       = img.convert('L')
    gray_array = np.array(gray, dtype=np.float32)
    kernel     = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]])
    lap        = convolve(gray_array, kernel)
    if lap.var() < 80:
        return False, "Image appears blurry. Please upload a sharp clear photo."
    stat       = ImageStat.Stat(img.convert('L'))
    brightness = stat.mean[0]
    if brightness < 30:
        return False, "Image is too dark. Please take the photo in good natural daylight."
    if brightness > 240:
        return False, "Image is too bright or overexposed."
    rgb = np.array(img.convert('RGB'))
    r, g, b     = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
    green_mask  = (g.astype(int) - r.astype(int) > 10) & (g.astype(int) - b.astype(int) > 10)
    yellow_mask = (r.astype(int) > 100) & (g.astype(int) > 80)  & (b.astype(int) < 100)
    brown_mask  = (r.astype(int) > 80)  & (g.astype(int) > 50)  & (b.astype(int) < 60)
    total_px    = width * height
    plant_pct   = (green_mask.sum() + yellow_mask.sum()*0.5 + brown_mask.sum()*0.3) / total_px * 100
    if plant_pct < 8:
        return False, "No plant leaf detected. Please upload a clear photo of a rice leaf only."
    return True, ""


# ── Auth Routes ───────────────────────────────────────────────
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        data     = request.json
