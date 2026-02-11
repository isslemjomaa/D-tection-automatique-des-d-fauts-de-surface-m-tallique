import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =========================
# PAGE CONFIG + STYLE
# =========================
st.set_page_config(
    page_title="NEU Defect Detector",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
/* Largeur + espacements */
.block-container {padding-top: 1.2rem; padding-bottom: 1.2rem;}
/* Titres */
h1, h2, h3 {letter-spacing: 0.2px;}
/* Cartes */
.card {
    padding: 1.1rem 1.2rem;
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.10);
    background: rgba(255,255,255,0.04);
}
/* Petite étiquette */
.badge {
    display:inline-block;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.18);
    font-size: 0.85rem;
    opacity: 0.95;
}
/* Top-3 list */
.topk {
    padding: 0.75rem 1rem;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.12);
    background: rgba(255,255,255,0.03);
    margin-bottom: 0.6rem;
}
hr {opacity:0.25;}
</style>
""", unsafe_allow_html=True)

# =========================
# PARAMS
# =========================
MODEL_PATH = "resnet18_NEU.pth"
CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled_in_scale', 'scratches']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =========================
# SIDEBAR (réglages)
# =========================
st.sidebar.title("⚙️ Paramètres")
threshold = st.sidebar.slider("Seuil de confiance", 0.0, 1.0, 0.60, 0.01)
show_topk = st.sidebar.checkbox("Afficher le Top-3", True)
show_probs_chart = st.sidebar.checkbox("Afficher le graphe des probabilités", True)

st.sidebar.markdown("---")
st.sidebar.markdown("**Classes NEU :**")
for c in CLASSES:
    st.sidebar.markdown(f"- `{c}`")

# =========================
# MODEL LOADING
# =========================
@st.cache_resource
def load_model():
    num_classes = len(CLASSES)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model

def predict(img_pil: Image.Image):
    model = load_model()
    img = img_pil.convert("RGB")
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    conf, idx = torch.max(probs, dim=0)
    probs_list = probs.tolist()

    # Top-3
    top3 = sorted([(CLASSES[i], probs_list[i]) for i in range(len(CLASSES))],
                  key=lambda t: t[1], reverse=True)[:3]

    return CLASSES[int(idx)], float(conf), probs_list, top3

# =========================
# HEADER
# =========================
st.markdown("""
<div class="card">
  <h1>🔍 NEU Defect Detector <span class="badge">ResNet18</span></h1>
  <p style="margin-top:-8px; opacity:0.85;">
    Charge une image (ou prends une photo) et le modèle prédit le type de défaut sur surface métallique.
  </p>
</div>
""", unsafe_allow_html=True)

st.write("")

# =========================
# LAYOUT (2 colonnes)
# =========================
col_left, col_right = st.columns([1.15, 0.85], gap="large")

with col_left:
    st.markdown("### 🖼️ Entrée")
    tab1, tab2 = st.tabs(["📁 Upload image", "📷 Caméra"])

    img = None
    with tab1:
        up = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png", "bmp"])
        if up is not None:
            img = Image.open(up)

    with tab2:
        cam = st.camera_input("Prendre une photo")
        if cam is not None:
            img = Image.open(cam)

    if img is not None:
        st.image(img, caption="Image d'entrée", use_column_width=True)
    else:
        st.info("Ajoute une image ou prends une photo pour lancer la prédiction.")

with col_right:
    st.markdown("### ✅ Résultats")
    if img is None:
        st.markdown("""
        <div class="card">
          <p style="opacity:0.85; margin:0;">
            Les résultats s’afficheront ici après l’ajout d’une image.
          </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            label, conf, probs, top3 = predict(img)

            # Etat selon seuil
            if conf >= threshold:
                st.success(f"Défaut détecté : **{label}**")
            else:
                st.warning(f"Détection incertaine : **{label}** (confiance < seuil)")

            # KPI
            st.metric("Confiance", f"{conf*100:.2f}%")
            st.progress(min(max(conf, 0.0), 1.0))

            st.markdown("---")

            # Top-3
            if show_topk:
                st.markdown("#### 🏅 Top-3 prédictions")
                for i, (name, p) in enumerate(top3, start=1):
                    st.markdown(f"""
                    <div class="topk">
                        <b>{i}. {name}</b>
                        <div style="opacity:0.85;">Probabilité : {p*100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Graphe
            if show_probs_chart:
                st.markdown("#### 📊 Probabilités par classe")
                data = {CLASSES[i]: probs[i] for i in range(len(CLASSES))}
                st.bar_chart(data)

            st.markdown("---")
            st.caption("💡 Astuce : ajuste le seuil dans la sidebar pour contrôler la confiance minimale.")

        except FileNotFoundError:
            st.error(
                f"❌ Modèle introuvable: '{MODEL_PATH}'. "
                f"Mets **resnet18_NEU.pth** dans le même dossier que **app.py**."
            )
        except Exception as e:
            st.error(f"❌ Erreur pendant la prédiction: {e}")
