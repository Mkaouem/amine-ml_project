"""Web interface for the prediction API (Atelier 4 bis).

Browser -> Streamlit (this file) -> FastAPI (app.py) -> model.
This file never loads the model: all the ML logic stays in the API.

Start it from the project root (the API must be running on port 8000):
    streamlit run streamlit_app.py --server.port 8501
"""

import requests
import streamlit as st

# Where to reach the FastAPI service
API_URL = "http://127.0.0.1:8000"

# Short timeout for the status check, longer one for a prediction (seconds)
STATUS_TIMEOUT = 3
PREDICT_TIMEOUT = 10

st.set_page_config(page_title="Prédiction orientation", page_icon="🎓", layout="wide")


# ------------------------------------------------------------- API helpers
def api_is_up():
    """True if GET /health answers and the model is loaded."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=STATUS_TIMEOUT)
        return response.status_code == 200 and response.json().get("model_loaded")
    except requests.exceptions.RequestException:
        return False


@st.cache_data(ttl=600, show_spinner=False)
def get_options():
    """Allowed values and bounds of each feature, read once from GET /options.

    Kept in cache for 10 minutes: the form stays usable even if the API stops.
    """
    response = requests.get(f"{API_URL}/options", timeout=STATUS_TIMEOUT)
    response.raise_for_status()
    return response.json()


def explain_api_error(response):
    """Turn an API error response into a readable sentence (no Python trace)."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = response.text
    if response.status_code == 422:
        # Pydantic lists each wrong field: keep the field name and the message
        fields = ", ".join(f"{err['loc'][-1]} ({err['msg']})" for err in detail)
        return f"Données refusées par l'API (422) : {fields}"
    if response.status_code == 400:
        return f"Valeur non reconnue par le modèle (400) : {detail}"
    return f"Erreur interne de l'API ({response.status_code}) : {detail}"


# ------------------------------------------------------ sidebar: API status
with st.sidebar:
    st.header("État de l'API")
    if api_is_up():
        st.success("🟢 API joignable, modèle chargé")
    else:
        st.error("🔴 API injoignable")
    st.caption(f"Adresse : {API_URL}")

# ------------------------------------------------------------- page header
st.title("🎓 Cet étudiant va-t-il consulter un conseiller d'orientation ?")
st.write(
    "Renseignez le profil de l'étudiant puis cliquez sur **Prédire**. "
    "La page envoie ces informations à l'API FastAPI, qui interroge le modèle."
)

try:
    options = get_options()
except requests.exceptions.RequestException:
    st.error(
        "Impossible de charger le formulaire : l'API ne répond pas. "
        "Démarrez-la avec : uvicorn app:app --host 0.0.0.0 --port 8000"
    )
    st.stop()


# ------------------------------------------------------------- form fields
def number(name, label):
    """Numeric field bounded by the dataset's min / max, train median by default."""
    spec = options["numeric"][name]
    if spec["integer"]:
        return st.number_input(
            label,
            min_value=int(spec["min"]),
            max_value=int(spec["max"]),
            value=int(round(spec["default"])),
            step=1,
            key=name,
        )
    return st.number_input(
        label,
        min_value=float(spec["min"]),
        max_value=float(spec["max"]),
        value=float(spec["default"]),
        step=0.1,
        key=name,
    )


def choice(name, label):
    """Drop-down list with the values the model saw during training."""
    return st.selectbox(label, options["categorical"][name], key=name)


# st.form: the page is NOT re-run on every input, only when the button is clicked
with st.form("student_form"):
    student = {}
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Profil")
        student["age"] = number("age", "Âge")
        student["gender"] = choice("gender", "Genre")
        student["degree_type"] = choice("degree_type", "Type de diplôme")
        student["stream"] = choice("stream", "Filière")
        student["year_of_study"] = number("year_of_study", "Année d'études")
        student["college_tier"] = choice("college_tier", "Catégorie d'école")
        student["urban_or_rural"] = choice("urban_or_rural", "Milieu (urbain/rural)")

        st.subheader("Usage de l'IA")
        student["daily_ai_tool_usage_hrs"] = number(
            "daily_ai_tool_usage_hrs", "Heures d'IA par jour"
        )
        student["primary_ai_tools_used"] = choice(
            "primary_ai_tools_used", "Outil d'IA principal"
        )
        student["uses_ai_for_assignments"] = choice(
            "uses_ai_for_assignments", "Utilise l'IA pour les devoirs"
        )
        student["ai_replaces_own_thinking_score"] = number(
            "ai_replaces_own_thinking_score", "L'IA remplace sa réflexion (score)"
        )
        student["ai_dependency_score"] = number(
            "ai_dependency_score", "Dépendance à l'IA (score)"
        )

    with col2:
        st.subheader("Carrière")
        student["placement_anxiety_score"] = number(
            "placement_anxiety_score", "Anxiété liée au placement"
        )
        student["fear_of_job_loss_to_ai"] = number(
            "fear_of_job_loss_to_ai", "Peur de perdre son emploi à cause de l'IA"
        )
        student["career_clarity_score"] = number(
            "career_clarity_score", "Clarté du projet professionnel"
        )
        student["internship_experience"] = number(
            "internship_experience", "Nombre de stages effectués"
        )
        student["weekly_job_application_count"] = number(
            "weekly_job_application_count", "Candidatures par semaine"
        )
        student["resume_confidence_score"] = number(
            "resume_confidence_score", "Confiance dans son CV"
        )
        student["interview_anxiety_score"] = number(
            "interview_anxiety_score", "Anxiété en entretien"
        )
        student["overall_career_readiness_score"] = number(
            "overall_career_readiness_score", "Préparation globale à la carrière"
        )

    with col3:
        st.subheader("Habitudes")
        student["daily_study_hours"] = number(
            "daily_study_hours", "Heures d'étude par jour"
        )
        student["self_learning_hours_per_week"] = number(
            "self_learning_hours_per_week", "Autoformation (heures/semaine)"
        )
        student["skill_development_courses_taken"] = number(
            "skill_development_courses_taken", "Formations suivies"
        )
        student["social_media_hrs_per_day"] = number(
            "social_media_hrs_per_day", "Réseaux sociaux (heures/jour)"
        )
        student["sleep_hours"] = number("sleep_hours", "Heures de sommeil")

        st.subheader("Bien-être")
        student["stress_level"] = number("stress_level", "Niveau de stress")
        student["burnout_score"] = number("burnout_score", "Épuisement (burnout)")
        student["motivation_score"] = number("motivation_score", "Motivation")

    submitted = st.form_submit_button("Prédire", type="primary")

# ------------------------------------------------------ call the API + result
if submitted:
    with st.spinner("Prédiction en cours..."):
        try:
            response = requests.post(
                f"{API_URL}/predict", json=student, timeout=PREDICT_TIMEOUT
            )
        except requests.exceptions.ConnectionError:
            st.error(
                "L'API est injoignable : vérifiez qu'elle est démarrée "
                f"sur {API_URL}."
            )
            st.stop()
        except requests.exceptions.Timeout:
            st.error("L'API met trop de temps à répondre. Réessayez.")
            st.stop()

    if response.status_code == 200:
        result = response.json()
        probability = result["probability_seeks_counseling"]
        if result["prediction"] == 1:
            st.success(
                "Cet étudiant va probablement consulter un conseiller d'orientation."
            )
        else:
            st.info(
                "Cet étudiant ne consultera probablement pas de conseiller "
                "d'orientation."
            )
        st.metric("Probabilité de consulter un conseiller", f"{probability:.1%}")
    else:
        st.error(explain_api_error(response))
