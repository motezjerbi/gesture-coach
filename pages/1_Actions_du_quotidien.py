"""Page « Actions du quotidien » de l'application (streamlit run app.py)."""
import pathlib, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import streamlit as st

st.set_page_config(page_title="Actions du quotidien", page_icon="🎬", layout="wide")
st.title("🎬 Actions du quotidien")
try:
    from src import action_video, actions as A
    import torchvision  # noqa: F401
except ImportError as e:
    st.error(f"Il manque une bibliothèque ({e.name}). Dans le terminal : `pip install -r requirements.txt`")
    st.stop()


@st.cache_resource(show_spinner="Chargement du modèle (téléchargement d'environ 215 Mo la première fois)…")
def get_model():
    return A.ActionModel()


st.write("Déposez une vidéo : chaque personne est suivie, et son action est reconnue seconde par seconde. "
         "Actions connues : " + ", ".join(v for k, v in A.ACTIONS.items() if k != A.OTHER) + ".")
up = st.file_uploader("Vidéo", type=["mp4", "mov", "avi", "mkv", "webm"])
samples = {f"{A.ACTIONS[p.parent.name]} (vidéo {i})": p
           for d in sorted((ROOT / "data/actions/essai/val").glob("*"))
           for i, p in enumerate(sorted(d.glob("*.mp4")), 1)}
pick = st.selectbox("Ou une vidéo d'essai", ["—"] + list(samples)) if samples else "—"
strict = st.checkbox("Mode strict : moins de fausses alertes, plus de « incertain »")
camera = st.checkbox("Caméra fixe : personnes éloignées (plus lent)")
everyone = st.checkbox("Foule : examiner tout le monde (bien plus lent au-delà de 4 personnes)")
if up is None and pick == "—":
    if not samples:
        st.info("Pas de vidéo ? `python scripts/reconnaitre_actions.py --demo` en télécharge huit.")
    st.stop()

key = ((up.name, up.size) if up else pick, strict, camera, everyone)
if st.session_state.get("actions_key") != key:
    with tempfile.TemporaryDirectory() as d:
        if up:
            src = pathlib.Path(d) / ("video" + pathlib.Path(up.name).suffix.lower())
            src.write_bytes(up.getbuffer())
        else:
            src = samples[pick]
        note = st.empty()
        try:
            with st.spinner("Analyse en cours…"):
                res = A.analyse(src, get_model(), strict=strict, camera=camera, everyone=everyone,
                                progress=lambda t: note.caption(f"{t:.0f} s de vidéo analysées"))
                movie = action_video.write(src, res, pathlib.Path(d) / "out.webm").read_bytes()
        except ValueError as e:
            st.error(f"Vidéo illisible : {e}")
            st.stop()
        note.empty()
    st.session_state.update(actions_key=key, actions_res=(res["pistes"], movie))

tracks, movie = st.session_state["actions_res"]
a, b = st.columns([3, 2])
a.video(movie, format="video/webm")
if not tracks:
    b.warning("Aucune personne assez grande et visible assez longtemps.")
for tid, rows in tracks.items():
    b.markdown(f"**Personne {tid}**")
    for x, y, lab in A.segments([r[:3] for r in rows]):
        b.write(f"{x:.0f} à {y:.0f} s : {A.NAMES.get(lab, lab)}")
used = [n for n, on in (("strict", strict), ("caméra fixe", camera), ("foule", everyone)) if on]
st.caption("Réglages de cette analyse : " + (", ".join(used) or "aucune case cochée") + ".")
st.caption("Modèle réentraîné." if get_model().tuned else "Modèle de base : le modèle réentraîné "
           "est absent du dossier models/.")
st.caption("Les personnes sont numérotées dans cette vidéo seulement, sans être identifiées. La vidéo déposée "
           "n'est pas conservée. « Incertain » : le modèle préfère ne pas répondre.")
