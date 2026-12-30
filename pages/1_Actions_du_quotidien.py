"""Page « Actions du quotidien » de l'application (streamlit run app.py)."""
import pathlib, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import streamlit as st

st.set_page_config(page_title="Actions du quotidien", page_icon="🎬", layout="wide")
st.title("🎬 Analyser une vidéo")
try:
    from src import action_video, actions as A, alertes, demo
    import torchvision  # noqa: F401
except ImportError as e:
    st.error(f"Il manque une bibliothèque ({e.name}). Dans le terminal : `pip install -r requirements.txt`")
    st.stop()


@st.cache_resource(show_spinner="Chargement du modèle (téléchargement d'environ 190 Mo la première fois)…")
def get_model():
    return A.ActionModel()


st.write("Déposez une vidéo : chaque personne est suivie, et son action est reconnue seconde par seconde. "
         "Actions connues : " + ", ".join(v for k, v in A.ACTIONS.items() if k != A.OTHER) + ".")
up = st.file_uploader("Vidéo", type=["mp4", "mov", "avi", "mkv", "webm"])
samples = {name: ROOT / "assets/demo" / f for name, f in (("Salle d'attente", "test_lecture.mp4"),
           ("Arrêt de bus", "test_telephone.mp4")) if (ROOT / "assets/demo" / f).exists()}
own = set(samples)
samples |= {f"{A.ACTIONS[p.parent.name]} (vidéo {i})": p
           for d in sorted((ROOT / "data/actions/essai/val").glob("*"))
           for i, p in enumerate(sorted(d.glob("*.mp4")), 1)}
pick = st.selectbox("Ou une vidéo d'essai", ["—"] + list(samples)) if samples else "—"
if up is None and pick == "—":
    if not samples:
        st.info("Pas de vidéo ? `python scripts/reconnaitre_actions.py --demo` en télécharge huit.")
    st.stop()

key = (up.name, up.size) if up else pick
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
                res = A.analyse(src, get_model(), progress=lambda t: note.caption(f"{t:.0f} s de vidéo analysées"))
                log = alertes.journal(res, src)
                movie = action_video.write(src, res, pathlib.Path(d) / "out.webm").read_bytes()
        except ValueError as e:
            st.error(f"Vidéo illisible : {e}")
            st.stop()
        title = pathlib.Path(up.name).stem if up else pick
        sheet = demo.page([demo.scene(src, res, title, demo.MEVA if not up and pick in own else "", log)],
                          get_model().tuned)
        note.empty()
    st.session_state.update(actions_key=key, actions_res=(res["pistes"], movie, log, sheet))

tracks, movie, log, sheet = st.session_state["actions_res"]
a, b = st.columns([3, 2])
a.video(movie, format="video/webm")
if not up and pick in own:
    a.caption(demo.MEVA)
strong = [e for e in log if e["niveau"] == alertes.ALERT]
weak = [e for e in log if e["niveau"] != alertes.ALERT]
if tracks:
    x, y, z = b.columns(3)
    x.metric("Personnes", len(tracks))
    y.metric("Alertes", len(strong))
    z.metric("À vérifier", len(weak))
else:
    b.warning("Aucune personne assez grande et visible assez longtemps.")
b.download_button("Télécharger la page à montrer", sheet, "gesture-coach-demo.html", "text/html", type="primary")
b.caption("Un seul fichier à ouvrir dans un navigateur, sans rien installer. Il contient la vidéo : "
          "ne l'envoyez qu'avec l'accord des personnes filmées.")
with b.expander("Détail par personne"):
    for tid, rows in tracks.items():
        st.markdown(f"**Personne {tid}**")
        for x, y, lab in A.segments([r[:3] for r in rows]):
            st.write(f"{x:.0f} à {y:.0f} s : {A.NAMES.get(lab, lab)}")


def show(title, text, entries):
    if not entries:
        return
    st.subheader(title)
    st.caption(text)
    cols = st.columns(4)
    for i, e in enumerate(entries):
        with cols[i % 4]:
            if e["image"] is not None:
                st.image(e["image"])
            st.markdown(f"**Personne {e['personne']} : {e['nom']}**")
            st.write(f"à {e['heure']}, pendant {e['duree']:.0f} s")


show("Alertes", f"Action reconnue pendant {alertes.MIN_SECONDS:.0f} secondes ou plus. À confirmer à l'œil : "
     "sur les vidéos de test, 31 alertes sur 76 étaient fausses.", strong)
show("À vérifier", "Action reconnue, mais plus courte.", weak)
if tracks and not log:
    st.info("Aucune action connue repérée.")
st.caption("Modèle réentraîné." if get_model().tuned else "Modèle de base : le modèle réentraîné "
           "est absent du dossier models/.")
st.caption("Les personnes sont numérotées dans cette vidéo seulement, sans être identifiées. La vidéo déposée "
           "n'est pas conservée. « Incertain » : le modèle préfère ne pas répondre.")
