"""Interface du Gesture Coach, dans le navigateur.

Lancer (depuis le dossier du projet, venv active) :
    streamlit run app.py
puis ouvrir http://localhost:8501 dans le navigateur Windows.
"""
import pathlib, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import streamlit as st
from src import app_logic as al

st.set_page_config(page_title="Gesture Coach", page_icon="🤟", layout="wide")


@st.cache_resource(show_spinner=False)
def get_coach(sign, use_loc, citizen="seul"):
    return al.build_coach(sign, use_loc, citizen=citizen)


@st.cache_resource(show_spinner=False)
def _recognizer(stamp):
    return al.load_recognizer()


def get_recognizer():
    """Recharge le modele des qu'un fichier de modele change (nouvel entrainement, adaptation),
    sans avoir a relancer l'application."""
    stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in (al.RECOGNIZER_FILE, al.PERSO_MODEL))
    return _recognizer(stamp)


def show_result(res, seq, pack, partial=False):
    """partial : un verdict d'ensemble est affiche au-dessus ; ce bloc ne juge que la main
    principale, il ne doit pas sembler le contredire."""
    if partial and res["statut"] != "abstention":
        st.subheader("Main principale : " + res["titre"])
        getattr(st, res["niveau"])(res["texte"].replace("Il ressemble", "Sa forme et son trajet ressemblent")
                                   + " Ce n'est qu'une partie du verdict : voir le verdict d'ensemble au-dessus.")
    else:
        st.subheader(res["titre"])
        getattr(st, res["niveau"])(res["texte"])
    if res["statut"] == "abstention":
        for r in res["raisons"]:
            st.write("• " + r)
        return
    c1, c2 = st.columns(2)
    c1.metric("Plus typique que", f"{100 * res['natifs_plus_loin']:.0f} % des natifs",
              help="Comparé aux signeurs natifs : 50 % = un natif moyen. En dessous de 20 % le coach "
                   "a un doute, en dessous de 5 % il signale une faute.")
    c2.metric("p-valeur", f"{res['p']:.2f}", help="Faute si ≤ 0,05 ; incertain si ≤ 0,20 ; sinon conforme.")
    if res["fenetre"]:
        a, b, n = res["fenetre"]
        if res["n_passages"] > 1:
            st.info(f"Votre vidéo contient {n} images utiles ; un geste type en dure environ "
                    f"{res['duree_type']:.0f}. Le coach a retiré les moments où la main est immobile, "
                    f"puis a jugé **tout le geste**, découpé en {res['n_passages']} passages. Les conseils "
                    f"et le dessin viennent du passage le moins réussi (images {a + 1} à {b}).")
        else:
            st.info(f"Votre vidéo contient {n} images utiles ; un geste type en dure environ "
                    f"{res['duree_type']:.0f}. Le coach a retiré les moments où la main est immobile "
                    f"(avant et après le signe) et a jugé les images {a + 1} à {b}.")
    if res["statut"] == "conforme":
        st.markdown("**À surveiller** (un seul aspect un peu hors norme ne suffit pas à faire une faute : "
                    "le coach juge l'ensemble du geste)")
    else:
        st.markdown("**À corriger**")
    if res["a_corriger"]:
        for t in res["a_corriger"]:
            st.write("• " + t)
    else:
        st.write("Rien à corriger : aucun aspect ne sort nettement de la normale.")
    if res["legers"]:
        with st.expander(f"Petits écarts, dans la marge des natifs ({len(res['legers'])})"):
            st.caption("Un écart sous 2 se rencontre souvent chez les signeurs natifs : ce n'est pas une faute.")
            for t in res["legers"]:
                st.write("• " + t)
    a, b = st.columns(2)
    a.pyplot(al.bar_figure({n.capitalize(): v for n, v in res["doigts"].items()}, "Chaque doigt"))
    b.pyplot(al.bar_figure(res["composantes"], "Les 5 aspects du geste"))
    st.markdown("**Votre main comparée à un natif proche** (sur les images jugées, alignées dans le temps)")
    part = seq[res["partie"][0]:res["partie"][1]]
    st.pyplot(al.hand_figure(part, al.nearest_native(pack["coach"], part), pack["coach"]))


# ---------------- barre de gauche ----------------
st.sidebar.title("🤟 Gesture Coach")
signs = al.list_signs(citizen=True)
kaggle_signs = al.list_signs()
if not signs:
    st.error("Aucun signe trouvé dans data/processed/. Lancez d'abord scripts/build_signs.py (voir README).")
    st.stop()
use_loc = st.sidebar.checkbox("Tenir compte de la position de la main par rapport au corps", value=True)
rec = get_recognizer()
if rec is None:
    st.sidebar.warning("Reconnaissance automatique pas encore installée : lancez une fois "
                       "`python scripts/train_recognizer.py` (~30 min pour 80 signes), puis rechargez la page.")
else:
    perso_txt = f", adaptée à {rec.n_perso} de vos vidéos" if getattr(rec, "n_perso", 0) else ""
    mains = "deux mains" if rec.n_points >= 26 else "une main"
    st.sidebar.success(f"Reconnaissance automatique prête ({len(rec.signs)} signes connus, {mains}{perso_txt}).")
    perso = al.list_perso()
    n_saved = sum(map(len, perso.values()))
    if n_saved:
        st.sidebar.caption(f"Vos vidéos confirmées : {n_saved} ("
                           + ", ".join(f"{k} {len(v)}" for k, v in perso.items()) + ").")
        if st.sidebar.button("Adapter la reconnaissance à mes vidéos"):
            with st.spinner("Adaptation en cours (quelques minutes)…"):
                al.adapt_recognizer(log=None)
            get_recognizer.clear()
            st.rerun()
st.sidebar.caption("Verdict : ✅ conforme · 🟡 incertain · ❌ faute probable · ⚪ pas de note "
                   "(vidéo trop courte, trop longue ou trop bruitée).")

st.title("🤟 Gesture Coach")
tab2, tab1 = st.tabs(["🎥 Ma vidéo", "🧪 Tester avec un geste de natif"])


@st.cache_resource(show_spinner=False)
def get_other_hand(sign):
    return al.build_other_hand(sign)


OTHER_TXT = {"conforme": ("success", "✅ Autre main : bien là et bien placée"),
             "incertain": ("warning", "🟡 Autre main : à vérifier"),
             "faute": ("error", "❌ Autre main : faute probable")}


def judge_other_hand(sign, kept):
    """Verdict de l'autre main (signes a deux mains seulement), ou None."""
    j = get_other_hand(sign)
    if j is None:
        return None
    seq2, ok = al.seq_from_parquet(kept, use_loc="deux_mains")
    return j.judge(seq2) if ok else None


def show_other_hand(res):
    """Verdict separe pour l'autre main."""
    if res is None:
        return
    level, title = OTHER_TXT[res["statut"]]
    getattr(st, level)(f"**{title}** (p = {res['p']:.2f})")
    for t in res["conseils"]:
        st.write("• " + t[0].upper() + t[1:])
    st.caption("Signe à deux mains : ce contrôle vérifie surtout que l'autre main est là et à la bonne place "
               "par rapport à la main principale. Il ne juge pas ses doigts, et repère mal un petit écart.")


def coach_for(sign, loc, citizen="seul"):
    with st.spinner(f"Construction du coach pour « {sign} » (une seule fois par signe, environ 1 min)…"):
        return get_coach(sign, loc, citizen)


SOURCES = {"webcam": "de signeurs filmés à la webcam (ASL Citizen)",
           "kaggle+webcam": "de natifs (clips Kaggle et quelques vidéos webcam)",
           "kaggle": "de natifs (clips Kaggle ; pas de vidéos webcam pour ce signe)"}


# ---------------- onglet 1 : natif, eventuellement abime ----------------
with tab1:
    sign1 = st.selectbox("Signe", kaggle_signs, index=kaggle_signs.index("bye") if "bye" in kaggle_signs else 0, key="s1")
    pack = coach_for(sign1, use_loc, "non")      # gestes de demo = clips Kaggle : juge Kaggle
    st.write(f"Coach prêt : {pack['n_refs']} gestes de natifs appris. Ces gestes de natifs-ci n'ont "
             "**pas** servi à construire le coach. Vous pouvez en abîmer un volontairement pour voir "
             "si le coach repère la faute.")
    keys = list(pack["demo"])
    c1, c2, c3 = st.columns(3)
    k = c1.selectbox("Geste de natif", keys, format_func=lambda x: f"natif n°{keys.index(x) + 1}")
    fault = c2.selectbox("Faute à ajouter", ["aucune"] + list(al.FAULTS),
                         format_func=lambda x: "Aucune (geste intact)" if x == "aucune" else al.FAULTS[x])
    seq = pack["demo"][k]
    if fault != "aucune":
        sevs, unit = al.severities(fault)
        sev = c3.select_slider(f"Intensité ({unit})", options=sevs, value=sevs[-2] if len(sevs) > 1 else sevs[0])
        seq = al.degrade(seq, fault, sev, pack["coach"].scorer.refs, rng=keys.index(k))
    if st.button("Juger ce geste", type="primary", key="b1"):
        show_result(al.judge(pack["coach"], seq), seq, pack)


def read_video(up):
    """Video ou parquet depose -> chemin du parquet du signe principal, ou None (message affiche)."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    path = tmp / up.name
    path.write_bytes(up.getvalue())
    if path.suffix.lower() != ".parquet":
        try:
            from src.video import video_to_dataframe
        except ImportError:
            st.error("MediaPipe n'est pas installé : `pip install mediapipe opencv-python`")
            return None
        bar = st.progress(0.0, text="Détection de la main image par image…")
        two = al.recognition_format(rec) == "deux_mains"          # reconnaissance a deux mains : suivre l'autre main aussi
        df, n, with_hand = video_to_dataframe(path, progress=lambda f: bar.progress(f), num_hands=2 if two else 1)
        bar.empty()
        st.session_state["lecture"] = f"{n} images lues, main détectée sur {with_hand}."
        if with_hand == 0:
            st.error("Aucune main détectée. Vérifiez la lumière et que la main est entière dans l'image.")
            return None
        path = path.with_suffix(".parquet")
        df.to_parquet(path)
    return path


# ---------------- onglet 2 : video perso ----------------
with tab2:
    st.write("Filmez-vous en faisant **un** signe (téléphone ou webcam), **main et épaules visibles**, "
             "bonne lumière. Déposez le fichier : le coach reconnaît le signe tout seul, puis le juge.")
    up = st.file_uploader("Vidéo (mp4, mov, avi, webm) ou points déjà extraits (.parquet)",
                          type=["mp4", "mov", "avi", "webm", "mkv", "parquet"])
    if up is not None and st.button("Analyser ma vidéo", type="primary", key="b2"):
        st.session_state["video"] = (up.file_id, read_video(up))
    video = st.session_state.get("video")
    if up is None or video is None or video[0] != up.file_id or video[1] is None:
        st.stop()
    path = video[1]
    if st.session_state.get("lecture"):
        st.caption(st.session_state["lecture"])
    kept, info = al.keep_main_segment(path, 10)
    if kept is None:
        gap, g0, g1 = info
        st.subheader("⚪ Le coach ne note pas")
        st.info(f"La main n'est pas détectée pendant {gap} images au milieu du geste "
                f"(images {g0 + 1} à {g1 + 1}) : une partie du geste est invisible pour le coach, "
                "il jugerait un geste incomplet ou recollé. Causes fréquentes : un objet tenu dans la "
                "main (les signes se font à vide), la main qui sort du cadre, la main devant le visage "
                "ou floue. Refaites la vidéo avec la main bien visible du début à la fin.")
        st.stop()
    if info:
        st.caption(f"{info[0]} images où la main n'apparaît qu'un instant, loin du signe (préparation), "
                   f"ont été ignorées ; le signe est cherché dans les images {info[1] + 1} à {info[2] + 1}.")

    # --- 1. quel signe ? (reconnu automatiquement, aucun choix a faire) ---
    seq_full, has_loc = al.seq_from_parquet(kept, use_loc=al.recognition_format(rec))
    reco = al.recognize(rec, seq_full)
    st.subheader("1. Signe reconnu")
    if reco is None:
        if rec is None:
            st.warning("Reconnaissance pas encore installée (voir à gauche). Choisissez le signe en attendant.")
        else:
            st.warning("Épaules non détectées : la reconnaissance a besoin des épaules. Refilmez en reculant "
                       "un peu, ou choisissez le signe en attendant.")
        choice = st.selectbox("Signe", signs, index=signs.index("bye") if "bye" in signs else 0)
    else:
        choice, pbest = reco["top"][0]
        autres = ", ".join(f"{s} ({100 * p:.0f} %)" for s, p in reco["top"][1:])
        if reco["sur"]:
            st.success(f"**{choice}** (confiance {100 * pbest:.0f} %). Ensuite : {autres}.")
            with st.expander("Ce n'est pas le bon signe ? (facultatif)"):
                fix = st.selectbox("Juger plutôt comme", ["(signe reconnu)"] + signs)
                if fix != "(signe reconnu)":
                    choice = fix
        else:
            # confiance trop basse : juger le premier signe pourrait afficher « conforme » pour un
            # signe qui n'a pas ete fait. On demande donc quel signe juger avant tout jugement.
            st.warning(f"Le coach hésite : **{choice}** seulement {100 * pbest:.0f} % (ensuite : {autres}). "
                       "Le signe n'est peut-être pas parmi ceux appris, ou la vidéo est atypique. "
                       "Dites-lui quel signe juger.")
            options = [s for s, _ in reco["top"]] + ["Un autre signe…"]
            pick = st.radio("Quel signe avez-vous fait ?", options, index=None, horizontal=True, key=f"pick_{up.file_id}")
            if pick is None:
                st.stop()
            choice = pick if pick != "Un autre signe…" else st.selectbox("Signe", signs, key=f"pick_other_{up.file_id}")
        if choice not in signs:
            st.error(f"Pas de données pour « {choice} » dans data/processed : impossible de le juger.")
            st.stop()

    # --- 2. le jugement ---
    st.subheader(f"2. Jugement du signe « {choice} »")
    pack = coach_for(choice, use_loc)
    st.caption(f"Comparé à {pack['n_refs']} gestes {SOURCES[pack['source']]}.")
    seq, has_loc2 = al.seq_from_parquet(kept, use_loc=pack["loc"])
    if pack["loc"] and not has_loc2:
        st.warning("Épaules non détectées : le coach juge seulement la forme de la main.")
        pack = coach_for(choice, False)
    res = al.judge(pack["coach"], seq)
    other = judge_other_hand(choice, kept) if al.recognition_format(rec) == "deux_mains" else None
    sure_other = reco["top"][0][0] if reco and reco["sur"] and reco["top"][0][0] != choice else None
    overall, why = al.overall_verdict(res, other, sure_other, choice)
    if why:                                   # le verdict de la main principale seul ne dit pas tout
        title, level, _ = al.VERDICTS[overall]
        getattr(st, level)(f"**Verdict d'ensemble : {title}**\n\n" + "\n".join(f"- {w[0].upper() + w[1:]}" for w in why))
        st.caption("Détail ci-dessous : d'abord la main principale, puis l'autre main.")
    show_result(res, seq, pack, partial=bool(why))
    show_other_hand(other)

    # --- 3. votre retour : la video confirmee sert a adapter la reconnaissance ---
    if al.is_test_video(up.name):
        st.caption("Vidéo d'un signeur de test ASL Citizen : elle n'est pas proposée à l'enregistrement "
                   "(le coach s'adapterait à ce signeur, et la mesure sur les signeurs de test serait faussée).")
    elif seq_full.shape[1] >= 24:
        st.subheader("3. Aider le coach à vous reconnaître")
        st.caption("Si vous confirmez le signe, la vidéo (seulement les points de la main, des épaules et "
                   "de la bouche) est gardée sur votre PC, dans data/perso. Ensuite, le bouton « Adapter la "
                   "reconnaissance à mes vidéos » (à gauche) apprend votre façon de signer.")
        c1, c2 = st.columns([2, 1])
        good = c1.selectbox("Le signe que j'ai vraiment fait", signs,
                            index=signs.index(choice) if choice in signs else 0, key="perso_sign")
        saved = al.perso_label(seq_full)
        if saved == good:
            c2.success(f"Enregistrée comme « {good} » ✓")
        elif c2.button("Enregistrer cette vidéo" if saved is None else f"Corriger : « {saved} » → « {good} »",
                       key="perso_save"):
            al.save_perso(good, seq_full)          # une seule etiquette par video
            st.rerun()
