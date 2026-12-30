"""Page de demonstration autonome : un seul fichier HTML, a ouvrir ou a envoyer, sans rien installer.

Elle contient la video et les resultats deja calcules par src/actions.py ; elle ne reconnait rien elle-meme."""
import base64
import json
import pathlib
import tempfile

import cv2

from src import action_video, actions as A, alertes

TEMPLATE = pathlib.Path(__file__).resolve().parents[1] / "assets/demo.html"
MARK = "__DONNEES__"
MAX_ORIGINAL = 8_000_000     # octets : au-dela, la video est reduite pour que la page reste facile a envoyer
MEVA = "Vidéo : MEVA, Kitware, licence CC BY 4.0, extrait. Acteurs ayant donné leur accord."


def kind(lab):
    """Famille d'une action, pour sa couleur."""
    if lab in ("telephoner", "ecran_telephone", A.PHONE):
        return "tel"
    return {A.OTHER: "rien", A.UNSURE: "doute", "lire": "lire"}.get(lab, "autre")


def playable(path):
    """Vrai si un navigateur lit ce fichier tel quel (MP4 en H.264)."""
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").lower()
    cap.release()
    return pathlib.Path(path).suffix.lower() == ".mp4" and code in (b"avc1", b"h264")


def video_uri(path):
    path = pathlib.Path(path)
    if path.stat().st_size <= MAX_ORIGINAL and playable(path):
        return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
    with tempfile.TemporaryDirectory() as d:      # sans cadres : la page les dessine
        out = action_video.write(path, {"pistes": {}, "suivi": A.PeopleTracker(), "taille": (1, 1)},
                                 pathlib.Path(d) / "v.webm", fps=15, max_side=640)
        return "data:video/webm;base64," + base64.b64encode(out.read_bytes()).decode()


def image_uri(img):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


def scene(path, res, title, credit="", log=None):
    """Une video et ses resultats (sortie de A.analyse), prets pour la page.
    log : sortie de alertes.journal, si elle est deja calculee."""
    log = alertes.journal(res, path) if log is None else log
    h, w = res["taille"]
    tracks = {t.id: t for t in res["suivi"].tracks}
    people = []
    for tid, rows in res["pistes"].items():
        boxes = []
        for f in range(round(res["duree"] * A.CLIP_FPS)):
            b = tracks[tid].box_at(f)
            boxes.append(None if b is None else [round(float(v), 4) for v in (b[0] / w, b[1] / h, b[2] / w, b[3] / h)])
        people.append({"id": tid, "boites": boxes, "moments": [
            {"de": round(float(a), 2), "a": round(float(b), 2), "nom": A.NAMES.get(lab, lab), "type": kind(lab)}
            for a, b, lab in A.segments([r[:3] for r in rows])]})
    return {"titre": title, "credit": credit, "duree": res["duree"], "ips": A.CLIP_FPS, "forme": [w, h],
            "personnes": people, "video": video_uri(path),
            "journal": [{"personne": e["personne"], "nom": e["nom"], "type": kind(e["action"]), "heure": e["heure"],
                         "sommet": round(float(e["sommet"]), 2), "duree": round(float(e["duree"]), 1),
                         "alerte": e["niveau"] == alertes.ALERT,
                         "image": image_uri(e["image"]) if e["image"] is not None else ""} for e in log]}


def page(scenes, tuned):
    data = json.dumps({"scenes": scenes, "reentraine": bool(tuned)}, ensure_ascii=False)
    return TEMPLATE.read_text(encoding="utf-8").replace(MARK, data.replace("<", "\\u003c"))
