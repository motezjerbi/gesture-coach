import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
from src import actions as A


def make_video(path, n=60, fps=30, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i * 4 % 255, np.uint8))
    w.release()
    return path


class FakeModel:
    """Une personne fixe a gauche ; toujours « telephoner » a la confiance voulue."""
    def __init__(self, conf=0.9):
        self.conf, self.head = conf, (None, None, list(A.ACTIONS), 0.5)
        self.head_camera, self.tuned, self.phone_threshold = self.head, False, A.PHONE_THRESHOLD

    def detect(self, img):
        return np.array([[20, 20, 100, 220]], float), np.array([0.9])

    def embed(self, clips):
        assert all(c.shape == (A.CLIP_LEN, A.SIZE, A.SIZE, 3) for c in clips)
        return np.zeros((len(clips), 768))

    def classify(self, e, camera=False):
        p = np.full((len(e), len(A.ACTIONS)), (1 - self.conf) / (len(A.ACTIONS) - 1))
        p[:, list(A.ACTIONS).index("telephoner")] = self.conf
        return p


@pytest.mark.parametrize("fps", [5, 10, 25, 30, 60])
def test_cadence_independante_de_la_video(tmp_path, fps):
    t = [t for t, _ in A.iter_frames(make_video(tmp_path / "v.avi", n=4 * fps, fps=fps))]
    assert len(t) == pytest.approx(4 * A.CLIP_FPS, abs=2)


def test_suivi_garde_les_numeros_quand_deux_personnes_bougent():
    tr = A.Tracker()
    for f in range(0, 40, 4):
        a, b = [0 + f, 0, 50 + f, 100], [200 - f, 0, 250 - f, 100]
        tr.update(f, [a, b] if f % 8 else [b, a])
    assert len(tr.tracks) == 2
    assert tr.tracks[0].boxes[36][0] != tr.tracks[1].boxes[36][0]


def test_boite_interpolee_et_absente_hors_piste():
    t = A.Track(1, {4: np.array([0, 0, 10, 10.]), 8: np.array([4, 0, 14, 10.])})
    assert t.box_at(6)[0] == 2
    assert t.box_at(0) is None and t.box_at(20) is None


def test_extrait_reste_dans_l_image():
    fr = [np.full((240, 320, 3), 200, np.uint8)] * A.CLIP_LEN
    for box in ([300, 200, 340, 260], [0, 0, 320, 240], [5, 5, 15, 60]):
        c = A.crop_clip(fr, np.array(box, float))
        assert c.shape == (A.CLIP_LEN, A.SIZE, A.SIZE, 3) and c.max() == 200
    assert A.crop_clip(fr, np.array([0, 0, 100, 200.]), low_height=20).max() == 200


def test_analyse_complete(tmp_path):
    r = A.analyse(make_video(tmp_path / "v.avi", n=150), FakeModel())
    rows = r["pistes"][1]
    assert [s[2] for s in A.segments([x[:3] for x in rows])] == ["telephoner"]
    assert rows[0][0] == 0 and rows[-1][1] == pytest.approx(r["duree"], abs=1)
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(rows, rows[1:]))


def test_incertain_sous_le_seuil(tmp_path):
    r = A.analyse(make_video(tmp_path / "v.avi", n=90), FakeModel(conf=0.4))
    assert {x[2] for x in r["pistes"][1]} == {A.UNSURE}


def test_video_courte_et_illisible(tmp_path):
    assert A.analyse(make_video(tmp_path / "v.avi", n=40), FakeModel())["pistes"]
    (tmp_path / "x.mp4").write_bytes(b"rien")
    with pytest.raises(ValueError):
        A.analyse(tmp_path / "x.mp4", FakeModel())


def test_video_annotee(tmp_path):
    from src import action_video
    v = make_video(tmp_path / "v.avi", n=90)
    out = action_video.write(v, A.analyse(v, FakeModel()), tmp_path / "o.webm")
    n = sum(1 for _ in A.iter_frames(out))
    assert n == pytest.approx(3 * A.CLIP_FPS, abs=2)


def test_segments_fusionnes():
    assert A.segments([(0, 1, "a"), (1, 2, "a"), (2, 3, "b")]) == [(0, 2, "a"), (2, 3, "b")]


def test_mode_strict(tmp_path):
    v = make_video(tmp_path / "v.avi", n=90)
    assert A.analyse(v, FakeModel(conf=0.78))["pistes"][1][0][2] == "telephoner"
    assert A.analyse(v, FakeModel(conf=0.7), strict=True)["pistes"][1][0][2] == A.UNSURE


@pytest.mark.parametrize("path", [A.HEAD_FILE, A.CAMERA_HEAD_FILE])
def test_couche_apprise_coherente(path):
    z = np.load(path)
    assert list(z["classes"]) == list(A.ACTIONS)
    assert z["W"].shape == (len(A.ACTIONS), 768) and 0 < float(z["seuil"]) < 1


def test_video_annotee_garde_la_duree_d_une_video_lente(tmp_path):
    from src import action_video
    v = make_video(tmp_path / "v.avi", n=32, fps=8)
    out = action_video.write(v, A.analyse(v, FakeModel()), tmp_path / "o.webm")
    c = cv2.VideoCapture(str(out))
    n = 0
    while c.grab():
        n += 1
    assert n / 25 == pytest.approx(4, abs=0.3)


class CrowdModel(FakeModel):
    calls = 0

    def detect(self, img):
        return np.array([[50 * i, 20, 50 * i + 40, 220] for i in range(6)], float), np.full(6, 0.9)

    def embed(self, clips):
        CrowdModel.calls += len(clips)
        return super().embed(clips)


def test_foule_calcul_limite_sans_trou(tmp_path):
    CrowdModel.calls = 0
    r = A.analyse(make_video(tmp_path / "v.avi", n=300), CrowdModel())
    assert len(r["pistes"]) == 6
    assert CrowdModel.calls <= 9 * A.BUDGET
    for rows in r["pistes"].values():
        assert len(A.segments([x[:3] for x in rows])) == 1


def test_mode_camera(tmp_path):
    from src import action_video
    v = make_video(tmp_path / "v.avi", n=90, size=(1600, 900))
    r = A.analyse(v, FakeModel())
    assert r["taille"] == (900, 1600) and r["pistes"]
    out = action_video.write(v, r, tmp_path / "o.webm")
    assert next(A.iter_frames(out, max_side=4000))[1].shape[1] == A.MAX_SIDE


def test_suivi_d_un_marcheur_qui_quitte_son_cadre():
    tr = A.Tracker(every=8)
    for k in range(6):
        tr.update(8 * k, [[60 * k, 0, 60 * k + 40, 100], [1000, 0, 1040, 100]])
    assert len(tr.tracks) == 2


def test_cadre_a_la_bonne_echelle_en_mode_camera(tmp_path):
    from src import action_video
    v = make_video(tmp_path / "v.avi", n=60, size=(1600, 900))
    seen, old = [], action_video.draw
    action_video.draw = lambda img, items: seen.extend(b for _, b, _ in items) or old(img, items)
    try:
        action_video.write(v, A.analyse(v, FakeModel()), tmp_path / "o.webm")
    finally:
        action_video.draw = old
    assert seen[0] == pytest.approx(np.array([20, 20, 100, 220]) * 0.6)


def test_les_deux_usages_du_telephone_comptent_ensemble():
    P, names = A.merge_phone([[0, 0, .3, .5, 0, .1, 0, .1]], list(A.ACTIONS))
    assert A.decide(P[0], names, 0.5) == A.PHONE and P.sum() == pytest.approx(1)
    assert A.decide([0.3, 0.7], [A.OTHER, A.PHONE], 0.5) == A.UNSURE      # seuil plus severe
    k = list(A.ACTIONS)
    assert A.name_action([0, 0, .4, .4, 0, .1, 0, .1], k)[0] == A.PHONE           # lequel ? pas net
    assert A.name_action([0, 0, .8, .05, 0, .1, 0, .05], k) == ("telephoner", pytest.approx(.85))
    assert A.name_action([0, 0, .3, .3, 0, .1, 0, .3], k)[0] == A.UNSURE
    assert {A.PHONE, *k} <= set(A.NAMES)


def test_haut_du_corps_seulement_si_debout():
    assert A.upper([0, 0, 50, 200]) == pytest.approx([0, 0, 50, 110])
    assert A.upper([0, 0, 150, 200]).tolist() == [0, 0, 150, 200]


def test_modele_reentraine_regarde_le_haut_du_corps(tmp_path, monkeypatch):
    seen, old = [], A.crop_clip
    monkeypatch.setattr(A, "crop_clip", lambda fr, box, low=None: seen.append(box) or old(fr, box, low))
    v, m = make_video(tmp_path / "v.avi", n=70), FakeModel()
    A.analyse(v, m)
    m.tuned = True
    A.analyse(v, m)
    assert seen[0][3] == 220 and seen[-1][3] == pytest.approx(130)      # boite de 20 a 220


def test_chargement_du_modele_reentraine(tmp_path):
    """Fichier au format de train_gpu.py (float16, Dropout + Linear) : meme reponse que le reseau d'origine."""
    import torch
    m = A.ActionModel.__new__(A.ActionModel)
    m.net = torch.nn.Sequential()
    m.net.corps = torch.nn.Linear(4, 768)
    whole = torch.nn.Module()
    whole.corps, whole.head = torch.nn.Linear(4, 768), torch.nn.Sequential(torch.nn.Dropout(.5), torch.nn.Linear(768, 8))
    f = tmp_path / "m.pt"
    torch.save({"etat": {k: v.half() for k, v in whole.state_dict().items()}, "classes": list(A.ACTIONS),
                "cadrage": "haut", "seuil_telephone": 0.6}, f)
    m.tuned, m.head = True, (*m.load_tuned(f), 0.5)
    x = torch.randn(3, 4)
    with torch.no_grad():
        want = whole.head.eval()(whole.corps(x)).softmax(1).numpy()
        got = m.classify(m.net.corps(x).numpy())
    assert got == pytest.approx(want, abs=0.02) and m.head[2] == list(A.ACTIONS)
    assert m.phone_threshold == 0.6
    assert A.decide([0.35, 0.65], [A.OTHER, A.PHONE], 0.5, m.phone_threshold) == A.PHONE


def test_etiquette_garde_ses_accents():
    from PIL import ImageFont
    from src import action_video
    font = ImageFont.truetype(str(action_video.FONT), 20)
    masks = {c: bytes(font.getmask(c)) for c in "éèàçî\ufffe"}      # \ufffe : lettre absente, donc carre
    assert len(set(masks.values())) == len(masks)


def test_sortie_du_detecteur_camera():
    """Deux cadres superposes de la meme personne, un objet qui n'est pas une personne, une personne peu sure."""
    out = np.zeros((8 * 8 + 4 * 4 + 2 * 2, 85), np.float32)          # image 64 x 64
    for i, score, person in ((9, .9, 1), (10, .8, 1), (30, .9, 0), (60, .1, 1)):
        out[i, 2:4], out[i, 4], out[i, 5] = np.log([3, 4]), score, person
    out[10, 0] = -1                                                   # meme centre que le premier
    b, score = A.yolox_people(out, (64, 64), 0.2)
    assert b.tolist() == pytest.approx(np.array([[-4, -8, 20, 24]])) and score == pytest.approx([0.9])
    assert A.yolox_people(out * 0, (64, 64), 0.2)[0].shape == (0, 4)


def test_foule_tout_le_monde_est_juge(tmp_path):
    v = make_video(tmp_path / "v.avi", n=300)
    r = A.analyse(v, CrowdModel())
    assert len(r["pistes"]) == 6
    assert all(rows[0][0] <= 1.1 and rows[-1][1] >= r["duree"] - 2.2 for rows in r["pistes"].values())


def test_deuxieme_entrainement_sans_melange():
    from scripts import train_gpu as G
    v = lambda day, hour, cam: f"{day}.{hour}-05-00.{hour}-10-00.school.{cam}"
    assert G.part(v("2018-03-05", 11, "G421")) == "test"
    assert G.part(v("2018-03-05", 11, "G330")) is None             # autre camera, mais jour de test
    assert G.part(v("2018-03-11", 11, "G421")) == "reglage"
    assert G.part(v("2018-03-11", 11, "G330")) is None             # meme moment que le reglage
    assert G.part(v("2018-03-12", 10, "G421")) is None             # camera de test
    assert G.part(v("2018-03-12", 10, "G330")) == "appr"


def test_seuil_choisi_pour_les_fausses_alertes_voulues():
    from scripts import train_gpu as G
    k = list(A.ACTIONS)
    rows = [dict(kind="camera", label="telephoner")] * 10 + [dict(kind="passant", label="autre")] * 20
    P = np.zeros((30, len(k)))
    phone = np.r_[np.full(8, .9), np.full(2, .55), np.full(19, .1), .62]       # un passant pris a 0,62
    P[:, k.index("telephoner")], P[:, k.index("autre")] = phone, 1 - phone
    view, seuil = G.choose({"corps": P * 0 + 1 / len(k), "haut": P}, rows)
    assert (view, seuil) == ("haut", 0.3)                                      # 1 sur 20 : accepte
    rows += [dict(kind="passant", label="autre")]
    P = np.r_[P, P[-1:]]                                                       # 2 sur 21 : trop
    view, seuil = G.choose({"haut": P}, rows)
    assert seuil == 0.65 and G.rates(P, rows, seuil)[0][A.PHONE] == (0.8, 1.0)
    # memes decisions que l'application au seuil par defaut
    Q, names = A.merge_phone(P, k)
    assert list(G.decisions(P, A.PHONE_THRESHOLD)) == [A.decide(q, names, A.CAMERA_THRESHOLD) for q in Q]
    lab = G.TC.spread(
        [("f", "v", 1, 0, 1280), ("f", "v", 2, 0, 70)], 4)
    assert len(lab) == 5 and all(e - s >= G.TC.SPAN for *_, s, e in lab)


RED, BLUE = (np.eye(136, dtype=np.float32)[i] for i in (3, 90))


def follow(steps):
    """steps : [(image, [(boite, confiance, couleurs)])]"""
    t = A.PeopleTracker()
    for f, d in steps:
        t.update(f, np.array([b for b, *_ in d], float).reshape(-1, 4), [s for _, s, _ in d], [c for *_, c in d])
    return t, t.finish(steps[-1][0] + 1)


def test_un_reflet_peu_sur_n_est_pas_une_personne():
    t, _ = follow([(f, [([0, 0, 40, 100], .9 if f == 8 else .3, RED), ([300, 0, 340, 100], .4, BLUE)])
                   for f in range(0, 60, 4)])
    assert len(t.tracks) == 1 and min(t.tracks[0].boxes) == 8 and t.tracks[0].last == 56   # .3 suffit pour continuer


def test_personne_cachee_garde_son_numero_sauf_si_elle_a_change():
    def steps(color):
        return [(f, [([0, 0, 40, 100], .9, RED)] if f < 24 else [([30, 0, 70, 100], .9, color)] if f >= 44 else [])
                for f in range(0, 72, 4)]
    t, become = follow(steps(RED))
    assert len(t.tracks) == 1 and become == {1: 1, 2: 1}
    assert t.tracks[0].box_at(34) is None and t.tracks[0].box_at(22) is not None           # rien pendant l'absence
    assert len(follow(steps(BLUE))[0].tracks) == 2


def test_apparition_trop_breve_ignoree():
    t, become = follow([(f, [([0, 0, 40, 100], .9, RED)] + ([([300, 0, 340, 100], .9, BLUE)] if f in (8, 12) else []))
                        for f in range(0, 60, 4)])
    assert len(t.tracks) == 1 and become == {1: 1}


def test_telephone_suivi_dans_la_duree():
    def on(p):
        return A.phone_moments(p, 0.6).tolist()
    assert on([.1, .35, .45, .9, .4, .35, .2, .35]) == [False] + [True] * 5 + [False] * 2      # avant et apres
    assert not any(on([.55] * 8))                                                               # jamais sur : rien
    assert on([.9]) == [True] and on([.1]) == [False]


def test_nom_du_telephone_selon_la_duree():
    k = list(A.ACTIONS)
    p = [0, 0, .05, .4, 0, .05, 0, .5]
    assert A.name_action(p, k)[0] == A.OTHER and A.name_action(p, k, on=True) == ("ecran_telephone", pytest.approx(.45))
    assert A.name_action([0, 0, .8, 0, 0, .1, 0, .1], k, on=False)[0] == A.UNSURE
    assert A.name_action([0, 0, .1, 0, 0, .8, 0, .1], k, on=False)[0] == "lire"


def test_gros_plan_visage_et_mains():
    debout, assis = A.close_up([100, 50, 160, 250]), A.close_up([100, 50, 220, 170])
    assert debout.tolist() == pytest.approx([88, 50, 172, 134])                    # haut du corps, carre, centre
    assert assis[3] - assis[1] == pytest.approx(0.62 * 120) and assis[1] == 50


def test_gros_plan_ne_change_que_le_telephone():
    k = list(A.ACTIONS)
    p = [[0, 0, .1, .2, 0, .6, 0, .1], [0, 0, .3, .3, 0, 0, 0, .4]]
    q = [[0, 0, 0, .05, 0, .05, 0, .9], [0, 0, .9, .05, 0, 0, 0, .05]]
    r = A.add_close(p, q, k)
    assert r.sum(1) == pytest.approx([1, 1])
    assert r[0, k.index("lire")] / r[0, k.index("autre")] == pytest.approx(6)        # proportions du premier modele
    assert r[1, 2] > .5 and A.name_action(r[1], k, phone=.5)[0] == "telephoner"


def test_mesure_sur_videos_entieres():
    from types import SimpleNamespace as N
    from scripts import mesurer_videos as M
    box = [10, 10, 50, 110]
    piste = N(id=1, box_at=lambda f: np.array(box, float))
    res = {"taille": (100, 100), "suivi": N(tracks=[piste]), "pistes": {1: [(k, k + 1, "autre", .9) for k in range(4)]}}
    j = {"size": [200, 200], "boites": {"7": {str(f): [20, 20, 100, 220] for f in range(40)}},
         "actions": {"7": [["telephoner", 1.0, 2.8]]}}
    vrai = M.truth(j, res)
    assert vrai == {1: ["autre", "telephoner", "telephoner", "autre"]}
    c = M.counts([(vrai[1], ["autre", "telephone", "autre", "ecran_telephone"])])
    assert (c["tel"], c["tel_n"], c["faux"], c["faux_n"], c["vus"], c["alertes_n"]) == (1, 2, 1, 2, 1, 0)
    c = M.counts([(["autre"], ["telephone"])] * 3)
    assert c["alertes"] == c["alertes_n"] == 3                 # des personnes, pas des videos
    assert c["alertes"] + M.totals([c, c])["alertes"] == 9


def test_journal_alertes_durables_seulement(tmp_path):
    from src import alertes as L
    lig = [(0, 2, "autre", .9), (2, 4, "ecran_telephone", .7), (4, 5, "incertain", .4), (5, 8, "telephone", .8),
           (8, 10, "ecran_telephone", .6), (10, 14, "autre", .9), (14, 16, "lire", .9)]
    tel, lire = L.episodes(lig, 1)
    assert (tel["debut"], tel["fin"], tel["duree"], tel["action"], tel["confiance"]) == (2, 10, 7, "ecran_telephone", .8)
    assert tel["sommet"] == 6.5 and lire["action"] == "lire"
    assert len(L.episodes(lig, 6)) == 1 and L.episodes(lig, 1, ["lire"]) == [lire]
    assert len(L.episodes([(0, 3, "lire", .9), (3, 6, "autre", .9), (6, 9, "lire", .9)], 1)) == 2      # trop espaces
    assert L.clock(75.4) == "1:15" and L.clock(3725) == "1:02:05"

    v = make_video(tmp_path / "v.avi", n=300)
    before = set(tmp_path.iterdir())
    r = A.analyse(v, FakeModel())
    (a,) = L.journal(r, v)
    assert a["niveau"] == L.ALERT and a["personne"] == 1 and a["nom"] == A.NAMES["telephoner"] and a["heure"] == "0:00"
    assert a["image"].dtype == np.uint8 and a["image"].ndim == 3 and max(a["image"].shape) <= L.IMAGE_SIDE
    assert set(tmp_path.iterdir()) == before                                    # rien n'est ecrit
    assert L.journal(r, min_seconds=60)[0]["niveau"] == L.BRIEF and L.journal(r, min_seconds=60, brief=False) == []


def test_recettes_telephone_et_reste():
    from scripts import choisir_recette as R, kaggle_gpu as K
    rng = np.random.default_rng(0)
    P = {k: rng.dirichlet(np.ones(R.N), 5) for k in R.VIEWS}
    assert np.array_equal(R.mix(P, "actuel"), P["A"])                   # un seul avis : l'application, au bit pres
    q = R.mix(P, "nouveau, tel. en gros plan")
    assert np.allclose(q.sum(1), 1)
    i, j = R.C.index("manger"), R.C.index("lire")
    assert np.allclose(q[:, i] / q[:, j], P["Nc"][:, i] / P["Nc"][:, j])      # hors telephone : l'image large decide
    assert R.cost("actuel") == 1 and R.cost("nouveau, tel. trois avis") == 4
    x = np.concatenate([P[k] for k in R.VIEWS], 1)
    assert all(np.array_equal(R.split(x)[k], P[k]) for k in P)
    assert "choisir_recette.py" in K.JOBS["recette"][2] and len(K.metadata("x", "recette")["kernel_sources"]) == 3


def test_deux_modeles_reunis_comme_dans_la_mesure():
    from scripts import choisir_recette as R
    rng = np.random.default_rng(1)
    wide, near, near2 = (rng.dirichlet(np.ones(R.N), 3) for _ in range(3))
    wide[1] = np.eye(R.N)[R.C.index("lire")]              # telephone exclu en image large : pas de gros plan
    see = [0, 2]
    frames, boxes = [np.zeros((240, 320, 3), np.uint8)] * A.CLIP_LEN, [np.array([10, 10, 60, 200.])] * 3

    class Two:
        tuned, together, view, head_camera, calls = True, True, "corps", (None, None, R.C, None), 0

        def embed(self, clips):
            self.calls += 1
            return wide.copy() if self.calls == 1 else near[see]

        def classify(self, x, camera=False):
            return x

        def classify_close(self, clips):
            assert len(clips) == 2
            return near2[see]
    want = R.mix({"Nc": wide, "Ng": near, "G": near2}, "nouveau, tel. deux gros plans")
    want[1] = wide[1]
    assert np.allclose(A.judge(Two(), frames, boxes), want)


def test_professeur_memes_entrees_et_couches_figees():
    t = pytest.importorskip("transformers")
    import torch
    from scripts import train_gpu as G
    c = t.VJEPA2Config(crop_size=A.SIZE, hidden_size=48, num_attention_heads=2, num_hidden_layers=3, num_pooler_layers=1,
                       pred_hidden_size=48, pred_num_attention_heads=2, pred_num_hidden_layers=1)
    net = G.Teacher(c, trained=1)
    y = net(torch.randn(2, 3, A.CLIP_LEN, A.SIZE, A.SIZE))
    assert y.shape == (2, len(G.CLASSES))
    y.sum().backward()
    assert all(p.grad is None for m in net.layers[:2] for p in m.parameters())
    assert all(p.grad is not None for p in net.layers[2].parameters()) and net.head[1].weight.grad is not None


def test_eleve_contre_application():
    from scripts import choisir_recette as R, kaggle_gpu as K
    old = R.VIEWS, R.RECIPES, R.NOW, R.BASE, R.GATE
    try:
        R.student()
        P = {k: np.random.default_rng(3).dirichlet(np.ones(R.N), 4) for k in R.VIEWS}
        P["Nc"][0] = np.eye(R.N)[R.C.index("lire")]
        q = R.mix(P, "application")
        assert np.array_equal(q[0], P["Nc"][0])                                     # telephone exclu : image large seule
        assert np.allclose(q[1:], A.add_phone(P["Nc"], [P["Ng"], P["G"]], R.C)[1:])
        assert R.cost("eleve, buste") == 1 and all(k in P for b, e in R.RECIPES.values() for k in (b, *e))
    finally:
        R.VIEWS, R.RECIPES, R.NOW, R.BASE, R.GATE = old
    compile(K.JOBS["eleve"][2], "r", "exec")
    assert len(K.metadata("x", "eleve")["kernel_sources"]) == 3


def test_gros_modele_seulement_dans_le_doute():
    from scripts import choisir_professeur as D, kaggle_gpu as K
    rng, i = np.random.default_rng(5), D.C.index
    P = {k: rng.dirichlet(np.ones(len(D.C)), 3) for k in D.VIEWS}
    P["Nc"] = np.full((3, len(D.C)), 0.01)
    P["Nc"][0, i("lire")], P["Nc"][1, i("ecran_telephone")], P["Nc"][2, [i("manger"), i("boire")]] = .93, .93, .47
    q, see = D.duo(P, ["Th"], 0.05)
    assert see.tolist() == [False, True, False] and np.array_equal(q[[0, 2]], P["Nc"][[0, 2]])
    assert np.allclose(q[1], A.add_phone(P["Nc"], [P["Th"]], D.C)[1])
    q, see = D.duo(P, ["Th"], 0.05, 0.6)                       # entre manger et boire : le gros modele aide
    assert see.tolist() == [False, True, True] and np.allclose(q.sum(1)[1:], 1) and not np.allclose(q[2], P["Nc"][2])
    compile(K.JOBS["duo"][2], "r", "exec")
