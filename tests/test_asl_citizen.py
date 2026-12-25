"""Lecture du zip ASL Citizen (format simule, sans video)."""
import io, sys, pathlib, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import asl_citizen as ac


def test_decoupage_et_signes_communs(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as w:
        w.writestr("ASL/splits/train.csv", "Participant ID,Video file,Gloss,ASL-LEX Code\nP1,1.mp4,DRINK1,a\nP1,2.mp4,HELLO,b\n")
        w.writestr("ASL/splits/test.csv", "Participant ID,Video file,Gloss,ASL-LEX Code\nP9,3.mp4,Bye,c\n")
    with zipfile.ZipFile(z) as r:
        rows = ac.read_splits(r)
    assert len(rows) == 3 and {x["split"] for x in rows} == {"train", "test"}
    m = ac.match(rows, ["drink", "bye"])
    assert sorted((x["sign"], x["split"], x["participant"]) for x in m) == [("bye", "test", "P9"), ("drink", "train", "P1")]
    assert ac.norm_gloss("Thank You2") == "thankyou"
    d = tmp_path / "out" / "drink"; d.mkdir(parents=True)
    np.save(d / "train__P1__1.npy", np.zeros((8, 24, 3))); np.save(d / "test__P9__3.npy", np.zeros((8, 24, 3)))
    assert len(ac.load("train", tmp_path / "out")["drink"]) == 1 and len(ac.load(None, tmp_path / "out")["drink"]) == 2


def test_signes_en_plus():
    rows = [dict(split="train", video=f"{i}.mp4", gloss=g, participant="P")
            for i, g in enumerate(["APPLE"] * 3 + ["GLASS1", "GLASS2"] * 4 + ["DRINK1"] * 5 + ["EAT"] * 6 + ["BOOK"] * 2)]
    assert ac.extra_signs(rows, ["drink"], 5) == ["apple", "book"]


def test_copie_videos_de_test(tmp_path):
    from src import app_logic as al
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as w:
        w.writestr("ASL/splits/train.csv", "Participant ID,Video file,Gloss,ASL-LEX Code\nP1,1.mp4,DRINK1,a\n")
        w.writestr("ASL/splits/test.csv", "Participant ID,Video file,Gloss,ASL-LEX Code\nP9,3.mp4,DRINK1,c\n")
        w.writestr("ASL/videos/1.mp4", b"train"); w.writestr("ASL/videos/3.mp4", b"test")
    files = ac.copy_test_videos(z, ["drink", "bye"], tmp_path / "out")
    assert [f.name for f in files] == ["citizen_test__drink__P9__3.mp4"] and files[0].read_bytes() == b"test"
    assert al.is_test_video(files[0]) and not al.is_test_video("drink.mp4")
