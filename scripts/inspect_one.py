import sys, glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("data/raw/**/*.parquet", recursive=True))[0]
df = pd.read_parquet(path)
print(path)
print(df.head())
print("frames:", df.frame.nunique(), "| types:", df.type.unique())
for h in ["left_hand", "right_hand"]:
    sub = df[df.type == h]
    print(h, "frames avec main detectee:", sub.groupby("frame").x.apply(lambda s: s.notna().any()).sum())

# main la plus presente
hand = max(["left_hand", "right_hand"], key=lambda h: df[df.type == h].x.notna().sum())
sub = df[(df.type == hand)].dropna(subset=["x"])
frame = sub.frame.iloc[len(sub) // 2]
pts = sub[sub.frame == frame].sort_values("landmark_index")
bones = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
xy = pts.set_index("landmark_index")[["x", "y"]]
fig, ax = plt.subplots(figsize=(4, 4))
for a, b in bones:
    ax.plot(xy.loc[[a, b], "x"], xy.loc[[a, b], "y"], "b-")
ax.scatter(xy.x, xy.y, c="r", s=15)
ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(f"{hand} - frame {frame}")
fig.savefig("outputs/hand.png", dpi=120)
print("image: outputs/hand.png")
