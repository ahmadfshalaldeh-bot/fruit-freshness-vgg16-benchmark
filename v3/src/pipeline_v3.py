# %% [markdown]
# # One Photograph, Nine Files — round-1 revision experiments (run 6)
#
# **Run on Google Colab:** Runtime → Change runtime type → **A100 GPU + High RAM** → Runtime → **Run all**.
# Every fit is written to Google Drive (`MyDrive/fruit_v2_results`) as soon as it finishes; if Colab disconnects,
# press **Run all** again and finished fits are skipped. Earlier results in the same folder are reused, never changed.
#
# Before running: put the Mendeley *Fresh and Rotten Fruits Dataset* zip (CC BY 4.0, DOI 10.17632/bdd69gyhv8.1) in
# `MyDrive/fruit_v2_results/external/`. Without it the external test (E10) is skipped and everything else still runs.
#
# New experiments, in the order they run (switch on/off in cell 0):
# * **E2b** related-image detection: DINOv2 (plain and rotation-pooled), CLIP, VGG16, pHash and ORB+RANSAC;
#   precision–recall curves, average precision, Recall@1/@8, group recovery (no training).
# * **Visual audit sheets** for the author (private, never archived or published).
# * **Seed 3** of the matched study (frozen and fine-tuned VGG16).
# * **E6** exposure levels k = 1 and 4 (k = 0 and 7 are the existing arms), three seeds, frozen and fine-tuned VGG16.
# * **E3b** the matched study with ResNet-50, frozen and fine-tuned, two seeds.
# * **E8** originals-only training with online augmentation and an equal number of updates.
# * **E7** donor sensitivity: two further donor draws per split.
# * **E4x** image-level vs capture-group protocol with external evaluation, VGG16 and ResNet-50.
# * **E9** (inside every new fit): originals with black corners added; rotations with black corners filled.
# * **E10** (inside every new fit): external real photographs with expert labels.
#
# Approximate A100 time: 14–16 h in total; two sessions. The order puts the most important results first.

# %% 0. Configuration
import os, sys
from pathlib import Path

RUN_E1, RUN_E2, RUN_E3, RUN_E3_FT, RUN_E4, RUN_E5 = False, False, False, False, False, False   # done in runs 4-5
RUN_E2B, RUN_AUDIT_SHEETS, RUN_SEED3, RUN_E6, RUN_E3B, RUN_E8, RUN_E7, RUN_E4X = True, True, True, True, True, True, True, True
USE_DRIVE = True                     # keep results in Google Drive so a disconnect loses nothing
PREPROCESS = "vgg_caffe"             # documented VGG16 input: RGB->BGR, ImageNet mean subtraction, no /255
MIXED_PRECISION = True
IMG_SIZE, BATCH = 224, 32
N_FOLDS = 5
E3_SEEDS = [1, 2]                    # replicate seeds per split (frozen backbone)
E3_FT_SEEDS = [1, 2]
E3_EPOCHS_FROZEN = 30                # fixed, predeclared update budget (no early stopping, final weights evaluated)
E3_EPOCHS_FT = 12
LR_FROZEN, LR_FT = 1e-4, 1e-5
E4_REPEATS = 3                       # repeated protocol comparison (early stopping as in v1)
E4_MAX_EPOCHS, E4_PATIENCE = 100, 10
PHASH_MAX = 6
E6_DOSES, E6_SEEDS = [1, 4], [1, 2, 3]         # k = 0 and k = 7 are the unexposed and exposed arms of the matched study
E3B_SEEDS = [1, 2]                              # ResNet-50
E7_SEED, E7_REDRAWS = 1, [1, 2]                 # donor re-draws (draw 0 is the submitted one)
E8_SEEDS = [1, 2]
EXTERNAL_DIR_NAME = "external"                  # MyDrive/fruit_v2_results/external/*.zip
KAGGLE_DATASET = "sriramr/fruits-fresh-and-rotten-for-classification"
V1_MANIFEST_URLS = {   # archived v1 split assignments (exact memberships for E5)
    "image": "https://raw.githubusercontent.com/ahmadfshalaldeh-bot/fruit-freshness-vgg16-benchmark/v1.0/results/image_split/S1_manifest_with_split.csv",
    "photo": "https://raw.githubusercontent.com/ahmadfshalaldeh-bot/fruit-freshness-vgg16-benchmark/v1.0/results/photo_split/S1_manifest_with_split.csv",
}

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/fruit_v2_results")
else:
    OUT = Path("/content/fruit_v2_results") if IN_COLAB else Path("fruit_v2_results")
for sub in ["audit", "embed", "runs", "designs", "external", "visual_audit"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
print("Results folder:", OUT)

# %% 1. Imports, seeds and the shared design module
import json, hashlib, platform, subprocess, datetime, random, zipfile, math, time
import numpy as np, pandas as pd
from PIL import Image
random.seed(0); np.random.seed(0)
sys.path.insert(0, ".")   # design_v2.py is written by the cell above
from design_v2 import (CLASSES, NAMES, VARIANTS, DERIVED, add_provenance, capture_groups,
                       stratified_group_folds, matched_design, matched_design_x, dose_train,
                       originals_only_train, split_integrity)
utc = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

# %% 2. Download and provenance record
try:
    import kagglehub
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True); import kagglehub
DATA_ROOT = Path(kagglehub.dataset_download(KAGGLE_DATASET))
prov = {"source": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}", "kagglehub_path": str(DATA_ROOT),
        "downloaded_utc": utc(), "kagglehub_version": getattr(kagglehub, "__version__", "unknown")}
(OUT / "audit" / "provenance_run6.json").write_text(json.dumps(prov, indent=2)); print(prov)

# %% 3. Inventory, checksums and perceptual hashes (cached)
from scipy.fft import dctn
INV = OUT / "audit" / "inventory.csv"; PH = OUT / "audit" / "phash_d4.npy"
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def phash_d4(img):
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64); out = []
    for flip in (False, True):
        a = np.fliplr(g) if flip else g
        for k in range(4):
            d = dctn(np.rot90(a, k), norm="ortho")[:8, :8]
            out.append(np.packbits((d > np.median(d)).flatten()).view(">u8")[0])
    return np.array(out, dtype=np.uint64)
if INV.exists() and PH.exists():
    inv = pd.read_csv(INV); PHASH = np.load(PH)
else:
    lookup = {c.lower(): c for c in CLASSES}; rows = []
    for p in sorted(DATA_ROOT.rglob("*")):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.parent.name.lower() in lookup:
            parts = [s.lower() for s in p.relative_to(DATA_ROOT).parts]
            rows.append({"path": str(p), "relative_path": p.relative_to(DATA_ROOT).as_posix(), "label": lookup[p.parent.name.lower()],
                         "source_split": "train" if "train" in parts else ("test" if "test" in parts else "unspecified")})
    inv = pd.DataFrame(rows); hs = []; sh = []; meta = []
    for i, p in enumerate(inv.path):
        sh.append(sha256_file(p))
        with Image.open(p) as im:
            im.load(); meta.append((im.width, im.height, im.mode)); hs.append(phash_d4(im.convert("RGB")))
        if i % 3000 == 0: print("hashed", i)
    inv["sha256"] = sh; inv[["width", "height", "mode"]] = pd.DataFrame(meta)
    PHASH = np.stack(hs); inv.to_csv(INV, index=False); np.save(PH, PHASH)
inv = add_provenance(inv)
print(len(inv), "files")

# %% 4. Analysis set (exact copies removed) and capture groups
inv["phash_row"] = np.arange(len(inv))
work = inv.sort_values("relative_path").drop_duplicates("sha256", keep="first").reset_index(drop=True)
H = PHASH[work.phash_row.to_numpy()]
def popcount(x):
    return np.bitwise_count(x) if hasattr(np, "bitwise_count") else np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)
pairs = []
for s in range(0, len(work), 128):
    d = popcount(H[s:s + 128][:, None, :] ^ H[:, 0][None, :, None]).min(-1)
    ii, jj = np.nonzero(d <= PHASH_MAX); ii += s; keep = jj > ii
    pairs += [(int(i), int(j), int(d[i - s, j])) for i, j in zip(ii[keep], jj[keep])]
pairs = pd.DataFrame(pairs, columns=["i", "j", "hamming"])
work["group"] = capture_groups(work, list(zip(pairs.loc[pairs.hamming == 0, "i"], pairs.loc[pairs.hamming == 0, "j"])))
work["label_idx"] = work.label.map({c: k for k, c in enumerate(CLASSES)})
_prev = OUT / "audit" / "manifest_v2.csv"
if _prev.exists():   # the collection must be byte-identical to the one used for the submitted results
    _p = pd.read_csv(_prev, usecols=["relative_path", "sha256", "group"])
    assert (_p.relative_path.values == work.relative_path.values).all() and (_p.sha256.values == work.sha256.values).all(), "dataset changed"
    assert (_p.group.values == work.group.values).all(), "capture groups changed"
    print("dataset check: all", len(work), "files identical to the submitted manifest (SHA-256)")
else:
    work.drop(columns=["path"]).to_csv(_prev, index=False)
if not (OUT / "audit" / "phash_pairs.csv").exists(): pairs.to_csv(OUT / "audit" / "phash_pairs.csv", index=False)
print(len(work), "unique images |", work.family.nunique(), "families |", work.group.nunique(), "capture groups")

# %% 5. E1 — provenance audit outputs
if RUN_E1:
    A = {}
    fam_src = work.groupby("family").source_split.agg(lambda s: "+".join(sorted(set(s))))
    te = work[work.source_split == "test"]; trf = set(work[work.source_split == "train"].family)
    A["kaggle_native"] = {"families_by_folder": fam_src.value_counts().to_dict(), "official_test_images": len(te),
                          "official_test_with_sibling_in_official_train": int(te.family.isin(trf).sum()),
                          "per_class": {c: [int(d.family.isin(trf).sum()), len(d)] for c, d in te.groupby("label")}}
    fam = work.family.to_numpy(); var = work.variant.to_numpy()
    pairs["same_family"] = fam[pairs.i] == fam[pairs.j]
    pairs["version_pair"] = ["|".join(sorted(x)) for x in zip(var[pairs.i], var[pairs.j])]
    pairs["cross_label"] = work.label.to_numpy()[pairs.i] != work.label.to_numpy()[pairs.j]
    true_pairs = int(sum(k * (k - 1) // 2 for k in work.groupby("family").size()))
    A["phash"] = {"true_sibling_pairs": true_pairs, "by_threshold": {}}
    for t in (0, 2, 4, 6):
        q = pairs[pairs.hamming <= t]
        A["phash"]["by_threshold"][t] = {"linked": len(q), "sibling": int(q.same_family.sum()), "cross_label": int(q.cross_label.sum()),
                                         "true_links_by_version_pair": q[q.same_family].version_pair.value_counts().to_dict()}
    # residual repeated captures: zero-distance links between different families
    x = pairs[(pairs.hamming == 0) & ~pairs.same_family].copy()
    eq = []
    for i, j in zip(x.i, x.j):
        a = np.asarray(Image.open(work.path[i]).convert("RGB")); b = np.asarray(Image.open(work.path[j]).convert("RGB"))
        if a.shape == b.shape:
            eq.append(("identical" if np.array_equal(a, b) else "same size, different pixels", float(np.abs(a.astype(int) - b).mean())))
        else:
            eq.append(("different size", float("nan")))
    x["pixel_check"], x["mean_abs_diff"] = [e[0] for e in eq], [e[1] for e in eq]
    x.assign(file_i=work.relative_path[x.i].values, file_j=work.relative_path[x.j].values).to_csv(OUT / "audit" / "cross_family_tau0_pairs.csv", index=False)
    A["cross_family_tau0"] = {"pairs": len(x), "pixel_check": x.pixel_check.value_counts().to_dict(),
                              "families": int(work.family.nunique()), "capture_groups": int(work.group.nunique())}
    # corner padding of the creator's stored versions (fraction of near-black / near-white / transparent corner pixels)
    rows = []
    rng = np.random.default_rng(0)
    for v, d in work.groupby("variant"):
        for p in d.path.sample(min(150, len(d)), random_state=0):
            im = Image.open(p); arr = np.asarray(im.convert("RGBA")); h, w = arr.shape[:2]; c = max(2, int(0.08 * min(h, w)))
            corners = np.concatenate([arr[:c, :c].reshape(-1, 4), arr[:c, -c:].reshape(-1, 4), arr[-c:, :c].reshape(-1, 4), arr[-c:, -c:].reshape(-1, 4)])
            rgb = corners[:, :3].astype(int)
            rows.append({"variant": v, "black": float((rgb.max(1) <= 10).mean()), "white": float((rgb.min(1) >= 245).mean()),
                         "transparent": float((corners[:, 3] < 10).mean()), "mode": im.mode})
    cs = pd.DataFrame(rows).groupby("variant")[["black", "white", "transparent"]].mean().reindex(VARIANTS)
    cs.to_csv(OUT / "audit" / "corner_padding.csv"); A["corner_padding"] = cs.round(4).to_dict(orient="index")
    (OUT / "audit" / "E1_audit.json").write_text(json.dumps(A, indent=2, default=str))
    print(json.dumps({k: A[k] for k in ["kaggle_native", "cross_family_tau0"]}, indent=1, default=str)); print(cs)

# %% 6. TensorFlow, image cache and preprocessing
import tensorflow as tf
for _g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_g, True)   # leave GPU memory for the PyTorch detectors in E2b
if MIXED_PRECISION:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
try:
    tf.config.experimental.enable_op_determinism()
    tf.random.set_seed(0)  # determinism needs a global seed; each fit re-seeds itself
except Exception as e:
    print("determinism unavailable:", e)
print("TF", tf.__version__, tf.config.list_physical_devices("GPU"))
CACHE = Path("/content/img_cache_224.npy") if IN_COLAB else Path("img_cache_224.npy")
if CACHE.exists():
    IMGS = np.load(CACHE)
else:
    IMGS = np.empty((len(work), IMG_SIZE, IMG_SIZE, 3), np.uint8)
    for k, p in enumerate(work.path):
        im = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        IMGS[k] = tf.cast(tf.clip_by_value(tf.round(tf.image.resize(im, (IMG_SIZE, IMG_SIZE), method="bilinear")), 0, 255), tf.uint8).numpy()
        if k % 3000 == 0: print("decoded", k)
    np.save(CACHE, IMGS)
Y = work.label_idx.to_numpy(np.int32)

# ---- E9: black-corner probes, built from the 224-pixel cache (rows appended after the 13,599 collection images)
import cv2
ROT_ANGLE = {"rotated_by_15": 15, "rotated_by_30": 30, "rotated_by_45": 45, "rotated_by_60": 60, "rotated_by_75": 75}
def corner_mask(angle):            # 1 inside the area a same-size rotation keeps, 0 in the corners it empties
    M = cv2.getRotationMatrix2D(((IMG_SIZE - 1) / 2, (IMG_SIZE - 1) / 2), angle, 1.0)
    return cv2.warpAffine(np.ones((IMG_SIZE, IMG_SIZE), np.float32), M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)
def fill_black_border(img, thr=10):
    dark = (img.max(-1) <= thr).astype(np.uint8)
    n, lab_ = cv2.connectedComponents(dark, connectivity=4)
    edge = set(np.unique(np.r_[lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]])) - {0}
    m = np.isin(lab_, list(edge)).astype(np.uint8)
    return (cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA) if m.any() else img), float(m.mean())
orig_rows = np.where(work.variant.to_numpy() == "original")[0]
rot_rows = np.where(work.variant.isin(list(ROT_ANGLE)).to_numpy())[0]
angles = [15, 30, 45, 60, 75]
CORN = np.empty((len(orig_rows), IMG_SIZE, IMG_SIZE, 3), np.uint8); corner_angle = []
for j, r in enumerate(orig_rows):
    a = angles[int(hashlib.md5(work.family.iat[r].encode()).hexdigest(), 16) % 5]; corner_angle.append(a)
    CORN[j] = (IMGS[r] * corner_mask(a)[..., None]).astype(np.uint8)
FILL = np.empty((len(rot_rows), IMG_SIZE, IMG_SIZE, 3), np.uint8); filled_share = []
for j, r in enumerate(rot_rows):
    FILL[j], fs_ = fill_black_border(IMGS[r]); filled_share.append(fs_)
print(f"E9 probes: {len(orig_rows)} originals with corners added; {len(rot_rows)} rotations with corners filled "
      f"(mean filled share {np.mean(filled_share):.3f})")

# ---- E10: external real photographs (Mendeley Fresh and Rotten Fruits Dataset, CC BY 4.0), originals only
EXT_ROWS = []; ext = pd.DataFrame()
zips = sorted((OUT / EXTERNAL_DIR_NAME).glob("*.zip"))
if zips:
    EXT_ROOT = Path("/content/external_data")
    if not EXT_ROOT.exists():
        for z_ in zips:
            zipfile.ZipFile(z_).extractall(EXT_ROOT)
        for inner in list(EXT_ROOT.rglob("*.zip")):          # Mendeley archives are often nested
            zipfile.ZipFile(inner).extractall(inner.parent / inner.stem)
    erows = []
    for p in sorted(EXT_ROOT.rglob("*")):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}: continue
        parts = " ".join(s.lower() for s in p.relative_to(EXT_ROOT).parts[:-1])
        state = "fresh" if "fresh" in parts else ("rotten" if "rotten" in parts else None)
        fruit = next((f for f in ("apple", "banana", "orange") if f in parts), None)
        erows.append({"path": str(p), "relative_path": p.relative_to(EXT_ROOT).as_posix(), "state": state, "fruit": fruit,
                      "augmented": "augment" in parts})
    ext = pd.DataFrame(erows)
    if len(ext):
        ext["sha256"] = [sha256_file(p) for p in ext.path]
        SUFFIX = {"apple": "apples", "banana": "banana", "orange": "oranges"}
        ext["label"] = [f"{s_}{SUFFIX[f_]}" if (s_ and f_) else None for s_, f_ in zip(ext.state, ext.fruit)]
        keep = ext.state.notna() & ext.fruit.notna() & ~ext.augmented
        ext["kept"] = keep & ~ext.sha256.duplicated() & ~ext.sha256.isin(set(work.sha256))
        ext.drop(columns=["path"]).to_csv(OUT / "audit" / "external_inventory.csv", index=False)
        ext = ext[ext.kept].reset_index(drop=True)
        EXTI = np.empty((len(ext), IMG_SIZE, IMG_SIZE, 3), np.uint8)
        for k_, p in enumerate(ext.path):
            im = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
            EXTI[k_] = tf.cast(tf.clip_by_value(tf.round(tf.image.resize(im, (IMG_SIZE, IMG_SIZE), method="bilinear")), 0, 255), tf.uint8).numpy()
        print("E10 external images kept:", len(ext), ext.label.value_counts().to_dict())
else:
    print("E10: no zip in", OUT / EXTERNAL_DIR_NAME, "- external test skipped")

# ---- one image array and one metadata table for the collection, the probes and the external set
n0 = len(work)
cols = ["relative_path", "family", "group", "variant", "label"]
meta_parts = [work[cols]]
m_c = work.iloc[orig_rows][cols].copy(); m_c["variant"] = [f"original_corners_{a}" for a in corner_angle]; meta_parts.append(m_c)
m_f = work.iloc[rot_rows][cols].copy(); m_f["variant"] = m_f["variant"] + "_filled"; meta_parts.append(m_f)
if len(ext):
    m_e = pd.DataFrame({"relative_path": "external/" + ext.relative_path, "family": "ext|" + ext.relative_path,
                        "group": "ext|" + ext.relative_path, "variant": "external", "label": ext.label}); meta_parts.append(m_e)
META = pd.concat(meta_parts, ignore_index=True)
IMGS = np.concatenate([IMGS, CORN, FILL] + ([EXTI] if len(ext) else []), axis=0); del CORN, FILL
CORNER_OF = {int(r): n0 + j for j, r in enumerate(orig_rows)}
FILLED_OF = {int(r): n0 + len(orig_rows) + j for j, r in enumerate(rot_rows)}
EXT_IDX = np.arange(n0 + len(orig_rows) + len(rot_rows), len(META))
Y = META.label.map({c: k for k, c in enumerate(CLASSES)}).to_numpy(np.int32)
assert (Y[:n0] == work.label_idx.to_numpy()).all() and len(IMGS) == len(META)
def probe_sets(eval_original, eval_withheld):
    s_ = {"orig_corner": np.array([CORNER_OF[int(r)] for r in eval_original])}
    h = [FILLED_OF[int(r)] for r in eval_withheld if int(r) in FILLED_OF]
    if h: s_["held_filled"] = np.array(h)
    hr = np.array([int(r) for r in eval_withheld if int(r) in FILLED_OF])
    if len(hr): s_["held_rot"] = hr
    if len(EXT_IDX): s_["ext"] = EXT_IDX
    return s_
MEAN_BGR = tf.constant([103.939, 116.779, 123.68], tf.float32)
def to_model_input(x):            # x: float32 RGB in [0, 255]
    if PREPROCESS == "vgg_caffe":
        return x[..., ::-1] - MEAN_BGR
    return x / 255.0
DEG = math.pi / 180.0
def _mat(*v):                     # nine [B] tensors -> [B, 3, 3]
    return tf.reshape(tf.stack(v, axis=-1), [-1, 3, 3])
def augment_batch(x, sd):         # x: [B,H,W,3] float32 in [0,255]; sd: int64 [2] seed. Stateless, so tf.data can run it in parallel
    B = tf.shape(x)[0]; S = float(IMG_SIZE); one, zero = tf.ones([B]), tf.zeros([B])
    ks = tf.random.experimental.stateless_split(sd, num=9)
    U = lambda k, shape, lo, hi: tf.random.stateless_uniform(shape, seed=ks[k], minval=lo, maxval=hi)
    x = tf.where(U(0, [B, 1, 1, 1], 0.0, 1.0) < 0.5, x[:, :, ::-1, :], x)
    x = tf.where(U(1, [B, 1, 1, 1], 0.0, 1.0) < 0.5, x[:, ::-1, :, :], x)
    th = U(2, [B], -20.0, 20.0) * DEG; sh = U(3, [B], -0.1, 0.1) * DEG
    zx, zy = U(4, [B], 0.8, 1.2), U(5, [B], 0.8, 1.2)
    tx, ty = U(6, [B], -0.1, 0.1) * S, U(7, [B], -0.1, 0.1) * S
    c, s = tf.cos(th), tf.sin(th); ctr = (S - 1.0) / 2.0
    Cf = _mat(one, zero, one * ctr, zero, one, one * ctr, zero, zero, one)
    Cb = _mat(one, zero, -one * ctr, zero, one, -one * ctr, zero, zero, one)
    T = _mat(one, zero, tx, zero, one, ty, zero, zero, one)
    R = _mat(c, -s, zero, s, c, zero, zero, zero, one)
    SH = _mat(one, -tf.sin(sh), zero, zero, tf.cos(sh), zero, zero, zero, one)
    Z = _mat(zx, zero, zero, zero, zy, zero, zero, zero, one)
    M = Cf @ T @ R @ SH @ Z @ Cb
    M = M / M[:, 2:3, 2:3]
    tv = tf.stack([M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 2, 0], M[:, 2, 1]], axis=-1)
    x = tf.raw_ops.ImageProjectiveTransformV3(images=x, transforms=tv, output_shape=tf.constant([IMG_SIZE, IMG_SIZE]),
                                              fill_value=0.0, interpolation="BILINEAR", fill_mode="NEAREST")
    return tf.clip_by_value(x * U(8, [B, 1, 1, 1], 0.8, 1.2), 0.0, 255.0)
Y1H = np.eye(6, dtype=np.float32)[Y]
def _fetch_batch(b):              # one numpy gather per batch (cheap; runs serially under op determinism)
    x = tf.numpy_function(lambda j: IMGS[j], [b], tf.uint8); x.set_shape((None, IMG_SIZE, IMG_SIZE, 3))
    y = tf.numpy_function(lambda j: Y1H[j], [b], tf.float32); y.set_shape((None, 6))
    return x, y
def make_ds(idx, training, seed=0, raw=False):
    """raw=True: float32 RGB in [0,255]; augmentation and VGG preprocessing then run on the GPU inside the model.
    Training streams are shuffled and repeated; fit() is given steps_per_epoch=ceil(n/BATCH)."""
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(idx, np.int64))
    if training:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH).map(_fetch_batch)
    def _raw(x, y): return tf.cast(x, tf.float32), y
    def _pre(x, y): return to_model_input(tf.cast(x, tf.float32)), y
    f = _raw if raw else _pre
    ds = ds.map(f, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    if training:
        ds = ds.repeat()
    return ds.prefetch(tf.data.AUTOTUNE)

_ds = make_ds(np.arange(min(4096, len(work))), True, raw=True)
for xb, yb in _ds.take(4): pass
_t = time.time(); _n = 0
for xb, yb in _ds.take(64):
    _n += 1
print("pipeline check:", tuple(xb.shape), tuple(yb.shape), "range", float(tf.reduce_min(xb)), "to", float(tf.reduce_max(xb)),
      f"| {(time.time() - _t) / _n * 1000:.0f} ms per batch | CPUs: {os.cpu_count()}")

# %% 7. Models and the generic fit/evaluate routine
class VGGPreprocess(tf.keras.layers.Layer):
    """RGB [0,255] -> VGG16 'caffe' input (BGR, ImageNet mean subtracted), or unit scaling if PREPROCESS != 'vgg_caffe'."""
    def call(self, x):
        if PREPROCESS == "vgg_caffe":
            return tf.keras.ops.flip(x, axis=-1) - tf.keras.ops.convert_to_tensor([103.939, 116.779, 123.68], dtype="float32")
        return x / 255.0

class RandomBrightnessScale(tf.keras.layers.Layer):
    """Multiplicative brightness in [lo, hi] per image (as Keras ImageDataGenerator brightness_range), training only."""
    def __init__(self, lo=0.8, hi=1.2, **kw):
        super().__init__(**kw); self.lo, self.hi = lo, hi; self.sg = tf.keras.random.SeedGenerator()
    def call(self, x, training=None):
        if not training:
            return x
        f = tf.keras.random.uniform((tf.keras.ops.shape(x)[0], 1, 1, 1), self.lo, self.hi, seed=self.sg)
        return tf.keras.ops.clip(x * f, 0.0, 255.0)

def build_model(fine_tune, backbone="vgg16"):
    """Augmentation runs on the GPU and only during training (flips, +-20 deg rotation, independent x/y zoom 0.8-1.2,
    +-10% shifts, brightness 0.8-1.2, nearest fill), matching the v1 ImageDataGenerator policy except its 0.1-degree shear."""
    L = tf.keras.layers; f32 = dict(dtype="float32")
    # VGG16 and ResNet-50 Keras weights both expect the 'caffe' convention (BGR, ImageNet mean subtracted, no scaling)
    BB = {"vgg16": tf.keras.applications.VGG16, "resnet50": tf.keras.applications.ResNet50}[backbone]
    base = BB(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = bool(fine_tune)
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = L.RandomFlip("horizontal_and_vertical", **f32)(inp)
    x = L.RandomRotation(20 / 360, fill_mode="nearest", **f32)(x)
    x = L.RandomZoom(height_factor=(-0.2, 0.2), width_factor=(-0.2, 0.2), fill_mode="nearest", **f32)(x)
    x = L.RandomTranslation(0.1, 0.1, fill_mode="nearest", **f32)(x)
    x = RandomBrightnessScale(**f32)(x)
    x = VGGPreprocess(**f32)(x)
    x = base(x, training=False)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(256, activation="relu")(x); x = L.Dropout(0.5)(x)
    x = L.Dense(128, activation="relu")(x); x = L.Dropout(0.5)(x)
    out = L.Dense(6, activation="softmax", dtype="float32")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(LR_FT if fine_tune else LR_FROZEN), loss="categorical_crossentropy",
              metrics=["accuracy"], jit_compile=False)
    return m

def run_fit(run_id, train_idx, val_idx, eval_sets, fine_tune, seed, epochs, early_stop=False, init_from=None,
            backbone="vgg16", require_init=False, validation_freq=1, test_idx=None, exposed_ok=False):
    """Train once and save history, predictions and a run record. Skips if the record exists."""
    rec_path = OUT / "runs" / f"{run_id}.json"
    if rec_path.exists():
        print("skip", run_id); return json.loads(rec_path.read_text())
    integ = split_integrity(work, np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx), exposed_ok) if test_idx is not None else None
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    model = build_model(fine_tune, backbone)
    init_path = OUT / "runs" / f"{init_from}.init_gpuaug.weights.h5" if init_from else None
    if init_path is not None and init_path.exists():
        model.load_weights(str(init_path))            # identical initial weights for the paired arm
    elif require_init:
        raise FileNotFoundError(f"{init_path} is missing: this run must start from the weights of its matched pair")
    elif init_from:
        model.save_weights(str(init_path))
    start_digest = hashlib.sha256(b"".join(np.ascontiguousarray(w).tobytes() for w in model.get_weights())).hexdigest()
    tf.keras.utils.set_random_seed(seed)              # same RNG stream for data order and augmentation
    cbs = [tf.keras.callbacks.CSVLogger(str(OUT / "runs" / f"{run_id}.history.csv"))]
    if early_stop:
        cbs.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=E4_PATIENCE, restore_best_weights=True))
    t0 = time.time()
    h = model.fit(make_ds(train_idx, True, seed, raw=True), steps_per_epoch=math.ceil(len(train_idx) / BATCH), validation_data=make_ds(val_idx, False, raw=True), epochs=epochs, callbacks=cbs, verbose=2 if validation_freq == 1 else 0, validation_freq=validation_freq)
    rec = {"run_id": run_id, "fine_tune": fine_tune, "seed": seed, "epochs_run": len(h.history["loss"]),
           "updates": int(len(h.history["loss"]) * math.ceil(len(train_idx) / BATCH)), "n_train": int(len(train_idx)),
           "n_val": int(len(val_idx)), "minutes": round((time.time() - t0) / 60, 2), "preprocess": PREPROCESS,
           "finished_utc": utc(), "start_weights_sha256": start_digest,
           "optimizer_iterations": int(model.optimizer.iterations.numpy()), "backbone": backbone, "init_from": init_from,
           "split_integrity": integ, "eval": {}}
    if early_stop:
        rec["best_epoch"] = int(np.argmin(h.history["val_loss"]) + 1)
    for name, idx in eval_sets.items():
        pr = model.predict(make_ds(idx, False, raw=True), verbose=0)
        df = pd.DataFrame({"row": idx, "relative_path": META.relative_path.to_numpy()[idx], "family": META.family.to_numpy()[idx],
                           "group": META.group.to_numpy()[idx], "variant": META.variant.to_numpy()[idx], "label": Y[idx], "pred": pr.argmax(1)})
        for k in range(6): df[f"p{k}"] = pr[:, k].round(6)
        df.to_csv(OUT / "runs" / f"{run_id}.{name}.csv", index=False)
        rec["eval"][name] = {"n": len(df), "correct": int((df.label == df.pred).sum())}
    rec_path.write_text(json.dumps(rec, indent=2)); print(run_id, rec["eval"], rec["minutes"], "min")
    return rec

tf.keras.utils.set_random_seed(0)
_m = build_model(False); _d = make_ds(np.arange(min(4096, len(work))), True, raw=True)
_m.fit(_d, steps_per_epoch=5, epochs=1, verbose=0)                     # build and warm up
_t = time.time(); _m.fit(_d, steps_per_epoch=40, epochs=1, verbose=0)
print(f"training speed check: {(time.time() - _t) / 40 * 1000:.0f} ms per step (frozen VGG16, batch {BATCH})")
del _m, _d; tf.keras.backend.clear_session()

# %% 8. E2 — sibling detection with ImageNet VGG16 embeddings (no training)
if RUN_E2 and not (OUT / "embed" / "E2_embedding.json").exists():
    tf.keras.utils.set_random_seed(0)
    enc = tf.keras.Sequential([tf.keras.applications.VGG16(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
                               tf.keras.layers.GlobalAveragePooling2D()])
    F = enc.predict(make_ds(np.arange(len(work)), False), verbose=0).astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True); np.save(OUT / "embed" / "vgg16_gap_l2.npy", F)
    fam = work.family.to_numpy(); lab = work.label.to_numpy()
    sims_sib, sims_non = [], []; rng = np.random.default_rng(0); topk_hits = []; top1 = []; res = {}
    thr = [0.80, 0.85, 0.90, 0.95, 0.98]; tp = {t: 0 for t in thr}; fp = {t: 0 for t in thr}
    for c in CLASSES:
        ix = np.where(lab == c)[0]; S = F[ix] @ F[ix].T; same = fam[ix][:, None] == fam[ix][None, :]
        iu = np.triu_indices(len(ix), 1); s = S[iu]; m = same[iu]
        sims_sib.append(s[m]); sims_non.append(rng.choice(s[~m], size=min(200000, (~m).sum()), replace=False))
        for t in thr: tp[t] += int((s[m] >= t).sum()); fp[t] += int((s[~m] >= t).sum())
        np.fill_diagonal(S, -1); top = np.argsort(-S, axis=1)[:, :8]
        topk_hits.append((fam[ix][top] == fam[ix][:, None]).sum(1)); top1.append(fam[ix][top[:, 0]] == fam[ix])
    sib = np.concatenate(sims_sib); non = np.concatenate(sims_non); hits = np.concatenate(topk_hits)
    from sklearn.metrics import roc_auc_score
    total = len(sib)
    res = {"true_sibling_pairs": int(total), "auc_sibling_vs_same_class_nonsibling": float(roc_auc_score(
               np.r_[np.ones(len(sib)), np.zeros(len(non))], np.r_[sib, non])),
           "threshold": {t: {"sibling_links": tp[t], "recall": tp[t] / total, "nonsibling_links": fp[t],
                             "precision": tp[t] / max(1, tp[t] + fp[t])} for t in thr},
           "mean_siblings_in_top8": float(hits.mean()), "share_top1_is_sibling": float(np.concatenate(top1).mean()),
           "sibling_sim_quantiles": np.percentile(sib, [5, 25, 50, 75, 95]).round(4).tolist(),
           "nonsibling_sim_quantiles": np.percentile(non, [5, 25, 50, 75, 95]).round(4).tolist()}
    np.save(OUT / "embed" / "sim_sibling.npy", sib.astype(np.float16)); np.save(OUT / "embed" / "sim_nonsibling_sample.npy", non.astype(np.float16))
    (OUT / "embed" / "E2_embedding.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))

# %% 9. E3 — matched contamination study (frozen backbone, then fine-tuned)
def e3(tag, seeds, fine_tune, epochs, backbone="vgg16", probes=False):
    for seed in seeds:
        fold = stratified_group_folds(work.group, work.label, N_FOLDS, seed=100 + seed)
        for k in range(N_FOLDS):
            d = matched_design(work, fold, k, N_FOLDS, seed=1000 * seed + k)
            dname = OUT / "designs" / f"design_s{seed}_f{k}.csv"
            if not dname.exists():
                role = pd.Series("unused", index=work.index)
                role[d["base"]] = "base"; role[d["val"]] = "validation"; role[d["eval_original"]] = "eval_original"; role[d["eval_withheld"]] = "eval_withheld"
                role[np.setdiff1d(d["clean_train"], d["base"])] = "donor_bundle"; role[np.setdiff1d(d["exposed_train"], d["base"])] = "exposure_bundle"
                pd.DataFrame({"relative_path": work.relative_path, "role": role}).to_csv(dname, index=False)
                d["pairs"].to_csv(OUT / "designs" / f"pairs_s{seed}_f{k}.csv", index=False)
            ev = {"orig": d["eval_original"], "held": d["eval_withheld"], "val": d["val"]}
            if probes: ev.update(probe_sets(d["eval_original"], d["eval_withheld"]))
            pair = f"{tag}_s{seed}_f{k}"
            run_fit(f"{pair}_clean", d["clean_train"], d["val"], ev, fine_tune, seed * 100 + k, epochs, init_from=f"{pair}",
                    backbone=backbone, test_idx=d["eval_original"])
            run_fit(f"{pair}_exposed", d["exposed_train"], d["val"], ev, fine_tune, seed * 100 + k, epochs, init_from=f"{pair}",
                    backbone=backbone, test_idx=d["eval_original"], exposed_ok=True)
if RUN_E3:
    e3("E3frozen", E3_SEEDS, False, E3_EPOCHS_FROZEN)
if RUN_E3_FT:
    e3("E3ft", E3_FT_SEEDS, True, E3_EPOCHS_FT)

# %% 10. E4 — repeated protocol comparison (image-level vs photo-level, early stopping as in v1)
if RUN_E4:
    from sklearn.model_selection import train_test_split
    n = len(work); idx = np.arange(n)
    for r in range(E4_REPEATS):
        tr, te_ = train_test_split(idx, test_size=0.15, stratify=Y, random_state=r)
        tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=Y[tr], random_state=r)
        run_fit(f"E4image_r{r}", tr, va, {"test": te_}, False, 500 + r, E4_MAX_EPOCHS, early_stop=True)
        fold = stratified_group_folds(work.group, work.label, 20, seed=500 + r)
        te_g = idx[fold < 3]; va_g = idx[(fold >= 3) & (fold < 6)]; tr_g = idx[fold >= 6]
        run_fit(f"E4photo_r{r}", tr_g, va_g, {"test": te_g}, False, 500 + r, E4_MAX_EPOCHS, early_stop=True)

# %% 11. E5 — v1 seed-42 memberships re-run with the documented preprocessing
if RUN_E5:
    pos = {p: k for k, p in enumerate(work.relative_path)}
    for arm, url in V1_MANIFEST_URLS.items():
        m = pd.read_csv(url); rows = m.relative_path.map(pos).to_numpy()
        part = {s: rows[(m.split == s).to_numpy()] for s in ["train", "validation", "test"]}
        run_fit(f"E5v1_{arm}", part["train"], part["validation"], {"test": part["test"]}, False, 42, E4_MAX_EPOCHS, early_stop=True)

# %% 13. E2b — related-image detection with stronger detectors (no training)
if RUN_E2B and not (OUT / "embed" / "E2b_detectors.json").exists():
    import torch, torchvision.transforms.functional as TF
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lab = work.label.to_numpy(); fam = work.family.to_numpy(); grp = work.group.to_numpy()
    X = torch.from_numpy(IMGS[:n0]).permute(0, 3, 1, 2)                     # uint8 RGB, 224 x 224
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    def embed(fn, angle=0, bs=256):
        out = []
        for s_ in range(0, n0, bs):
            x = X[s_:s_ + bs].to(dev).float() / 255.0
            if angle: x = TF.rotate(x, angle, fill=0.0)
            with torch.no_grad(): out.append(torch.nn.functional.normalize(fn(x).float(), dim=1).cpu())
        return torch.cat(out)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).to(dev).eval()
    f_dino = lambda x: dino((x - MEAN.to(x.device)) / STD.to(x.device))
    ROTS = [-75, -60, -45, -30, -15, 15, 30, 45, 60, 75]
    E_d0 = embed(f_dino); E_drot = {a: embed(f_dino, a) for a in ROTS}
    from transformers import CLIPModel
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    CM = torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1); CS = torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1)
    f_clip = lambda x: clip.visual_projection(clip.vision_model(pixel_values=(x - CM.to(x.device)) / CS.to(x.device)).pooler_output)
    E_c = embed(f_clip)
    E_v = torch.from_numpy(np.load(OUT / "embed" / "vgg16_gap_l2.npy")).float()
    np.save(OUT / "embed" / "dinov2_vits14_l2.npy", E_d0.numpy().astype(np.float16))
    del dino, clip; torch.cuda.empty_cache()
    Hc = PHASH[work.phash_row.to_numpy()]
    def class_scores(ix, det):
        if det == "pHash (D4)":
            d = popcount(Hc[ix][:, None, :] ^ Hc[ix][:, 0][None, :, None]).min(-1); d = np.minimum(d, d.T)
            return -d.astype(np.float32)
        if det == "DINOv2 rotation-pooled":
            A = E_d0[ix].to(dev); S = A @ A.T
            for a in ROTS:
                R = E_drot[a][ix].to(dev); S = torch.maximum(S, R @ A.T)
            S = torch.maximum(S, S.T); return S.cpu().numpy()
        E = {"VGG16 (ImageNet)": E_v, "CLIP ViT-B/32": E_c, "DINOv2 ViT-S/14": E_d0}[det][ix].to(dev)
        return (E @ E.T).cpu().numpy()
    DETS = ["pHash (D4)", "VGG16 (ImageNet)", "CLIP ViT-B/32", "DINOv2 ViT-S/14", "DINOv2 rotation-pooled"]
    res, pr_rows, grp_rows = {}, [], []; top_cross = []
    for det in DETS:
        ys, ss, r1, r8 = [], [], [], []; edges = {}
        for c in CLASSES:
            ix = np.where(lab == c)[0]; S = class_scores(ix, det); same = fam[ix][:, None] == fam[ix][None, :]
            iu = np.triu_indices(len(ix), 1); ys.append(same[iu]); ss.append(S[iu])
            S2 = S.copy(); np.fill_diagonal(S2, -np.inf); top = np.argsort(-S2, axis=1)[:, :8]
            r1.append(same[np.arange(len(ix)), top[:, 0]]); r8.append(same[np.arange(len(ix))[:, None], top].sum(1) / 8)
            edges[c] = (ix, S, iu)
            if det == "DINOv2 rotation-pooled":
                cross = grp[ix][:, None] != grp[ix][None, :]; sc = np.where(cross, S, -np.inf)[iu]
                best = np.argsort(-sc)[:40]
                top_cross += [(float(sc[b]), int(ix[iu[0][b]]), int(ix[iu[1][b]])) for b in best]
        y = np.concatenate(ys); sc_ = np.concatenate(ss)
        ap = float(average_precision_score(y, sc_)); auc = float(roc_auc_score(y, sc_))
        p, r, t = precision_recall_curve(y, sc_)
        keep = np.unique(np.linspace(0, len(p) - 1, 400).astype(int))
        pr_rows += [{"detector": det, "recall": float(r[k_]), "precision": float(p[k_])} for k_ in keep]
        # group recovery at the thresholds that give 50%, 80% and 95% pair recall
        for target in (0.5, 0.8, 0.95):
            thr = np.quantile(sc_[y], 1 - target); complete = 0; comps = 0; pure = 0; nfam = 0
            for c, (ix, S, iu) in edges.items():
                m = S[iu] >= thr; G = coo_matrix((np.ones(m.sum()), (iu[0][m], iu[1][m])), shape=(len(ix), len(ix)))
                nc, cl = connected_components(G, directed=False)
                f_ = pd.DataFrame({"fam": fam[ix], "cl": cl})
                complete += int((f_.groupby("fam").cl.nunique() == 1).sum()); nfam += f_.fam.nunique()
                comps += nc; pure += int((f_.groupby("cl").fam.nunique() == 1).sum())
            grp_rows.append({"detector": det, "pair_recall": target, "families_in_one_component": complete / nfam,
                             "single_family_components": pure / comps, "components": comps})
        res[det] = {"average_precision": ap, "roc_auc": auc, "recall_at_1": float(np.concatenate(r1).mean()),
                    "recall_at_8": float(np.concatenate(r8).mean()), "positives": int(y.sum()), "pairs": int(len(y))}
        print(det, res[det])
    # ORB + RANSAC on a sample (cost grows with pairs): all detectors are also scored on this same sample
    rng = np.random.default_rng(0)
    orb = cv2.ORB_create(2000); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    def orb_score(i, j):
        a = cv2.cvtColor(IMGS[i], cv2.COLOR_RGB2GRAY); b = cv2.cvtColor(IMGS[j], cv2.COLOR_RGB2GRAY)
        ka, da = orb.detectAndCompute(a, None); kb, db = orb.detectAndCompute(b, None)
        if da is None or db is None or len(ka) < 4 or len(kb) < 4: return 0
        good = [m for m, n in (x for x in bf.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 4: return len(good)
        P = np.float32([ka[m.queryIdx].pt for m in good]); Q = np.float32([kb[m.trainIdx].pt for m in good])
        _, inl = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        return int(inl.sum()) if inl is not None else 0
    samp = []
    for c in CLASSES:
        ix = np.where(lab == c)[0]; fs = fam[ix]
        for _ in range(500):
            a = rng.choice(ix); sib = ix[(fs == fam[a]) & (ix != a)]; samp.append((a, rng.choice(sib), 1))
            b = rng.choice(ix[fs != fam[a]]); samp.append((a, b, 0))
    samp = pd.DataFrame(samp, columns=["i", "j", "sibling"])
    samp["ORB+RANSAC inliers"] = [orb_score(i, j) for i, j in zip(samp.i, samp.j)]
    for det in DETS:
        vals = []
        for c in CLASSES:
            ix = np.where(lab == c)[0]; pos = {r: k_ for k_, r in enumerate(ix)}; S = class_scores(ix, det)
            q = samp[lab[samp.i] == c]; vals.append(pd.Series([S[pos[i], pos[j]] for i, j in zip(q.i, q.j)], index=q.index))
        samp[det] = pd.concat(vals).sort_index()
    samp.to_csv(OUT / "embed" / "E2b_balanced_sample.csv", index=False)
    res["balanced_sample"] = {d: {"roc_auc": float(roc_auc_score(samp.sibling, samp[d])),
                                  "average_precision": float(average_precision_score(samp.sibling, samp[d]))}
                              for d in DETS + ["ORB+RANSAC inliers"]}
    res["balanced_sample"]["n_pairs"] = int(len(samp))
    pd.DataFrame(pr_rows).to_csv(OUT / "embed" / "E2b_pr_curves.csv", index=False)
    pd.DataFrame(grp_rows).to_csv(OUT / "embed" / "E2b_group_recovery.csv", index=False)
    tc = pd.DataFrame(sorted(top_cross, reverse=True)[:100], columns=["dinov2_rot_sim", "i", "j"])
    tc["file_a"] = work.relative_path.to_numpy()[tc.i]; tc["file_b"] = work.relative_path.to_numpy()[tc.j]
    tc.to_csv(OUT / "embed" / "E2b_top100_cross_group_pairs.csv", index=False)
    (OUT / "embed" / "E2b_detectors.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res["balanced_sample"], indent=1))

# %% 14. Visual-audit sheets for the author (private: kept in Drive, never archived or published)
if RUN_AUDIT_SHEETS and (OUT / "embed" / "E2b_top100_cross_group_pairs.csv").exists() and not (OUT / "visual_audit" / "pairs_01.png").exists():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    VA = OUT / "visual_audit"; rng = np.random.default_rng(7)
    fams = rng.choice(sorted(work.family.unique()), 30, replace=False)
    for sheet in range(3):
        fig, axs = plt.subplots(10, 9, figsize=(13.5, 16))
        for r_, f in enumerate(fams[sheet * 10:(sheet + 1) * 10]):
            rows_ = work.index[work.family == f].to_numpy()
            for c_, v in enumerate(VARIANTS):
                rr = rows_[work.variant.to_numpy()[rows_] == v]; ax = axs[r_, c_]; ax.axis("off")
                if len(rr): ax.imshow(IMGS[rr[0]])
                if r_ == 0: ax.set_title(v.replace("rotated_by_", "R"), fontsize=8)
            axs[r_, 0].text(-10, 112, f"F{sheet * 10 + r_ + 1:02d}", fontsize=9, ha="right", va="center")
        fig.tight_layout(); fig.savefig(VA / f"families_{sheet + 1:02d}.png", dpi=90); plt.close(fig)
    pd.DataFrame({"sheet_id": [f"F{k + 1:02d}" for k in range(30)], "family": fams, "all_nine_same_capture (y/n)": "",
                  "notes": ""}).to_csv(VA / "families_form.csv", index=False)
    tc = pd.read_csv(OUT / "embed" / "E2b_top100_cross_group_pairs.csv")
    for sheet in range(5):
        fig, axs = plt.subplots(5, 8, figsize=(16, 11))
        for k_ in range(20):
            p_ = sheet * 20 + k_; ax1, ax2 = axs[k_ // 4, (k_ % 4) * 2], axs[k_ // 4, (k_ % 4) * 2 + 1]
            ax1.imshow(IMGS[tc.i[p_]]); ax2.imshow(IMGS[tc.j[p_]]); ax1.axis("off"); ax2.axis("off")
            ax1.set_title(f"P{p_ + 1:03d}  sim {tc.dinov2_rot_sim[p_]:.3f}", fontsize=8, loc="left")
        fig.tight_layout(); fig.savefig(VA / f"pairs_{sheet + 1:02d}.png", dpi=90); plt.close(fig)
    tc.insert(0, "pair_id", [f"P{k + 1:03d}" for k in range(len(tc))])
    tc["verdict (a same image re-captured / b same fruit or scene / c different)"] = ""
    tc.to_csv(VA / "pairs_form.csv", index=False)
    print("visual-audit sheets written to", VA)

# %% 14b. E1b — residual near-duplicates across capture groups (originals; for the author's threshold audit; no training)
if not (OUT / "embed" / "E1b_residual_pairs.csv").exists():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    E = np.load(OUT / "embed" / "dinov2_vits14_l2.npy").astype(np.float32)
    o_rows = np.where(work.variant.to_numpy() == "original")[0]
    fam_o = work.family.to_numpy()[o_rows]
    vf_of = dict(zip(work.family[work.variant == "vertical_flip"], np.where(work.variant.to_numpy() == "vertical_flip")[0]))
    m_rows = np.array([vf_of[f] for f in fam_o])          # the stored mirror image of each capture
    lab_o = work.label.to_numpy()[o_rows]; grp_o = work.group.to_numpy()[o_rows]
    recs = []
    for c in CLASSES:
        ix = np.where(lab_o == c)[0]; O = E[o_rows[ix]]; Mi = E[m_rows[ix]]
        S = np.maximum.reduce([O @ O.T, O @ Mi.T, Mi @ O.T])   # direct or mirrored match
        iu = np.triu_indices(len(ix), 1); cross = grp_o[ix][iu[0]] != grp_o[ix][iu[1]]; sv = S[iu]
        k_ = cross & (sv >= 0.85)
        recs += [(c, fam_o[ix][a], fam_o[ix][b], grp_o[ix][a], grp_o[ix][b], float(v), int(o_rows[ix][a]), int(o_rows[ix][b]))
                 for a, b, v in zip(iu[0][k_], iu[1][k_], sv[k_])]
    R = pd.DataFrame(recs, columns=["label", "family_a", "family_b", "group_a", "group_b", "dinov2_sim", "row_a", "row_b"]).sort_values("dinov2_sim", ascending=False)
    R.to_csv(OUT / "embed" / "E1b_residual_pairs.csv", index=False)
    print("cross-group original pairs by DINOv2 similarity:", {t: int((R.dinov2_sim >= t).sum()) for t in (0.99, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85)})
    bands = [(0.98, 1.01), (0.96, 0.98), (0.94, 0.96), (0.92, 0.94), (0.90, 0.92), (0.88, 0.90), (0.85, 0.88)]
    rng = np.random.default_rng(11); form = []
    for b_, (lo, hi) in enumerate(bands):
        q = R[(R.dinov2_sim >= lo) & (R.dinov2_sim < hi)]
        q = q.iloc[rng.choice(len(q), min(20, len(q)), replace=False)] if len(q) else q
        if not len(q): continue
        fig, axs = plt.subplots(5, 8, figsize=(16, 11))
        for a_ in axs.flat: a_.axis("off")
        for k2, (_, r_) in enumerate(q.iterrows()):
            pid = f"B{b_ + 1}-{k2 + 1:02d}"; ax1, ax2 = axs[k2 // 4, (k2 % 4) * 2], axs[k2 // 4, (k2 % 4) * 2 + 1]
            ax1.imshow(IMGS[r_.row_a]); ax2.imshow(IMGS[r_.row_b]); ax1.set_title(f"{pid}  sim {r_.dinov2_sim:.3f}", fontsize=8, loc="left")
            form.append({"pair_id": pid, "band": f"{lo:.2f}-{min(hi, 1):.2f}", "dinov2_sim": round(r_.dinov2_sim, 4),
                         "file_a": work.relative_path.iat[r_.row_a], "file_b": work.relative_path.iat[r_.row_b],
                         "verdict (a same image re-captured / b same fruit or scene / c different)": ""})
        fig.suptitle(f"Band {b_ + 1}: DINOv2 similarity {lo:.2f}-{min(hi, 1):.2f} (original captures, different capture groups)")
        fig.tight_layout(); fig.savefig(OUT / "visual_audit" / f"bands_{b_ + 1}.png", dpi=90); plt.close(fig)
    pd.DataFrame(form).to_csv(OUT / "visual_audit" / "bands_form.csv", index=False)
    print("band sheets written:", len(form), "pairs")

# %% 15. Seed 3 of the matched study (frozen and fine-tuned VGG16), with the E9 and E10 probes
if RUN_SEED3:
    e3("E3frozen", [3], False, E3_EPOCHS_FROZEN, probes=True)
    e3("E3ft", [3], True, E3_EPOCHS_FT, probes=True)

# %% 16. E6 — exposure levels k = 1 and k = 4 (same splits, donors, initial weights and seeds as the matched pairs)
def design_x(seed, k, donor_redraw=0):
    fold = stratified_group_folds(work.group, work.label, N_FOLDS, seed=100 + seed)
    dsd = None if donor_redraw == 0 else 9000 + 1000 * donor_redraw + 100 * seed + k
    dx = matched_design_x(work, fold, k, N_FOLDS, seed=1000 * seed + k, donor_seed=dsd)
    if donor_redraw == 0:   # must equal the design file of the matched study
        sub = pd.read_csv(OUT / "designs" / f"design_s{seed}_f{k}.csv"); role = sub.role.to_numpy()
        assert set(np.where(np.isin(role, ["base", "donor_bundle"]))[0]) == set(dx["clean_train"])
        assert set(np.where(np.isin(role, ["base", "exposure_bundle"]))[0]) == set(dx["exposed_train"])
    return dx
if RUN_E6:
    for seed in E6_SEEDS:
        for conf, ft, ep in (("frozen", False, E3_EPOCHS_FROZEN), ("ft", True, E3_EPOCHS_FT)):
            for k in range(N_FOLDS):
                dx = design_x(seed, k)
                ev = {"orig": dx["eval_original"], "held": dx["eval_withheld"], "val": dx["val"]}
                ev.update(probe_sets(dx["eval_original"], dx["eval_withheld"]))
                for dose in E6_DOSES:
                    tr = dose_train(dx, work, dose, order_seed=7000 + 100 * seed + k)
                    run_fit(f"E6{conf}_k{dose}_s{seed}_f{k}", tr, dx["val"], ev, ft, seed * 100 + k, ep,
                            init_from=f"E3{conf}_s{seed}_f{k}", require_init=True, test_idx=dx["eval_original"], exposed_ok=True)

# %% 17. E3b — the matched study with ResNet-50 (frozen and fine-tuned)
if RUN_E3B:
    e3("E3bR50frozen", E3B_SEEDS, False, E3_EPOCHS_FROZEN, backbone="resnet50", probes=True)
    e3("E3bR50ft", E3B_SEEDS, True, E3_EPOCHS_FT, backbone="resnet50", probes=True)

# %% 18. E8 — originals only (one capture per pool family) with online augmentation and the same number of updates
if RUN_E8:
    for seed in E8_SEEDS:
        for conf, ft, ep in (("frozen", False, E3_EPOCHS_FROZEN), ("ft", True, E3_EPOCHS_FT)):
            for k in range(N_FOLDS):
                dx = design_x(seed, k)
                tr = originals_only_train(dx, work)
                epochs = int(round(ep * math.ceil(len(dx["clean_train"]) / BATCH) / math.ceil(len(tr) / BATCH)))
                ev = {"orig": dx["eval_original"], "held": dx["eval_withheld"], "val": dx["val"]}
                ev.update(probe_sets(dx["eval_original"], dx["eval_withheld"]))
                run_fit(f"E8{conf}_origonly_s{seed}_f{k}", tr, dx["val"], ev, ft, seed * 100 + k, epochs,
                        init_from=f"E3{conf}_s{seed}_f{k}", require_init=True, validation_freq=10, test_idx=dx["eval_original"])

# %% 19. E7 — donor sensitivity: two further donor draws per split (frozen VGG16; unexposed and exposed arms)
if RUN_E7:
    for r in E7_REDRAWS:
        for k in range(N_FOLDS):
            dx = design_x(E7_SEED, k, donor_redraw=r)
            ev = {"orig": dx["eval_original"], "held": dx["eval_withheld"], "val": dx["val"]}
            ev.update(probe_sets(dx["eval_original"], dx["eval_withheld"]))
            for arm, tr in (("clean", dx["clean_train"]), ("exposed", dx["exposed_train"])):
                run_fit(f"E7donor{r}_s{E7_SEED}_f{k}_{arm}", tr, dx["val"], ev, False, E7_SEED * 100 + k, E3_EPOCHS_FROZEN,
                        init_from=f"E3frozen_s{E7_SEED}_f{k}", require_init=True, test_idx=dx["eval_original"], exposed_ok=(arm == "exposed"))

# %% 20. E4x — image-level vs capture-group protocol with the external test, VGG16 and ResNet-50
if RUN_E4X:
    from sklearn.model_selection import train_test_split
    idx = np.arange(n0); yv = Y[:n0]
    for bb in ("vgg16", "resnet50"):
        for r in range(E4_REPEATS):
            tr, te_ = train_test_split(idx, test_size=0.15, stratify=yv, random_state=r)
            tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=yv[tr], random_state=r)
            ev = {"test": te_}; ev.update({"ext": EXT_IDX} if len(EXT_IDX) else {})
            run_fit(f"E4X{bb}_image_r{r}", tr, va, ev, False, 500 + r, E4_MAX_EPOCHS, early_stop=True, backbone=bb)
            fold = stratified_group_folds(work.group, work.label, 20, seed=500 + r)
            te_g = idx[fold < 3]; va_g = idx[(fold >= 3) & (fold < 6)]; tr_g = idx[fold >= 6]
            ev = {"test": te_g}; ev.update({"ext": EXT_IDX} if len(EXT_IDX) else {})
            run_fit(f"E4X{bb}_group_r{r}", tr_g, va_g, ev, False, 500 + r, E4_MAX_EPOCHS, early_stop=True, backbone=bb,
                    test_idx=te_g)

# %% 21. Hashes of the saved initial-weight files
rows = [{"file": p.name, "sha256": sha256_file(p)} for p in sorted((OUT / "runs").glob("*.init_gpuaug.weights.h5"))]
pd.DataFrame(rows).to_csv(OUT / "runs" / "init_weight_hashes.csv", index=False); print(len(rows), "initial-weight files hashed")

# %% 12. Environment record and archive
env = {"finished_utc": utc(), "platform": platform.platform(), "python": sys.version.split()[0], "tensorflow": tf.__version__,
       "keras": getattr(tf.keras, "__version__", "bundled"), "numpy": np.__version__, "pandas": pd.__version__,
       "gpu": [tf.config.experimental.get_device_details(g) for g in tf.config.list_physical_devices("GPU")],
       "preprocess": PREPROCESS, "mixed_precision": MIXED_PRECISION, "config": {k: globals()[k] for k in [
           "N_FOLDS", "E3_SEEDS", "E3_FT_SEEDS", "E3_EPOCHS_FROZEN", "E3_EPOCHS_FT", "LR_FROZEN", "LR_FT", "E4_REPEATS", "E4_MAX_EPOCHS", "E4_PATIENCE", "BATCH"]}}
import sklearn; env["scikit_learn"] = sklearn.__version__
(OUT / "environment_v2_run6.json").write_text(json.dumps(env, indent=2, default=str))
(OUT / "requirements_lock_v2_run6.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
zpath = Path("/content/fruit_v2_results.zip") if IN_COLAB else Path("fruit_v2_results.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        rel = p.relative_to(OUT).parts
        if rel[0] in ("visual_audit", "external"):      # private audit sheets and third-party images are never archived
            continue
        if p.is_file() and not p.name.endswith((".h5", ".npy")) or p.name in {"sim_sibling.npy", "sim_nonsibling_sample.npy"}:
            z.write(p, p.relative_to(OUT))
print("archive:", zpath, round(zpath.stat().st_size / 1e6, 1), "MB")
if IN_COLAB:
    from google.colab import files; files.download(str(zpath))
