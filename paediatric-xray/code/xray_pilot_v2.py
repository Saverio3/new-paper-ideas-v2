"""
Paediatric chest-X-ray low-data transfer — pilot v2 (paper-grade).

Hypothesis: when you have very few labelled CHILD chest X-rays, features from a
model pretrained on ADULT chest X-rays (TorchXRayVision, ~800k images) beat a
generic ImageNet backbone — and the advantage holds ACROSS datasets (external
validation), which is what v1 was missing.

What v2 adds over v1 (kids.py):
  1. External validation — train on one paediatric dataset, test on a DIFFERENT
     one (Kermany <-> VinDr-PCXR), both directions. This is the result a journal
     wants: generalisation across hospitals/populations, not same-distribution.
  2. Bootstrap 95% CIs on every AUC (2000 resamples of the test set).
  3. A paired significance test on the adult-vs-ImageNet gap (bootstrap p-value),
     so "the adult model is better" is backed by stats, not eyeballing.
  4. Clean dataset loaders: Kermany (jpeg folders) and VinDr-PCXR (DICOM + CSV).

Backbones (features frozen, logistic-regression head — fast, low-data-honest):
  - adult : torchxrayvision densenet121-res224-all  -> 1024-d features2
  - imagenet : torchvision resnet50 IMAGENET1K_V2    -> 2048-d
  - adult zero-shot: the adult model's own 'Pneumonia' sigmoid (no child training)

USAGE
  # Experiment A — replicate within Kermany (no credentialing needed):
  python xray_pilot_v2.py --kermany /path/to/chest_xray

  # Experiment B — external validation (needs VinDr-PCXR via PhysioNet):
  python xray_pilot_v2.py --kermany /path/to/chest_xray --vindr /path/to/vindr-pcxr

See RUNME.md for how to get each dataset and run on a free GPU.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torchvision
import torchxrayvision as xrv
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

torch.set_num_threads(os.cpu_count() or 4)
RNG = np.random.default_rng(0)
SHOTS = (5, 10, 25, 50, 100, 250, None)   # None = use all
DRAWS = 20                                 # random low-data draws per N
BOOT = 2000                                # bootstrap resamples for CIs


# ----------------------------- data loaders ------------------------------------
def load_kermany(root):
    """Kermany 2018: root/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg -> (paths, y)."""
    def split(s):
        out = []
        for lab, y in (("NORMAL", 0), ("PNEUMONIA", 1)):
            out += [(f, y) for f in sorted(glob.glob(f"{root}/**/{s}/{lab}/*.jpe*g", recursive=True))]
        return out
    tr = split("train") + split("val")
    te = split("test")
    return tr, te


def load_vindr(root, max_normal=1500):
    """VinDr-PCXR: DICOM images + image_labels_{train,test}.csv.
    Binary task: PNEUMONIA = Pneumonia==1 ; NORMAL = 'No finding'==1.
    Returns (train_items, test_items) as (dicom_path, y).
    """
    import pydicom  # noqa: F401  (import check; actual read in read_dicom)

    def one(split_csv, img_dir):
        df = pd.read_csv(os.path.join(root, split_csv))
        # column names vary slightly across releases; find them case-insensitively
        cols = {c.lower(): c for c in df.columns}
        idc = cols.get("image_id") or cols.get("sop_instance_uid") or list(df.columns)[0]
        pne = cols.get("pneumonia")
        nof = cols.get("no finding") or cols.get("no_finding")
        if pne is None or nof is None:
            raise SystemExit(f"Could not find Pneumonia / No finding columns in {split_csv}: {list(df.columns)}")
        items = []
        for _, r in df.iterrows():
            if int(r[pne]) == 1:
                y = 1
            elif int(r[nof]) == 1:
                y = 0
            else:
                continue
            p = os.path.join(root, img_dir, f"{r[idc]}.dicom")
            if not os.path.exists(p):
                p = os.path.join(root, img_dir, f"{r[idc]}.dcm")
            if os.path.exists(p):
                items.append((p, y))
        # cap the (large) normal class so it doesn't swamp the test AUC base rate
        neg = [it for it in items if it[1] == 0]
        pos = [it for it in items if it[1] == 1]
        if len(neg) > max_normal:
            neg = [neg[i] for i in RNG.choice(len(neg), max_normal, replace=False)]
        return pos + neg

    tr = one("image_labels_train.csv", "train")
    te = one("image_labels_test.csv", "test")
    return tr, te


def read_image(path):
    """Return a float32 HxW grayscale array in [0,255]. Handles jpeg/png and DICOM."""
    if path.lower().endswith((".dicom", ".dcm")):
        import pydicom
        d = pydicom.dcmread(path)
        a = d.pixel_array.astype(np.float32)
        if getattr(d, "PhotometricInterpretation", "") == "MONOCHROME1":
            a = a.max() - a                       # invert so bone is bright
        a = (a - a.min()) / (a.ptp() + 1e-6) * 255.0
        im = Image.fromarray(a.astype(np.uint8)).convert("L").resize((224, 224))
    else:
        im = Image.open(path).convert("L").resize((224, 224))
    return np.asarray(im, dtype=np.float32)


# ----------------------------- feature extraction ------------------------------
_adult = None
_inet = None
_norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def _models():
    global _adult, _inet
    if _adult is None:
        _adult = xrv.models.DenseNet(weights="densenet121-res224-all").eval()
        _inet = torchvision.models.resnet50(weights="IMAGENET1K_V2").eval()
        _inet.fc = torch.nn.Identity()
    return _adult, _inet


def embed(items, batch=32):
    """-> (adult_feats Nx1024, imagenet_feats Nx2048, adult_pneumonia_zeroshot N)."""
    adult, inet = _models()
    pn = adult.pathologies.index("Pneumonia")
    A, I, Z = [], [], []
    with torch.no_grad():
        for k in range(0, len(items), batch):
            xa, xi = [], []
            for f, _ in items[k:k + batch]:
                g = read_image(f)
                xa.append(xrv.datasets.normalize(g, 255)[None])
                xi.append(_norm(torch.tensor(g / 255).repeat(3, 1, 1)))
            xa = torch.tensor(np.stack(xa)); xi = torch.stack(xi).float()
            fa = adult.features2(xa)
            A.append(fa.numpy())
            Z.append(torch.sigmoid(adult.classifier(fa))[:, pn].numpy())
            I.append(inet(xi).numpy())
            if k % 640 == 0:
                print(f"  embedded {k}/{len(items)}", flush=True)
    return np.vstack(A), np.vstack(I), np.concatenate(Z)


# ----------------------------- stats -------------------------------------------
def auc_ci(y, p, n=BOOT):
    y = np.asarray(y); p = np.asarray(p)
    base = roc_auc_score(y, p)
    bs = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = RNG.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        bs.append(roc_auc_score(y[s], p[s]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return base, lo, hi


def paired_gap_p(y, p_adult, p_inet, n=BOOT):
    """Bootstrap paired test: is adult AUC > imagenet AUC on the SAME test set?
    Returns (mean gap, one-sided p that gap<=0)."""
    y = np.asarray(y)
    diffs = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = RNG.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        diffs.append(roc_auc_score(y[s], p_adult[s]) - roc_auc_score(y[s], p_inet[s]))
    diffs = np.array(diffs)
    return diffs.mean(), float((diffs <= 0).mean())


# ----------------------------- experiments -------------------------------------
def fit_eval(Xtr, ytr, Xte):
    m = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def shot_curve(train, test, title):
    """N-shot curve: adult vs imagenet, trained on `train`, tested on `test`."""
    print(f"\n[{title}] embedding train={len(train)} test={len(test)}", flush=True)
    Atr, Itr, _ = embed(train)
    Ate, Ite, Zte = embed(test)
    ytr = np.array([y for _, y in train]); yte = np.array([y for _, y in test])
    rows = [f"### {title}",
            f"Train pool {len(train):,}, test {len(test):,}. Test AUC (bootstrap 95% CI). "
            "Gap = adult − imagenet; p = one-sided bootstrap prob the gap ≤ 0.", "",
            f"Adult model zero-shot (no child training): **{roc_auc_score(yte, Zte):.3f}**", "",
            "| N/class | ImageNet | Adult CXR | Gap | p |", "|---|---|---|---|---|"]
    for n in SHOTS:
        pa_all, pi_all = [], []
        for d in range(DRAWS if n else 1):
            if n:
                idx = np.concatenate([RNG.choice(np.where(ytr == c)[0], min(n, (ytr == c).sum()),
                                                 replace=False) for c in (0, 1)])
            else:
                idx = np.arange(len(ytr))
            pa_all.append(fit_eval(Atr[idx], ytr[idx], Ate))
            pi_all.append(fit_eval(Itr[idx], ytr[idx], Ite))
        pa = np.mean(pa_all, axis=0); pi = np.mean(pi_all, axis=0)   # avg prediction over draws
        (aa, alo, ahi) = auc_ci(yte, pa); (ia, ilo, ihi) = auc_ci(yte, pi)
        gap, p = paired_gap_p(yte, pa, pi)
        label = n if n else f"all ({len(train)})"
        rows.append(f"| {label} | {ia:.3f} ({ilo:.2f}–{ihi:.2f}) | {aa:.3f} ({alo:.2f}–{ahi:.2f}) "
                    f"| {gap:+.3f} | {p:.3f} |")
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kermany", help="root folder with train/val/test/{NORMAL,PNEUMONIA}")
    ap.add_argument("--vindr", help="VinDr-PCXR root (DICOMs + image_labels_*.csv)")
    ap.add_argument("--out", default="results/imaging/KIDS_v2.md")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    report = ["# Paediatric low-data CXR transfer — v2 (with external validation)\n"]

    k_tr = k_te = v_tr = v_te = None
    if a.kermany:
        k_tr, k_te = load_kermany(a.kermany)
    if a.vindr:
        v_tr, v_te = load_vindr(a.vindr)

    # A) within-dataset (replication)
    if k_tr:
        report.append("## Experiment A — within Kermany (replication)\n")
        report.append(shot_curve(k_tr, k_te, "Kermany → Kermany"))
    if v_tr:
        report.append(shot_curve(v_tr, v_te, "VinDr → VinDr"))

    # B) cross-dataset (external validation — the paper result)
    if k_tr and v_tr:
        report.append("\n## Experiment B — EXTERNAL validation (cross-dataset)\n")
        report.append(shot_curve(k_tr, v_te, "Train Kermany → Test VinDr"))
        report.append(shot_curve(v_tr, k_te, "Train VinDr → Test Kermany"))

    open(a.out, "w").write("\n".join(report))
    print("\n".join(report))
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
