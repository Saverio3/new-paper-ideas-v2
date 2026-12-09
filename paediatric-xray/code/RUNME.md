# How to run the paediatric X-ray pilot v2

The pilot can't run in Claude's sandbox (no GPU, and the image datasets are behind
Kaggle/PhysioNet logins the sandbox can't reach). Run it on **Google Colab** or a
**Kaggle notebook** (both give a free GPU) or your own machine with a GPU.

Two experiments:
- **A (easy, no credentialing):** replicate the result within the Kermany dataset. Needs only a Kaggle API key.
- **B (the paper result):** external validation on VinDr-PCXR. Needs a PhysioNet credentialed account.

---

## 0. Install
```bash
pip install torch torchvision torchxrayvision scikit-learn pydicom pillow numpy pandas
```

## 1. Kermany paediatric pneumonia set (for Experiment A) — Kaggle
1. Make a free account at https://www.kaggle.com
2. Click your avatar → **Settings** → scroll to **API** → **Create New API Token**. A `kaggle.json` downloads.
3. Put it where the Kaggle CLI looks:
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   pip install kaggle
   ```
4. Download + unzip (≈1.2 GB):
   ```bash
   kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
   unzip -q chest-xray-pneumonia.zip -d kermany
   ```
   You now have `kermany/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`.
5. Run Experiment A:
   ```bash
   python xray_pilot_v2.py --kermany kermany/chest_xray
   ```

## 2. VinDr-PCXR (for Experiment B) — PhysioNet (credentialed)
This is the independent paediatric set that makes it a real paper. It's free but gated:
1. Register at https://physionet.org
2. **Complete CITI training**: on your PhysioNet account → "Credentialing" → follow the link to CITI, take the course **"Data or Specimens Only Research"**, then upload the completion report to PhysioNet. (This is the step that takes a day or two to be approved.)
3. Open the dataset page: **VinDr-PCXR** (search PhysioNet) → read and **sign the Data Use Agreement** on that page.
4. Once approved, download (replace USER):
   ```bash
   wget -r -N -c -np --user YOUR_PHYSIONET_USER --ask-password \
     https://physionet.org/files/vindr-pcxr/1.0.0/
   ```
   You'll get `train/` and `test/` DICOM folders plus `image_labels_train.csv` / `image_labels_test.csv`.
5. Run the full thing (A + B):
   ```bash
   python xray_pilot_v2.py --kermany kermany/chest_xray \
     --vindr physionet.org/files/vindr-pcxr/1.0.0
   ```

## 3. What you get
`results/imaging/KIDS_v2.md` with, for each N-shot level:
- ImageNet vs adult-CXR test AUC, each with a bootstrap 95% CI
- the gap and a bootstrap p-value (is the adult model really better?)
- **Experiment B**: the same, but trained on one dataset and tested on the *other* — cross-hospital generalisation, which is the headline a reviewer looks for.

## Notes / honesty
- Frozen features + logistic head is deliberate: it's the fair, low-data-honest setup and runs in minutes. A fine-tuning variant could be added later but usually overfits at N=5–50.
- If the adult-model advantage **holds across datasets** in Experiment B, that's a genuinely publishable finding (with a paediatric-radiologist co-author). If it shrinks to near zero cross-dataset, that's an honest negative worth knowing before you invest more.
- VinDr labels: we map `Pneumonia==1` → positive, `No finding==1` → normal. You can swap in other findings (Bronchitis, etc.) by editing `load_vindr`.
