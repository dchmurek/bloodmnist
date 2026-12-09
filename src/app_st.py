"""Streamlit app: blood cell classification (BloodMNIST), ONNX Runtime + Grad-CAM + pandas analysis.
Run from the project root: python -m streamlit run src/app_st.py   (or run.bat / run.sh)"""
import io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import core
from core import CLASSES, UNSURE as DEFAULT_UNSURE, EXT

ROOT = os.path.abspath(os.path.join(core.SRC, ".."))
SAMPLES = os.path.join(ROOT, "sample_images")
OUT = os.path.join(ROOT, "outputs")

st.set_page_config(page_title="BloodMNIST - blood cell classifier", page_icon="🩸", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1350px;}
.hero {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1rem;
       background: linear-gradient(120deg, #4c0519 0%, #9f1239 55%, #be123c 100%); color: #fff;}
.hero h1 {margin: 0; font-size: 1.7rem; color: #fff;}
.hero p {margin: .25rem 0 0; opacity: .92; font-size: .95rem;}
.chip {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.ok {background: rgba(34,197,94,.20); color: #4ade80;}
.warn {background: rgba(245,158,11,.22); color: #fbbf24;}
.bad {background: rgba(239,68,68,.22); color: #f87171;}
.none {background: rgba(148,163,184,.22); color: #cbd5e1;}
.verdict {font-size: 1.35rem; font-weight: 700; margin: .2rem 0 .4rem;}
</style>
<div class="hero"><h1>🩸 Blood cell classification</h1>
<p>ResNet-18 trained from scratch on BloodMNIST (8 classes, 224×224 images) · ONNX Runtime inference · Grad-CAM explanations</p></div>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=5000)
def predict_bytes(data: bytes):
    return core.predict(Image.open(io.BytesIO(data)).convert("RGB")).tolist()


@st.cache_data(show_spinner=False, max_entries=300)
def cam_overlay(data: bytes, cls: int):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return core.overlay(img, core.gradcam(img, cls))


def status_of(true, pred, conf, thr):
    if true and true != pred:
        return ("ERROR, uncertain", "bad") if conf < thr else ("ERROR, confident", "bad")
    if conf < thr:
        return ("OK, uncertain" if true else "uncertain", "warn")
    return ("OK", "ok") if true else ("-", "none")


def chip(text, kind):
    return f'<span class="chip {kind}">{text}</span>'


def color_status(v):
    if "ERROR" in v:
        return "background-color: rgba(239,68,68,.28); font-weight: 600"
    if "uncertain" in v:
        return "background-color: rgba(245,158,11,.28)"
    return "background-color: rgba(34,197,94,.20)" if v == "OK" else ""


@st.cache_data(show_spinner=False)
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Input")
    source = st.radio("Image source", ["Sample images", "Upload your own"], label_visibility="collapsed")
    items = []  # (name, bytes)
    if source == "Sample images":
        folders = sorted(d for d in os.listdir(SAMPLES) if os.path.isdir(os.path.join(SAMPLES, d))) if os.path.isdir(SAMPLES) else []
        if not folders:
            st.warning("The sample_images folder is missing. Run: python src/make_samples.py")
        else:
            default = folders.index("_mixed") if "_mixed" in folders else 0
            folder = st.selectbox("Folder", folders, index=default,
                                  format_func=lambda f: {"_mixed": "_mixed (random test images, all classes)",
                                                         "_hard": "_hard (model errors)"}.get(f, f))
            files = sorted(f for f in os.listdir(os.path.join(SAMPLES, folder)) if f.lower().endswith(EXT))
            limit = st.slider("Number of images to load", 1, len(files), min(200, len(files)))
            for f in files[:limit]:
                with open(os.path.join(SAMPLES, folder, f), "rb") as fh:
                    items.append((f, fh.read()))
            st.caption(f"The folder contains {len(files)} images.")
    else:
        ups = st.file_uploader("Upload images (PNG/JPG)", type=[e.strip(".") for e in EXT], accept_multiple_files=True)
        items = [(u.name, u.getvalue()) for u in ups or []]
        st.caption("A file name starting with a class name (e.g. `monocyte_1.png`) enables accuracy statistics.")
    st.divider()
    thr = st.slider("Uncertainty threshold", 0.30, 0.95, float(DEFAULT_UNSURE), 0.05,
                    help="Predictions with confidence below this threshold are flagged as uncertain.")
    want_cam = st.toggle("Show Grad-CAM", value=True, help="Heatmap of the regions that influenced the model's decision most.")
    st.divider()
    st.caption("Educational tool - not for medical diagnosis.")

tab_cls, tab_an, tab_model = st.tabs(["🔬 Classification", "📈 Result analysis", "📊 Model & training"])

# ---------------------------------------------------------------- predictions -> DataFrame
rows, errors = [], []
if items:
    prog = st.progress(0.0, text="Processing images...") if len(items) > 20 else None
    for n, (name, data) in enumerate(items):
        try:
            p = np.array(predict_bytes(data))
        except Exception as e:  # corrupted file / not an image
            errors.append(f"{name}: {e}")
            continue
        k = int(p.argmax())
        t = core.true_label(name)
        s, kind = status_of(t, CLASSES[k], float(p[k]), thr)
        rows.append(dict(File=name, Label=t, Prediction=CLASSES[k], Confidence=float(p[k]) * 100, Status=s,
                         kind=kind, k=k, **{c: float(x) for c, x in zip(CLASSES, p)}))
        if prog and n % 10 == 0:
            prog.progress((n + 1) / len(items), text=f"Processing images... {n + 1}/{len(items)}")
    if prog:
        prog.empty()
df = pd.DataFrame(rows)
data_by_name = dict(items)
lab = df[df["Label"].notna()] if len(df) else df

# ---------------------------------------------------------------- classification tab
with tab_cls:
    if not items:
        st.info("Pick a sample folder or upload your own images in the sidebar.")
    elif df.empty:
        st.error("None of the files is a valid image.")
    else:
        if errors:
            with st.expander(f"⚠️ Skipped {len(errors)} files (not valid images)"):
                st.write("\n".join(f"- {e}" for e in errors[:20]))
        hit = lambda d: (d["Label"] == d["Prediction"]).mean() * 100 if len(d) else None
        sure, uns = lab[lab["Confidence"] >= thr * 100], lab[lab["Confidence"] < thr * 100]
        c = st.columns(4)
        c[0].metric("Images", len(df))
        if len(lab):
            c[1].metric("Accuracy", f"{hit(lab):.1f}%", help=f"Computed for {len(lab)} images with a label in the file/folder name.")
            c[2].metric(f"Confident (≥ {thr:.0%})", f"{len(sure)}", f"{hit(sure):.1f}% correct" if len(sure) else None)
            c[3].metric("Uncertain", f"{len(uns)}", f"{hit(uns):.1f}% correct" if len(uns) else None, delta_color="off")
        else:
            c[1].metric("With label", 0, help="No labels in file names - accuracy is not computed.")
            c[2].metric("Uncertain", int((df["Confidence"] < thr * 100).sum()))

        flt = st.segmented_control("Show", ["All", "Errors", "Uncertain", "Correct & confident"], default="All")
        if flt == "Errors":
            view = df[df["kind"] == "bad"]
        elif flt == "Uncertain":
            view = df[df["Confidence"] < thr * 100]
        elif flt == "Correct & confident":
            view = df[df["kind"].isin(["ok", "none"]) & (df["Confidence"] >= thr * 100)]
        else:
            view = df
        order = {"bad": 0, "warn": 1, "ok": 2, "none": 3}
        view = view.assign(_o=view["kind"].map(order)).sort_values(["_o", "Confidence"]).drop(columns="_o").reset_index(drop=True)

        left, right = st.columns([6, 5], gap="large")
        with left:
            st.markdown(f"**Results** ({len(view)} of {len(df)}) - click a row for details")
            show = view[["File", "Label", "Prediction", "Confidence", "Status"]].fillna({"Label": "-"})
            ev = st.dataframe(show.style.map(color_status, subset=["Status"]), hide_index=True, height=470, width="stretch",
                              on_select="rerun", selection_mode="single-row", key="tbl",
                              column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%.1f%%")})
            st.download_button("⬇️ Download all results (CSV)",
                               df.drop(columns=["kind", "k"]).to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")
        with right:
            if view.empty:
                st.info("No images match this filter.")
            else:
                sel = ev.selection.rows[0] if ev.selection.rows else 0
                r = view.iloc[min(sel, len(view) - 1)]
                data = data_by_name[r["File"]]
                ic = st.columns(2 if want_cam else 1)
                ic[0].image(Image.open(io.BytesIO(data)).convert("RGB").resize((224, 224)), caption=r["File"], width="stretch")
                if want_cam:
                    try:
                        ic[1].image(cam_overlay(data, int(r["k"])), caption=f"Grad-CAM (class: {r['Prediction']})", width="stretch")
                    except Exception as e:
                        ic[1].warning(f"Grad-CAM unavailable (needs torch and the .pt checkpoint): {e}")
                st.markdown(f'<div class="verdict">{r["Prediction"]} · {r["Confidence"]:.1f}% &nbsp;{chip(r["Status"], r["kind"])}</div>',
                            unsafe_allow_html=True)
                if pd.notna(r["Label"]):
                    st.caption(f"Label from file/folder name: **{r['Label']}**")
                st.bar_chart(pd.DataFrame({"Probability": [r[c] for c in CLASSES]}, index=CLASSES), horizontal=True,
                             color="#f43f5e", height=300)

# ---------------------------------------------------------------- analysis tab (pandas)
with tab_an:
    if len(lab) < 2:
        st.info("The analysis needs images with a label in the name (e.g. the `_mixed` folder or a class folder).")
    else:
        st.subheader(f"Analysis of {len(lab)} labelled images")
        cm = pd.crosstab(lab["Label"], lab["Prediction"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        tp, rs, cs = np.diag(cm.values), cm.sum(1).values, cm.sum(0).values
        per = pd.DataFrame({"Precision": np.divide(tp, cs, out=np.zeros(8), where=cs > 0),
                            "Recall": np.divide(tp, rs, out=np.zeros(8), where=rs > 0), "Support": rs}, index=CLASSES)
        per["F1"] = 2 * per.Precision * per.Recall / (per.Precision + per.Recall).replace(0, np.nan)
        a1, a2 = st.columns(2, gap="large")
        with a1:
            st.markdown("**Confusion matrix** (rows: label, columns: prediction)")
            mx = max(int(cm.values.max()), 1)
            st.dataframe(cm.style.apply(lambda d: pd.DataFrame(
                [[f"background-color: rgba(34,197,94,{0.1 + 0.6 * d.iat[i, j] / mx})" if i == j and d.iat[i, j]
                  else f"background-color: rgba(239,68,68,{min(0.35 + 0.15 * d.iat[i, j], 0.9)})" if d.iat[i, j] else ""
                  for j in range(8)] for i in range(8)], index=d.index, columns=d.columns), axis=None), width="stretch")
        with a2:
            st.markdown("**Per-class metrics**")
            st.dataframe(per.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}, na_rep="-"), width="stretch")
        st.markdown("**Calibration: does the model's confidence say anything about its accuracy?**")
        bins = pd.cut(lab["Confidence"], [0, 50, 70, 90, 99, 100.001], labels=["<50%", "50-70%", "70-90%", "90-99%", ">=99%"], right=False)
        cal = lab.groupby(bins, observed=True).apply(lambda d: pd.Series({"Count": len(d), "Correct (%)": (d.Label == d.Prediction).mean() * 100}),
                                                     include_groups=False)
        k1, k2 = st.columns(2, gap="large")
        k1.dataframe(cal.style.format({"Count": "{:.0f}", "Correct (%)": "{:.1f}"}), width="stretch")
        k2.bar_chart(cal["Correct (%)"], color="#f43f5e", height=240)
        st.caption("The higher the confidence, the higher the accuracy - uncertain predictions are worth verifying manually.")
        bad = lab[lab.Label != lab.Prediction]
        if len(bad):
            st.markdown("**Most frequent confusions**")
            pairs = bad.groupby(["Label", "Prediction"]).size().sort_values(ascending=False).rename("Count").reset_index()
            st.dataframe(pairs.head(10), hide_index=True, width="stretch")

# ---------------------------------------------------------------- model & training tab
with tab_model:
    st.subheader("Test-set metrics (3421 images)")
    recs, hists = [], {}
    for n, label in [("resnet18", "ResNet-18 (from scratch)"), ("smallcnn", "SmallCNN (custom)")]:
        fp, hp = os.path.join(OUT, f"test_{n}.json"), os.path.join(OUT, f"history_{n}.json")
        if os.path.exists(fp) and os.path.exists(hp):
            t, h = load_json(fp), load_json(hp)
            hists[n] = (label, pd.DataFrame(h["history"]).set_index("epoch"), t)
            recs.append({"Model": label, "Parameters (M)": h["params"] / 1e6, "Accuracy (%)": t["acc"] * 100, "Macro-F1": t["macro_f1"],
                         "AUC (OvR)": t["auc"], "F1 CI95 low": t["f1_ci95"][0], "F1 CI95 high": t["f1_ci95"][1], "Epochs": len(h["history"])})
    if recs:
        st.dataframe(pd.DataFrame(recs).style.format({"Parameters (M)": "{:.1f}", "Accuracy (%)": "{:.2f}", "Macro-F1": "{:.4f}",
                                                       "AUC (OvR)": "{:.4f}", "F1 CI95 low": "{:.3f}", "F1 CI95 high": "{:.3f}"}),
                     hide_index=True, width="stretch")
        st.caption("Trained from scratch (no pretrained weights) · AdamW + warmup + cosine · early stopping · checkpoint chosen by validation macro-F1.")
        pick = st.segmented_control("Model", list(hists), default=list(hists)[0], format_func=lambda n: hists[n][0])
        label, hist, test = hists[pick or list(hists)[0]]
        g1, g2 = st.columns(2, gap="large")
        g1.markdown("**Learning curves: loss**")
        g1.line_chart(hist[["train_loss", "val_loss"]], height=280)
        g2.markdown("**Learning curves: macro-F1**")
        g2.line_chart(hist[["train_f1", "val_f1"]], height=280)
        rep = pd.DataFrame(test["report"]).T.loc[CLASSES + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
        st.markdown(f"**Per-class report ({label})**")
        st.dataframe(rep.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}), width="stretch")
    galleries = [("Confusion matrix (test)", "confusion_resnet18.png"), ("ROC / PR", "roc_pr_resnet18.png"),
                 ("Most confident errors", "errors_resnet18.png"), ("XAI: Grad-CAM and Integrated Gradients", "xai.png"),
                 ("Deletion test", "xai_deletion.png"), ("EDA: class distribution", "eda_class_dist.png"),
                 ("EDA: t-SNE", "eda_tsne.png"), ("EDA: PCA", "eda_pca.png")]
    for i in range(0, len(galleries), 2):
        for col, (cap, f) in zip(st.columns(2), galleries[i:i + 2]):
            if os.path.exists(os.path.join(OUT, f)):
                col.image(os.path.join(OUT, f), caption=cap, width="stretch")
