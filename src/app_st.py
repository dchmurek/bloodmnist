"""Streamlit app: blood cell classification (BloodMNIST), ONNX Runtime + Grad-CAM + pandas analysis.
Run from the project root: python -m streamlit run src/app_st.py   (or run.bat / run.sh)
UI language (EN/PL) and theme (dark/light) can be switched at the top of the page; default: English, dark."""
import io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import streamlit as st
from streamlit import config
from PIL import Image
import core
from core import CLASSES, UNSURE as DEFAULT_UNSURE, EXT

ROOT = os.path.abspath(os.path.join(core.SRC, ".."))
SAMPLES = os.path.join(ROOT, "sample_images")
OUT = os.path.join(ROOT, "outputs")

# ---------------------------------------------------------------- translations
T = {
    "en": dict(
        page_title="BloodMNIST - blood cell classifier", hero_title="🩸 Blood cell classification",
        hero_sub="ResNet-18 trained from scratch on BloodMNIST (8 classes, 224×224 images) · ONNX Runtime inference · Grad-CAM explanations",
        light="☀️ Light mode", sb_input="⚙️ Input", src_label="Image source", src_samples="Sample images", src_upload="Upload your own",
        no_samples="The sample_images folder is missing. Run: python src/make_samples.py", folder="Folder",
        f_mixed="_mixed (random test images, all classes)", f_hard="_hard (model errors)", limit="Number of images to load",
        folder_has="The folder contains {n} images.", upload="Upload images (PNG/JPG)",
        upload_hint="A file name starting with a class name (e.g. `monocyte_1.png`) enables accuracy statistics.",
        thr="Uncertainty threshold", thr_help="Predictions with confidence below this threshold are flagged as uncertain.",
        cam="Show Grad-CAM", cam_help="Heatmap of the regions that influenced the model's decision most.",
        disclaimer="Educational tool - not for medical diagnosis.",
        tab_cls="🔬 Classification", tab_an="📈 Result analysis", tab_model="📊 Model & training",
        processing="Processing images...", pick_hint="Pick a sample folder or upload your own images in the sidebar.",
        no_valid="None of the files is a valid image.", skipped="⚠️ Skipped {n} files (not valid images)",
        m_images="Images", m_acc="Accuracy", m_acc_help="Computed for {n} images with a label in the file/folder name.",
        m_conf="Confident (≥ {thr})", m_correct="{p:.1f}% correct", m_unc="Uncertain", m_withlabel="With label",
        m_nolabel_help="No labels in file names - accuracy is not computed.",
        show="Show", flt_all="All", flt_err="Errors", flt_unc="Uncertain", flt_good="Correct & confident",
        results="**Results** ({n} of {m}) - click a row for details",
        col_file="File", col_label="Label", col_pred="Prediction", col_conf="Confidence", col_status="Status",
        dl="⬇️ Download all results (CSV)", no_match="No images match this filter.", cam_cap="Grad-CAM (class: {c})",
        cam_fail="Grad-CAM unavailable (needs torch and the .pt checkpoint): {e}",
        label_from="Label from file/folder name: **{l}**", prob="Probability",
        st_ok="OK", st_ok_unsure="OK, uncertain", st_err_unsure="ERROR, uncertain", st_err_conf="ERROR, confident",
        st_unsure="uncertain", st_none="-",
        an_need="The analysis needs images with a label in the name (e.g. the `_mixed` folder or a class folder).",
        an_title="Analysis of {n} labelled images", cm_title="**Confusion matrix** (rows: label, columns: prediction)",
        per_title="**Per-class metrics**", precision="Precision", recall="Recall", support="Support", f1="F1",
        cal_title="**Calibration: does the model's confidence say anything about its accuracy?**",
        cal_count="Count", cal_correct="Correct (%)",
        cal_cap="The higher the confidence, the higher the accuracy - uncertain predictions are worth verifying manually.",
        conf_title="**Most frequent confusions**",
        mt_title="Test-set metrics (3421 images)", m_resnet="ResNet-18 (from scratch)", m_small="SmallCNN (custom)",
        c_model="Model", c_params="Parameters (M)", c_acc="Accuracy (%)", c_f1="Macro-F1", c_auc="AUC (OvR)",
        c_lo="F1 CI95 low", c_hi="F1 CI95 high", c_epochs="Epochs",
        mt_cap="Trained from scratch (no pretrained weights) · AdamW + warmup + cosine · early stopping · checkpoint chosen by validation macro-F1.",
        curves_loss="**Learning curves: loss**", curves_f1="**Learning curves: macro-F1**", train="train", val="validation",
        rep_title="**Per-class report ({label})**", r_prec="precision", r_rec="recall", r_f1="f1-score", r_sup="support",
        macro="macro avg", weighted="weighted avg", gal_note="Text inside the plots is in English.",
        g=["Confusion matrix (test)", "ROC / PR", "Most confident errors", "XAI: Grad-CAM and Integrated Gradients",
           "Deletion test", "EDA: class distribution", "EDA: t-SNE", "EDA: PCA"]),
    "pl": dict(
        page_title="BloodMNIST - klasyfikator komórek krwi", hero_title="🩸 Klasyfikacja komórek krwi",
        hero_sub="ResNet-18 wytrenowany od zera na BloodMNIST (8 klas, obrazy 224×224) · inferencja w ONNX Runtime · wyjaśnienia Grad-CAM",
        light="☀️ Jasny motyw", sb_input="⚙️ Dane wejściowe", src_label="Źródło obrazów", src_samples="Przykładowe obrazy",
        src_upload="Wgraj własne", no_samples="Brak folderu sample_images. Uruchom: python src/make_samples.py", folder="Folder",
        f_mixed="_mixed (losowe obrazy testowe, wszystkie klasy)", f_hard="_hard (błędy modelu)", limit="Liczba wczytywanych obrazów",
        folder_has="Folder zawiera {n} obrazów.", upload="Wgraj obrazy (PNG/JPG)",
        upload_hint="Nazwa pliku zaczynająca się od nazwy klasy (np. `monocyte_1.png`) włącza statystyki trafności.",
        thr="Próg niepewności", thr_help="Predykcje o pewności poniżej progu są oznaczane jako niepewne.",
        cam="Pokaż Grad-CAM", cam_help="Mapa ciepła regionów, które najbardziej wpłynęły na decyzję modelu.",
        disclaimer="Narzędzie edukacyjne – nie służy do diagnozy medycznej.",
        tab_cls="🔬 Klasyfikacja", tab_an="📈 Analiza wyników", tab_model="📊 Model i trening",
        processing="Przetwarzanie obrazów...", pick_hint="Wybierz folder z przykładami lub wgraj własne obrazy w panelu bocznym.",
        no_valid="Żaden z plików nie jest poprawnym obrazem.", skipped="⚠️ Pominięto {n} plików (niepoprawne obrazy)",
        m_images="Obrazy", m_acc="Trafność", m_acc_help="Obliczona dla {n} obrazów z etykietą w nazwie pliku/folderu.",
        m_conf="Pewne (≥ {thr})", m_correct="{p:.1f}% poprawnych", m_unc="Niepewne", m_withlabel="Z etykietą",
        m_nolabel_help="Brak etykiet w nazwach plików – trafność nie jest liczona.",
        show="Pokaż", flt_all="Wszystkie", flt_err="Błędy", flt_unc="Niepewne", flt_good="Poprawne i pewne",
        results="**Wyniki** ({n} z {m}) – kliknij wiersz, aby zobaczyć szczegóły",
        col_file="Plik", col_label="Etykieta", col_pred="Predykcja", col_conf="Pewność", col_status="Status",
        dl="⬇️ Pobierz wszystkie wyniki (CSV)", no_match="Żaden obraz nie pasuje do filtra.", cam_cap="Grad-CAM (klasa: {c})",
        cam_fail="Grad-CAM niedostępny (wymaga torch i pliku .pt): {e}",
        label_from="Etykieta z nazwy pliku/folderu: **{l}**", prob="Prawdopodobieństwo",
        st_ok="OK", st_ok_unsure="OK, niepewne", st_err_unsure="BŁĄD, niepewne", st_err_conf="BŁĄD, pewne",
        st_unsure="niepewne", st_none="-",
        an_need="Analiza wymaga obrazów z etykietą w nazwie (np. folder `_mixed` lub folder klasy).",
        an_title="Analiza {n} obrazów z etykietą", cm_title="**Macierz pomyłek** (wiersze: etykieta, kolumny: predykcja)",
        per_title="**Metryki per klasa**", precision="Precyzja", recall="Czułość", support="Liczność", f1="F1",
        cal_title="**Kalibracja: czy pewność modelu mówi coś o jego trafności?**",
        cal_count="Liczba", cal_correct="Poprawne (%)",
        cal_cap="Im wyższa pewność, tym wyższa trafność – niepewne predykcje warto sprawdzić ręcznie.",
        conf_title="**Najczęstsze pomyłki**",
        mt_title="Metryki na zbiorze testowym (3421 obrazów)", m_resnet="ResNet-18 (od zera)", m_small="SmallCNN (własny)",
        c_model="Model", c_params="Parametry (mln)", c_acc="Trafność (%)", c_f1="Macro-F1", c_auc="AUC (OvR)",
        c_lo="F1 CI95 dół", c_hi="F1 CI95 góra", c_epochs="Epoki",
        mt_cap="Trenowany od zera (bez wag pretrenowanych) · AdamW + warmup + cosine · early stopping · checkpoint wybrany po macro-F1 na walidacji.",
        curves_loss="**Krzywe uczenia: strata**", curves_f1="**Krzywe uczenia: macro-F1**", train="trening", val="walidacja",
        rep_title="**Raport per klasa ({label})**", r_prec="precyzja", r_rec="czułość", r_f1="F1", r_sup="liczność",
        macro="średnia makro", weighted="średnia ważona", gal_note="Opisy wewnątrz wykresów są po angielsku.",
        g=["Macierz pomyłek (test)", "ROC / PR", "Najpewniejsze błędy", "XAI: Grad-CAM i Integrated Gradients",
           "Test usuwania", "EDA: rozkład klas", "EDA: t-SNE", "EDA: PCA"]),
}
CLS_PL = {"basophil": "bazofil", "eosinophil": "eozynofil", "erythroblast": "erytroblast",
          "immature granulocyte": "granulocyt niedojrzały", "lymphocyte": "limfocyt", "monocyte": "monocyt",
          "neutrophil": "neutrofil", "platelet": "płytka krwi"}

# ---------------------------------------------------------------- theme (dark by default) and language (English by default)
THEMES = {
    "dark": dict(base="dark", primaryColor="#f43f5e", backgroundColor="#0f1117", secondaryBackgroundColor="#1a1d27", textColor="#e6e8ee"),
    "light": dict(base="light", primaryColor="#e11d48", backgroundColor="#ffffff", secondaryBackgroundColor="#f3f4f8", textColor="#1f2430"),
}
CHIPS = {
    "dark": dict(ok=("rgba(34,197,94,.20)", "#4ade80"), warn=("rgba(245,158,11,.22)", "#fbbf24"),
                 bad=("rgba(239,68,68,.22)", "#f87171"), none=("rgba(148,163,184,.22)", "#cbd5e1")),
    "light": dict(ok=("rgba(34,197,94,.18)", "#15803d"), warn=("rgba(245,158,11,.20)", "#b45309"),
                  bad=("rgba(239,68,68,.15)", "#b91c1c"), none=("rgba(100,116,139,.15)", "#475569")),
}


def apply_theme():
    mode = "light" if st.session_state.get("light") else "dark"
    for k, v in THEMES[mode].items():
        config.set_option(f"theme.{k}", v)


MODE = "light" if st.session_state.get("light") else "dark"
if config.get_option("theme.base") != THEMES[MODE]["base"]:  # the theme is sent to the browser at the start of a run, so re-run once
    apply_theme()
    st.rerun()
ACC = THEMES[MODE]["primaryColor"]
L = st.session_state.get("lang", "en")


def t(key, **kw):
    s = T[L][key]
    return s.format(**kw) if kw else s


def cn(c):
    """Display name of a class in the current language (internal names stay English)."""
    return CLS_PL.get(c, c) if L == "pl" else c


st.set_page_config(page_title=t("page_title"), page_icon="🩸", layout="wide")
chip_css = "\n".join(f".{k} {{background: {bg}; color: {fg};}}" for k, (bg, fg) in CHIPS[MODE].items())
st.markdown(f"""
<style>
.block-container {{padding-top: 3.2rem; max-width: 1350px;}}
.hero {{padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1rem;
       background: linear-gradient(120deg, #4c0519 0%, #9f1239 55%, #be123c 100%); color: #fff;}}
.hero h1 {{margin: 0; font-size: 1.7rem; color: #fff;}}
.hero p {{margin: .25rem 0 0; opacity: .92; font-size: .95rem; color: #fff;}}
.chip {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;}}
{chip_css}
.verdict {{font-size: 1.35rem; font-weight: 700; margin: .2rem 0 .4rem;}}
</style>
""", unsafe_allow_html=True)

_, c_lang, c_theme = st.columns([6, 2.6, 2])
c_lang.radio("Language", ["en", "pl"], key="lang", horizontal=True, label_visibility="collapsed",
             format_func=lambda x: {"en": "🇬🇧 English", "pl": "🇵🇱 Polski"}[x])
c_theme.toggle(t("light"), key="light")
st.markdown(f'<div class="hero"><h1>{t("hero_title")}</h1><p>{t("hero_sub")}</p></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=5000)
def predict_bytes(data: bytes):
    return core.predict(Image.open(io.BytesIO(data)).convert("RGB")).tolist()


@st.cache_data(show_spinner=False, max_entries=300)
def cam_overlay(data: bytes, cls: int):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return core.overlay(img, core.gradcam(img, cls))


def status_of(true, pred, conf, thr):
    """Language-independent status code + colour kind."""
    if true and true != pred:
        return ("err_unsure", "bad") if conf < thr else ("err_conf", "bad")
    if conf < thr:
        return ("ok_unsure" if true else "unsure", "warn")
    return ("ok", "ok") if true else ("none", "none")


def chip(text, kind):
    return f'<span class="chip {kind}">{text}</span>'


KIND_CSS = {"bad": "background-color: rgba(239,68,68,.28); font-weight: 600", "warn": "background-color: rgba(245,158,11,.28)",
            "ok": "background-color: rgba(34,197,94,.20)", "none": ""}


@st.cache_data(show_spinner=False)
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header(t("sb_input"))
    source = st.radio(t("src_label"), ["samples", "upload"], label_visibility="collapsed",
                      format_func=lambda s: t("src_samples") if s == "samples" else t("src_upload"))
    items = []  # (name, bytes)
    if source == "samples":
        folders = sorted(d for d in os.listdir(SAMPLES) if os.path.isdir(os.path.join(SAMPLES, d))) if os.path.isdir(SAMPLES) else []
        if not folders:
            st.warning(t("no_samples"))
        else:
            default = folders.index("_mixed") if "_mixed" in folders else 0
            folder = st.selectbox(t("folder"), folders, index=default,
                                  format_func=lambda f: {"_mixed": t("f_mixed"), "_hard": t("f_hard")}.get(f, f))
            files = sorted(f for f in os.listdir(os.path.join(SAMPLES, folder)) if f.lower().endswith(EXT))
            limit = st.slider(t("limit"), 1, len(files), min(200, len(files)))
            for f in files[:limit]:
                with open(os.path.join(SAMPLES, folder, f), "rb") as fh:
                    items.append((f, fh.read()))
            st.caption(t("folder_has", n=len(files)))
    else:
        ups = st.file_uploader(t("upload"), type=[e.strip(".") for e in EXT], accept_multiple_files=True)
        items = [(u.name, u.getvalue()) for u in ups or []]
        st.caption(t("upload_hint"))
    st.divider()
    thr = st.slider(t("thr"), 0.30, 0.95, float(DEFAULT_UNSURE), 0.05, help=t("thr_help"))
    want_cam = st.toggle(t("cam"), value=True, help=t("cam_help"))
    st.divider()
    st.caption(t("disclaimer"))

tab_cls, tab_an, tab_model = st.tabs([t("tab_cls"), t("tab_an"), t("tab_model")])

# ---------------------------------------------------------------- predictions -> DataFrame
rows, errors = [], []
if items:
    prog = st.progress(0.0, text=t("processing")) if len(items) > 20 else None
    for n, (name, data) in enumerate(items):
        try:
            p = np.array(predict_bytes(data))
        except Exception as e:  # corrupted file / not an image
            errors.append(f"{name}: {e}")
            continue
        k = int(p.argmax())
        true = core.true_label(name)
        code, kind = status_of(true, CLASSES[k], float(p[k]), thr)
        rows.append(dict(File=name, Label=true, Prediction=CLASSES[k], Confidence=float(p[k]) * 100, Status=code,
                         kind=kind, k=k, **{c: float(x) for c, x in zip(CLASSES, p)}))
        if prog and n % 10 == 0:
            prog.progress((n + 1) / len(items), text=f"{t('processing')} {n + 1}/{len(items)}")
    if prog:
        prog.empty()
df = pd.DataFrame(rows)
data_by_name = dict(items)
lab = df[df["Label"].notna()] if len(df) else df

# ---------------------------------------------------------------- classification tab
with tab_cls:
    if not items:
        st.info(t("pick_hint"))
    elif df.empty:
        st.error(t("no_valid"))
    else:
        if errors:
            with st.expander(t("skipped", n=len(errors))):
                st.write("\n".join(f"- {e}" for e in errors[:20]))
        hit = lambda d: (d["Label"] == d["Prediction"]).mean() * 100 if len(d) else None
        sure, uns = lab[lab["Confidence"] >= thr * 100], lab[lab["Confidence"] < thr * 100]
        c = st.columns(4)
        c[0].metric(t("m_images"), len(df))
        if len(lab):
            c[1].metric(t("m_acc"), f"{hit(lab):.1f}%", help=t("m_acc_help", n=len(lab)))
            c[2].metric(t("m_conf", thr=f"{thr:.0%}"), f"{len(sure)}", t("m_correct", p=hit(sure)) if len(sure) else None)
            c[3].metric(t("m_unc"), f"{len(uns)}", t("m_correct", p=hit(uns)) if len(uns) else None, delta_color="off")
        else:
            c[1].metric(t("m_withlabel"), 0, help=t("m_nolabel_help"))
            c[2].metric(t("m_unc"), int((df["Confidence"] < thr * 100).sum()))

        flt = st.segmented_control(t("show"), ["all", "err", "unc", "good"], default="all",
                                   format_func=lambda x: t("flt_" + x))
        if flt == "err":
            view = df[df["kind"] == "bad"]
        elif flt == "unc":
            view = df[df["Confidence"] < thr * 100]
        elif flt == "good":
            view = df[df["kind"].isin(["ok", "none"]) & (df["Confidence"] >= thr * 100)]
        else:
            view = df
        order = {"bad": 0, "warn": 1, "ok": 2, "none": 3}
        view = view.assign(_o=view["kind"].map(order)).sort_values(["_o", "Confidence"]).drop(columns="_o").reset_index(drop=True)

        left, right = st.columns([6, 5], gap="large")
        with left:
            st.markdown(t("results", n=len(view), m=len(df)))
            show = view[["File", "Label", "Prediction", "Confidence", "Status"]].copy()
            show["Label"] = show["Label"].map(lambda x: cn(x) if pd.notna(x) else "-")
            show["Prediction"] = show["Prediction"].map(cn)
            show["Status"] = show["Status"].map(lambda code: t("st_" + code))
            show.columns = [t("col_file"), t("col_label"), t("col_pred"), t("col_conf"), t("col_status")]
            kinds = view["kind"].tolist()
            ev = st.dataframe(show.style.apply(lambda col: [KIND_CSS[k] for k in kinds], subset=[t("col_status")]),
                              hide_index=True, height=470, width="stretch",
                              on_select="rerun", selection_mode="single-row", key="tbl",
                              column_config={t("col_conf"): st.column_config.ProgressColumn(t("col_conf"), min_value=0, max_value=100, format="%.1f%%")})
            csv = df.drop(columns=["kind", "k"]).assign(Status=df["Status"].map(lambda code: T["en"]["st_" + code]))
            st.download_button(t("dl"), csv.to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")
        with right:
            if view.empty:
                st.info(t("no_match"))
            else:
                sel = ev.selection.rows[0] if ev.selection.rows else 0
                r = view.iloc[min(sel, len(view) - 1)]
                data = data_by_name[r["File"]]
                ic = st.columns(2 if want_cam else 1)
                ic[0].image(Image.open(io.BytesIO(data)).convert("RGB").resize((224, 224)), caption=r["File"], width="stretch")
                if want_cam:
                    try:
                        ic[1].image(cam_overlay(data, int(r["k"])), caption=t("cam_cap", c=cn(r["Prediction"])), width="stretch")
                    except Exception as e:
                        ic[1].warning(t("cam_fail", e=e))
                st.markdown(f'<div class="verdict">{cn(r["Prediction"])} · {r["Confidence"]:.1f}% &nbsp;{chip(t("st_" + r["Status"]), r["kind"])}</div>',
                            unsafe_allow_html=True)
                if pd.notna(r["Label"]):
                    st.caption(t("label_from", l=cn(r["Label"])))
                st.bar_chart(pd.DataFrame({t("prob"): [r[c] for c in CLASSES]}, index=[cn(c) for c in CLASSES]), horizontal=True,
                             color=ACC, height=300)

# ---------------------------------------------------------------- analysis tab (pandas)
with tab_an:
    if len(lab) < 2:
        st.info(t("an_need"))
    else:
        st.subheader(t("an_title", n=len(lab)))
        cm = pd.crosstab(lab["Label"], lab["Prediction"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        tp, rs, cs = np.diag(cm.values), cm.sum(1).values, cm.sum(0).values
        per = pd.DataFrame({"P": np.divide(tp, cs, out=np.zeros(8), where=cs > 0),
                            "R": np.divide(tp, rs, out=np.zeros(8), where=rs > 0), "S": rs}, index=CLASSES)
        per["F"] = 2 * per.P * per.R / (per.P + per.R).replace(0, np.nan)
        per = per[["P", "R", "F", "S"]].rename(columns={"P": t("precision"), "R": t("recall"), "F": t("f1"), "S": t("support")}, index=cn)
        a1, a2 = st.columns(2, gap="large")
        with a1:
            st.markdown(t("cm_title"))
            mx = max(int(cm.values.max()), 1)
            cmd = cm.rename(index=cn, columns=cn)
            st.dataframe(cmd.style.apply(lambda d: pd.DataFrame(
                [[f"background-color: rgba(34,197,94,{0.1 + 0.6 * d.iat[i, j] / mx})" if i == j and d.iat[i, j]
                  else f"background-color: rgba(239,68,68,{min(0.35 + 0.15 * d.iat[i, j], 0.9)})" if d.iat[i, j] else ""
                  for j in range(8)] for i in range(8)], index=d.index, columns=d.columns), axis=None), width="stretch")
        with a2:
            st.markdown(t("per_title"))
            st.dataframe(per.style.format({t("precision"): "{:.3f}", t("recall"): "{:.3f}", t("f1"): "{:.3f}"}, na_rep="-"), width="stretch")
        st.markdown(t("cal_title"))
        bins = pd.cut(lab["Confidence"], [0, 50, 70, 90, 99, 100.001], labels=["<50%", "50-70%", "70-90%", "90-99%", ">=99%"], right=False)
        cal = lab.groupby(bins, observed=True).apply(
            lambda d: pd.Series({t("cal_count"): len(d), t("cal_correct"): (d.Label == d.Prediction).mean() * 100}), include_groups=False)
        k1, k2 = st.columns(2, gap="large")
        k1.dataframe(cal.style.format({t("cal_count"): "{:.0f}", t("cal_correct"): "{:.1f}"}), width="stretch")
        k2.bar_chart(cal[t("cal_correct")], color=ACC, height=240)
        st.caption(t("cal_cap"))
        bad = lab[lab.Label != lab.Prediction]
        if len(bad):
            st.markdown(t("conf_title"))
            pairs = bad.groupby(["Label", "Prediction"]).size().sort_values(ascending=False).rename(t("cal_count")).reset_index()
            pairs["Label"], pairs["Prediction"] = pairs["Label"].map(cn), pairs["Prediction"].map(cn)
            pairs.columns = [t("col_label"), t("col_pred"), t("cal_count")]
            st.dataframe(pairs.head(10), hide_index=True, width="stretch")

# ---------------------------------------------------------------- model & training tab
with tab_model:
    st.subheader(t("mt_title"))
    recs, hists = [], {}
    for n, label in [("resnet18", t("m_resnet")), ("smallcnn", t("m_small"))]:
        fp, hp = os.path.join(OUT, f"test_{n}.json"), os.path.join(OUT, f"history_{n}.json")
        if os.path.exists(fp) and os.path.exists(hp):
            tj, h = load_json(fp), load_json(hp)
            hists[n] = (label, pd.DataFrame(h["history"]).set_index("epoch"), tj)
            recs.append({t("c_model"): label, t("c_params"): h["params"] / 1e6, t("c_acc"): tj["acc"] * 100, t("c_f1"): tj["macro_f1"],
                         t("c_auc"): tj["auc"], t("c_lo"): tj["f1_ci95"][0], t("c_hi"): tj["f1_ci95"][1], t("c_epochs"): len(h["history"])})
    if recs:
        st.dataframe(pd.DataFrame(recs).style.format({t("c_params"): "{:.1f}", t("c_acc"): "{:.2f}", t("c_f1"): "{:.4f}",
                                                       t("c_auc"): "{:.4f}", t("c_lo"): "{:.3f}", t("c_hi"): "{:.3f}"}),
                     hide_index=True, width="stretch")
        st.caption(t("mt_cap"))
        pick = st.segmented_control(t("c_model"), list(hists), default=list(hists)[0], format_func=lambda n: hists[n][0])
        label, hist, test = hists[pick or list(hists)[0]]
        g1, g2 = st.columns(2, gap="large")
        g1.markdown(t("curves_loss"))
        g1.line_chart(hist[["train_loss", "val_loss"]].set_axis([t("train"), t("val")], axis=1), height=280)
        g2.markdown(t("curves_f1"))
        g2.line_chart(hist[["train_f1", "val_f1"]].set_axis([t("train"), t("val")], axis=1), height=280)
        rep = pd.DataFrame(test["report"]).T.loc[CLASSES + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
        rep = rep.rename(index={**{c: cn(c) for c in CLASSES}, "macro avg": t("macro"), "weighted avg": t("weighted")},
                         columns={"precision": t("r_prec"), "recall": t("r_rec"), "f1-score": t("r_f1"), "support": t("r_sup")})
        st.markdown(t("rep_title", label=label))
        st.dataframe(rep.style.format({t("r_prec"): "{:.3f}", t("r_rec"): "{:.3f}", t("r_f1"): "{:.3f}", t("r_sup"): "{:.0f}"}), width="stretch")
    files = ["confusion_resnet18.png", "roc_pr_resnet18.png", "errors_resnet18.png", "xai.png", "xai_deletion.png",
             "eda_class_dist.png", "eda_tsne.png", "eda_pca.png"]
    galleries = list(zip(T[L]["g"], files))
    st.caption(t("gal_note"))
    for i in range(0, len(galleries), 2):
        for col, (cap, f) in zip(st.columns(2), galleries[i:i + 2]):
            if os.path.exists(os.path.join(OUT, f)):
                col.image(os.path.join(OUT, f), caption=cap, width="stretch")
