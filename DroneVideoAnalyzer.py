import streamlit as st
import cv2, os, time, tempfile
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from collections import Counter
import pandas as pd
import torch
from ultralytics import YOLO
from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation  # POPRAWIONY IMPORT
from PIL import Image

# ===================== KOLORY =====================
category_colors = {
    "Roślinność": (0, 255, 0),     # zielony
    "Zabudowa": (255, 0, 0),       # czerwony
    "Woda": (0, 0, 255),           # niebieski
    "Niebo": (135, 206, 235),      # jasnoniebieski
    "Droga": (128, 128, 128),      # szary
    "Inne": (200, 200, 200)        # jasnoszary
}
category_colors_bgr = {k: (v[2], v[1], v[0]) for k, v in category_colors.items()}

# ===================== SEGFORMER =====================
@st.cache_resource
def load_segformer():
    extractor = SegformerFeatureExtractor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    return extractor, model

# Expanded ADE20K labels for better aerial coverage
ade20k_labels = {
    0: "Inne",      # wall (fallback)
    2: "Niebo",     # sky
    1: "Zabudowa",  # building
    21: "Woda",     # water
    6: "Droga",     # road
    4: "Roślinność", # tree
    9: "Roślinność", # grass
    11: "Droga",     # sidewalk
    25: "Zabudowa",  # house
    26: "Woda",      # sea
    60: "Woda",      # river
    128: "Woda",     # lake
    17: "Roślinność", # plant
    29: "Roślinność", # field
    48: "Zabudowa",  # skyscraper
    52: "Droga",     # path
    84: "Zabudowa",  # tower
    # Add more as needed; unmapped will be "Inne"
}

# ===================== FUNKCJE =====================
def assign_cluster_labels(kmeans):
    labels = []
    for h, s, v in kmeans.cluster_centers_:
        if h < 50 and s > 50:
            labels.append("Roślinność")
        elif h > 100 and s > 50:
            labels.append("Woda")
        elif v < 80:
            labels.append("Zabudowa")
        else:
            labels.append("Inne")
    return labels

def analyze_environment(video_path, num_frames=5, n_clusters=4):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = np.linspace(0, total - 1, num_frames, dtype=int)
    results, global_counts = [], {}
    progress = st.progress(0)
    for i, idx in enumerate(frame_idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        flat = hsv.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(flat)
        labels = assign_cluster_labels(kmeans)
        mask_arr = kmeans.labels_.reshape(hsv.shape[:2])
        clustered = np.zeros_like(frame)
        frame_counts = {}
        for j, lbl in enumerate(labels):
            mask = (mask_arr == j)
            clustered[mask] = category_colors_bgr[lbl]
            cnt = mask.sum()
            frame_counts[lbl] = frame_counts.get(lbl, 0) + cnt
            global_counts[lbl] = global_counts.get(lbl, 0) + cnt
        total_cnt = sum(frame_counts.values())
        frame_pct = {k: v/total_cnt * 100 for k, v in frame_counts.items()}
        processed_rgb = cv2.cvtColor(clustered, cv2.COLOR_BGR2RGB)
        raw_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results.append((processed_rgb, raw_frame, frame_pct, labels))
        progress.progress((i + 1) / len(frame_idxs))
    cap.release()
    progress.empty()
    total_glob = sum(global_counts.values())
    global_pct = {k: v/total_glob * 100 for k, v in global_counts.items()}
    return results, global_pct

def analyze_segformer(video_path, num_frames=5):
    extractor, model = load_segformer()
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = np.linspace(0, total - 1, num_frames, dtype=int)
    results, global_counts = [], Counter()
    progress = st.progress(0)

    for i, idx in enumerate(frame_idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: continue

        # Get original dimensions
        h_orig, w_orig = frame.shape[:2]

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = extractor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        seg = outputs.logits.argmax(dim=1)[0].cpu().numpy()

        # Resize seg to original frame size (INTER_NEAREST preserves integer labels)
        seg_resized = cv2.resize(seg, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

        # Safety: Ensure exact shape match
        if seg_resized.shape != (h_orig, w_orig):
            seg_resized = cv2.resize(seg_resized, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

        # Initialize to "Inne" (light gray)
        seg_frame = np.full_like(frame, category_colors_bgr["Inne"])

        frame_counts = Counter()
        for label_id, label_name in ade20k_labels.items():
            mask = (seg_resized == label_id)
            cnt = mask.sum()
            if cnt > 0:
                color = category_colors_bgr[label_name]
                seg_frame[mask] = color
                frame_counts[label_name] += cnt
                global_counts[label_name] += cnt

        # Count remaining "Inne" pixels (unchanged gray)
        inne_mask = np.all(seg_frame == category_colors_bgr["Inne"], axis=2)
        inne_cnt = inne_mask.sum()
        if inne_cnt > 0:
            frame_counts["Inne"] += inne_cnt
            global_counts["Inne"] += inne_cnt

        total_cnt = sum(frame_counts.values())
        frame_pct = {k: v / total_cnt * 100 for k, v in frame_counts.items()} if total_cnt > 0 else {}
        processed_rgb = cv2.cvtColor(seg_frame, cv2.COLOR_BGR2RGB)
        raw_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results.append((processed_rgb, raw_frame, frame_pct, list(ade20k_labels.values()) + ["Inne"]))

        progress.progress((i + 1) / len(frame_idxs))

    cap.release()
    progress.empty()
    total_glob = sum(global_counts.values())
    global_pct = {k: v / total_glob * 100 for k, v in global_counts.items()} if total_glob > 0 else {}
    return results, global_pct

def suggest_clusters(video_path, max_clusters=8):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ret, frame = cap.read()
    cap.release()
    if not ret: return 4
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    flat = hsv.reshape(-1, 3)
    distortions = []
    for k in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=5).fit(flat)
        distortions.append(kmeans.inertia_)
    diffs = np.diff(distortions)
    elbow = diffs.argmin() + 2
    return elbow

def detect_objects_realtime(video_path, model, conf_thres):
    cap = cv2.VideoCapture(video_path)
    counts_over = []
    uniq = Counter()
    placeholder = st.empty()
    start_time = time.time()
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        results = model(frame, conf=conf_thres)
        detections = results[0].boxes.cls.cpu().numpy().astype(int)
        names = [model.names[c] for c in detections]
        counts_over.append(len(names))
        uniq.update(names)
        img = results[0].plot()
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frame_count += 1
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0

        with placeholder.container():
            st.image(img_rgb, use_container_width=True)
            col_time1, col_time2, col_time3 = st.columns(3)
            with col_time1: st.metric("Czas przetwarzania", f"{elapsed_time:.1f}s")
            with col_time2: st.metric("FPS", f"{fps:.1f}")
            with col_time3: st.metric("Przetworzone klatki", frame_count)
            col1, col2 = st.columns([1, 1])
            with col1:
                fig1, ax1 = plt.subplots(figsize=(4, 3))
                if uniq:
                    normalized_values = [count / frame_count for count in uniq.values()]
                    ax1.bar(uniq.keys(), normalized_values, color="skyblue")
                    ax1.set_title("Średnia liczba detekcji na klatkę", fontsize=10)
                    ax1.tick_params(axis='x', rotation=45, labelsize=8)
                    ax1.tick_params(axis='y', labelsize=8)
                st.pyplot(fig1)
            with col2:
                fig2, ax2 = plt.subplots(figsize=(4, 3))
                ax2.plot(counts_over, color="orange")
                ax2.set_title("Liczba detekcji", fontsize=10)
                ax2.tick_params(axis='x', labelsize=8)
                ax2.tick_params(axis='y', labelsize=8)
                st.pyplot(fig2)
        time.sleep(0.1)
    cap.release()

def detect_objects_summary(video_path, model, conf_thres):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [int(total*0.25), int(total*0.5), int(total*0.75)]
    summary = Counter()
    frames = []
    t0 = time.time()
    progress = st.progress(0)
    for i, idx in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: continue
        results = model(frame, conf=conf_thres)
        names = [model.names[int(b.cls)] for b in results[0].boxes]
        summary.update(names)
        img = results[0].plot()
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        progress.progress((i + 1) / len(idxs))
    cap.release()
    progress.empty()
    duration = time.time() - t0
    df = pd.DataFrame(list(summary.items()), columns=["Obiekt", "Liczba"])
    csv = f"model;threshold;time\n{model.model_name};{conf_thres};{duration:.2f}\n" + df.to_csv(index=False)
    return frames, csv

# ===================== UI =====================
st.set_page_config(layout="wide")
st.title("📡 Automatyczna detekcja obiektów i analiza filmów lotniczych")

with st.sidebar:
    st.header("⚙️ Ustawienia")
    mode = st.radio("Tryb analizy:", ["Detekcja", "Analiza środowiskowa"])
    fi = st.file_uploader("Wgraj wideo", type=["mp4", "avi", "mov"])

    if mode == "Detekcja":
        model_version = st.selectbox("Wersja modelu:", ["YOLOv5", "YOLOv8", "YOLOv10", "YOLOv11"])
        model_size = st.selectbox("Rozmiar modelu:", ["n (nano)", "s (small)", "m (medium)", "l (large)", "x (extra large)"])
        version_number = model_version.lower().replace("yolo", "")
        model_sel = f"yolo{version_number}{model_size[0]}"
        st.info(f"Wybrany model: **{model_sel}**")
        conf = st.slider("Próg detekcji", 0.1, 1.0, 0.25, 0.05)
        summary_mode = st.checkbox("Widok kluczowych 3 klatek", value=False)

    if mode == "Analiza środowiskowa":
        env_method = st.selectbox("Metoda środowiskowa:", ["KMeans (HSV)", "SegFormer (ADE20K)"])
        num_f = st.slider("Liczba klatek", 3, 30, 5)
        if env_method == "KMeans (HSV)":
            ncl = st.slider("Liczba klastrów", 3, 8, 4)
        else:
            ncl = None  # Not used for SegFormer

if fi:
    with st.spinner("Wczytywanie i przetwarzanie wideo..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(fi.read())
            path = tmp.name

    if mode == "Detekcja":
        with st.spinner("Ładowanie modelu..."):
            model = YOLO(f"{model_sel}.pt")
        if summary_mode:
            with st.spinner("Przetwarzanie klatek..."):
                frames, csv = detect_objects_summary(path, model, conf)
            st.markdown("### Wybrane klatki z detekcją")
            cols = st.columns(len(frames))
            for i, img in enumerate(frames):
                with cols[i]:
                    st.image(img, caption=f"Klatka {i+1}", use_container_width=True)
            st.download_button("📥 Pobierz CSV", csv, file_name="detekcja_summary.csv")
        else:
            with st.spinner("Przetwarzanie wideo w czasie rzeczywistym..."):
                detect_objects_realtime(path, model, conf)

    else:  # Analiza środowiskowa
        if env_method == "KMeans (HSV)":
            with st.spinner("Przetwarzanie wideo..."):
                frames, glob = analyze_environment(path, num_f, ncl)
        else:  # SegFormer
            with st.spinner("Przetwarzanie SegFormer..."):
                frames, glob = analyze_segformer(path, num_f)

        # === Wyświetlanie wyników ===
        for i, (processed_img, raw_img, pct, labels) in enumerate(frames):
            with st.container():
                st.markdown(f"### Klatka {i+1}")
                col_left, col_center, col_right = st.columns([1, 1, 1])
                with col_left:
                    st.image(processed_img, caption=f"Klasteryzacja/Segmentacja {i+1}", use_container_width=True)
                with col_center:
                    st.image(raw_img, caption=f"Oryginalna klatka {i+1}", use_container_width=True)
                with col_right:
                    fig, ax = plt.subplots(figsize=(4, 4))
                    if pct:
                        lbl, val = zip(*pct.items())
                        col = [np.array(category_colors.get(l, (128,128,128)))/255.0 for l in lbl]
                        wedges, texts, autotexts = ax.pie(val, labels=None, autopct="%1.1f%%",
                                                          colors=col, textprops={'fontsize': 8})
                        ax.legend(wedges, lbl, loc="lower center", bbox_to_anchor=(0.5, -0.15),
                                  ncol=2, fontsize=8, frameon=False)
                        ax.set_title("Udział kategorii", fontsize=9)
                    st.pyplot(fig)

        st.markdown("### Średnia całego wideo")
        col = st.columns([1, 2, 1])
        with col[1]:
            fig, ax = plt.subplots(figsize=(4, 4))
            if glob:
                lbl, val = zip(*glob.items())
                col = [np.array(category_colors.get(l, (128,128,128)))/255.0 for l in lbl]
                wedges, texts, autotexts = ax.pie(val, labels=None, autopct="%1.1f%%",
                                                  colors=col, textprops={'fontsize': 8})
                ax.legend(wedges, lbl, loc="lower center", bbox_to_anchor=(0.5, -0.15),
                          ncol=2, fontsize=8, frameon=False)
                ax.set_title("Średnia całego wideo", fontsize=10)
            st.pyplot(fig)

    os.remove(path)