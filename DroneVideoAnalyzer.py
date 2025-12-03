import streamlit as st
import cv2, os, time, tempfile
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from collections import Counter
import pandas as pd
import torch
from ultralytics import YOLO  # Obsługuje YOLOv5, YOLOv8, YOLOv10, YOLOv11
from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
from PIL import Image

# ===================== LANGUAGE SUPPORT =====================
LANGUAGES = {
    "pl": {
        "title": "📡 Automatyczna detekcja obiektów i analiza filmów lotniczych",
        "settings_header": "⚙️ Ustawienia",
        "analysis_mode_label": "Tryb analizy:",
        "analysis_modes": ["Detekcja", "Analiza środowiskowa"],
        "upload_video_label": "Wgraj wideo",
        "upload_video_types": ["mp4", "avi", "mov"],
        "model_version_label": "Wersja modelu:",
        "model_versions": ["YOLOv5", "YOLOv8", "YOLOv10", "YOLOv11"],
        "model_size_label": "Rozmiar modelu:",
        "model_sizes": ["n (nano)", "s (small)", "m (medium)", "l (large)", "x (extra large)"],
        "selected_model_info": "Wybrany model: **{}**",
        "detection_threshold_label": "Próg detekcji",
        "summary_mode_label": "Widok kluczowych 3 klatek",
        "benchmark_mode_label": "Tryb benchmarku",
        "benchmark_warmup_label": "Liczba iteracji warm-up",
        "benchmark_iterations_label": "Liczba iteracji pomiaru",
        "benchmark_title": "🔍 Benchmark modelu",
        "benchmark_warmup_msg": "🔧 Warm-up GPU/CPU...",
        "benchmark_measuring_msg": "⏱ Pomiar inference (bez renderowania)...",
        "benchmark_results_title": "### ✔ Wyniki benchmarku",
        "benchmark_avg_time": "Średni czas inference",
        "benchmark_fps": "Realny FPS modelu",
        "benchmark_total_frames": "Przetworzone klatki",
        "env_method_label": "Metoda środowiskowa:",
        "env_methods": ["KMeans (HSV)", "SegFormer (ADE20K)"],
        "num_frames_label": "Liczba klatek",
        "num_clusters_label": "Liczba klastrów",
        "loading_video": "Wczytywanie i przetwarzanie wideo...",
        "loading_model": "Ładowanie modelu...",
        "processing_frames": "Przetwarzanie klatek...",
        "processing_realtime": "Przetwarzanie wideo w czasie rzeczywistym...",
        "processing_segformer": "Przetwarzanie SegFormer...",
        "processing_video": "Przetwarzanie wideo...",
        "selected_frames_title": "Wybrane klatki z detekcją",
        "frame_caption": "Klatka {}",
        "download_csv_button": "📥 Pobierz CSV",
        "download_csv_filename": "detekcja_summary.csv",
        "stop_processing_button": "⏹️ Zatrzymaj przetwarzanie",
        "processing_stopped": "Przetwarzanie zatrzymane",
        "processing_time_label": "Czas przetwarzania",
        "real_processing_time_label": "Czas rzeczywistego przetwarzania",
        "total_time_label": "Czas całkowity (z renderowaniem)",
        "fps_label": "FPS",
        "processed_frames_label": "Przetworzone klatki",
        "found_objects_title": "Średnia liczba detekcji na klatkę",
        "detection_count_title": "Liczba detekcji",
        "frame_title": "Klatka {}",
        "clustering_caption": "Klasteryzacja/Segmentacja {}",
        "original_frame_caption": "Oryginalna klatka {}",
        "category_share_title": "Udział kategorii",
        "video_average_title": "Średnia całego wideo",
        "category_colors": {
            "Roślinność": (0, 255, 0),
            "Zabudowa": (255, 0, 0),
            "Droga": (128, 128, 128),
            "Inne": (200, 200, 200)
        }
    },
    "en": {
        "title": "📡 Automatic Object Detection and Aerial Video Analysis",
        "settings_header": "⚙️ Settings",
        "analysis_mode_label": "Analysis Mode:",
        "analysis_modes": ["Detection", "Environmental Analysis"],
        "upload_video_label": "Upload Video",
        "upload_video_types": ["mp4", "avi", "mov"],
        "model_version_label": "Model Version:",
        "model_versions": ["YOLOv5", "YOLOv8", "YOLOv10", "YOLOv11"],
        "model_size_label": "Model Size:",
        "model_sizes": ["n (nano)", "s (small)", "m (medium)", "l (large)", "x (extra large)"],
        "selected_model_info": "Selected model: **{}**",
        "detection_threshold_label": "Detection Threshold",
        "summary_mode_label": "View 3 Key Frames",
        "benchmark_mode_label": "Benchmark Mode",
        "benchmark_warmup_label": "Warm-up iterations",
        "benchmark_iterations_label": "Measurement iterations",
        "benchmark_title": "🔍 Model Benchmark",
        "benchmark_warmup_msg": "🔧 GPU/CPU Warm-up...",
        "benchmark_measuring_msg": "⏱ Measuring inference (no rendering)...",
        "benchmark_results_title": "### ✔ Benchmark Results",
        "benchmark_avg_time": "Average inference time",
        "benchmark_fps": "Real FPS",
        "benchmark_total_frames": "Processed frames",
        "env_method_label": "Environmental Method:",
        "env_methods": ["KMeans (HSV)", "SegFormer (ADE20K)"],
        "num_frames_label": "Number of Frames",
        "num_clusters_label": "Number of Clusters",
        "loading_video": "Loading and processing video...",
        "loading_model": "Loading model...",
        "processing_frames": "Processing frames...",
        "processing_realtime": "Processing video in real-time...",
        "processing_segformer": "Processing SegFormer...",
        "processing_video": "Processing video...",
        "selected_frames_title": "### Selected Frames with Detection",
        "frame_caption": "Frame {}",
        "download_csv_button": "📥 Download CSV",
        "download_csv_filename": "detection_summary.csv",
        "stop_processing_button": "⏹️ Stop Processing",
        "processing_stopped": "Processing stopped",
        "processing_time_label": "Processing Time",
        "real_processing_time_label": "Real Processing Time",
        "total_time_label": "Total Time (with rendering)",
        "fps_label": "FPS",
        "processed_frames_label": "Processed Frames",
        "found_objects_title": "Average Detections per Frame",
        "detection_count_title": "Detection Count",
        "frame_title": "### Frame {}",
        "clustering_caption": "Clustering/Segmentation {}",
        "original_frame_caption": "Original Frame {}",
        "category_share_title": "Category Distribution",
        "video_average_title": "### Video Average",
        "category_colors": {
            "Vegetation": (0, 255, 0),
            "Buildings": (255, 0, 0),
            "Road": (128, 128, 128),
            "Other": (200, 200, 200)
        }
    }
}

# ===================== KOLORY =====================
def get_category_colors(lang):
    category_colors = LANGUAGES[lang]["category_colors"]
    category_colors_bgr = {k: (v[2], v[1], v[0]) for k, v in category_colors.items()}
    return category_colors, category_colors_bgr

# ===================== SEGFORMER =====================
@st.cache_resource
def load_segformer():
    extractor = SegformerFeatureExtractor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    return extractor, model

# Expanded ADE20K labels for better aerial coverage
def get_ade20k_labels(lang):
    if lang == "pl":
        return {
            0: "Inne",      # wall (fallback)
            2: "Inne",      # sky -> mapped to other
            1: "Zabudowa",  # building
            21: "Inne",     # water -> mapped to other
            6: "Droga",     # road
            4: "Roślinność", # tree
            9: "Roślinność", # grass
            11: "Droga",     # sidewalk
            25: "Zabudowa",  # house
            26: "Inne",      # sea -> mapped to other
            60: "Inne",      # river -> mapped to other
            128: "Inne",     # lake -> mapped to other
            17: "Roślinność", # plant
            29: "Roślinność", # field
            48: "Zabudowa",  # skyscraper
            52: "Droga",     # path
            84: "Zabudowa",  # tower
        }
    else:  # en
        return {
            0: "Other",      # wall (fallback)
            2: "Other",      # sky -> mapped to other
            1: "Buildings",  # building
            21: "Other",     # water -> mapped to other
            6: "Road",       # road
            4: "Vegetation", # tree
            9: "Vegetation", # grass
            11: "Road",      # sidewalk
            25: "Buildings", # house
            26: "Other",     # sea -> mapped to other
            60: "Other",     # river -> mapped to other
            128: "Other",    # lake -> mapped to other
            17: "Vegetation",# plant
            29: "Vegetation",# field
            48: "Buildings", # skyscraper
            52: "Road",      # path
            84: "Buildings", # tower
        }

# ===================== FUNKCJE =====================
def assign_cluster_labels(kmeans, lang):
    labels = []
    for h, s, v in kmeans.cluster_centers_:
        if h < 50 and s > 50:
            labels.append("Roślinność" if lang == "pl" else "Vegetation")
        elif v < 80:
            labels.append("Zabudowa" if lang == "pl" else "Buildings")
        else:
            labels.append("Inne" if lang == "pl" else "Other")
    return labels

def analyze_environment(video_path, num_frames=5, n_clusters=4, lang="pl"):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = np.linspace(0, total - 1, num_frames, dtype=int)
    results, global_counts = [], {}
    progress = st.progress(0)
    category_colors, category_colors_bgr = get_category_colors(lang)
    for i, idx in enumerate(frame_idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        flat = hsv.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(flat)
        labels = assign_cluster_labels(kmeans, lang)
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

def analyze_segformer(video_path, num_frames=5, lang="pl"):
    extractor, model = load_segformer()
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = np.linspace(0, total - 1, num_frames, dtype=int)
    results, global_counts = [], Counter()
    progress = st.progress(0)
    category_colors, category_colors_bgr = get_category_colors(lang)
    ade20k_labels = get_ade20k_labels(lang)

    for i, idx in enumerate(frame_idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: continue

        h_orig, w_orig = frame.shape[:2]
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = extractor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        seg = outputs.logits.argmax(dim=1)[0].cpu().numpy()
        seg_resized = cv2.resize(seg, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

        if seg_resized.shape != (h_orig, w_orig):
            seg_resized = cv2.resize(seg_resized, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

        other_category = "Inne" if lang == "pl" else "Other"
        seg_frame = np.full_like(frame, category_colors_bgr[other_category])

        frame_counts = Counter()
        for label_id, label_name in ade20k_labels.items():
            mask = (seg_resized == label_id)
            cnt = mask.sum()
            if cnt > 0:
                color = category_colors_bgr[label_name]
                seg_frame[mask] = color
                frame_counts[label_name] += cnt
                global_counts[label_name] += cnt

        inne_mask = np.all(seg_frame == category_colors_bgr[other_category], axis=2)
        inne_cnt = inne_mask.sum()
        if inne_cnt > 0:
            frame_counts[other_category] += inne_cnt
            global_counts[other_category] += inne_cnt

        total_cnt = sum(frame_counts.values())
        frame_pct = {k: v / total_cnt * 100 for k, v in frame_counts.items()} if total_cnt > 0 else {}
        processed_rgb = cv2.cvtColor(seg_frame, cv2.COLOR_BGR2RGB)
        raw_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results.append((processed_rgb, raw_frame, frame_pct, list(ade20k_labels.values()) + [other_category]))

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

def generate_csv_data(model_name, conf_thres, frame_count, processing_duration, total_duration, uniq, counts_over, lang):
    """Pomocnicza funkcja do generowania danych CSV"""
    fps_avg = frame_count / processing_duration if processing_duration > 0 else 0
    
    obj_col = "Obiekt" if lang == "pl" else "Object"
    count_col = "Liczba" if lang == "pl" else "Count"
    df_objects = pd.DataFrame(list(uniq.items()), columns=[obj_col, count_col])
    
    frame_col = "Klatka" if lang == "pl" else "Frame"
    detections_col = "Liczba detekcji" if lang == "pl" else "Detections"
    df_frames = pd.DataFrame({
        frame_col: range(1, len(counts_over) + 1),
        detections_col: counts_over
    })
    
    csv_header = f"model;threshold;total_frames;processing_time;total_time;avg_fps\n{model_name};{conf_thres};{frame_count};{processing_duration:.2f};{total_duration:.2f};{fps_avg:.2f}\n\n"
    csv_objects = f"=== {obj_col} Summary ===\n{df_objects.to_csv(index=False)}\n\n"
    csv_frames = f"=== {detections_col} per Frame ===\n{df_frames.to_csv(index=False)}"
    return csv_header + csv_objects + csv_frames


def detect_objects_realtime(video_path, model, conf_thres, model_name, lang="pl"):
    cap = cv2.VideoCapture(video_path)
    counts_over = []
    uniq = Counter()
    placeholder = st.empty()
    start_time = time.time()
    processing_time_total = 0.0  # Czas rzeczywistego przetwarzania (bez sleepów i renderowania)
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Mierzenie czasu rzeczywistego przetwarzania
        process_start = time.time()
        results = model(frame, conf=conf_thres)
        detections = results[0].boxes.cls.cpu().numpy().astype(int)
        names = [model.names[c] for c in detections]
        counts_over.append(len(names))
        uniq.update(names)
        img = results[0].plot()
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        processing_time_total += time.time() - process_start
        
        frame_count += 1
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        fps_processing = frame_count / processing_time_total if processing_time_total > 0 else 0

        with placeholder.container():
            st.image(img_rgb, use_container_width=True)
            # Pokazujemy oba czasy - rzeczywisty czas przetwarzania i czas całkowity
            col_time1, col_time2, col_time3, col_time4 = st.columns(4)
            with col_time1: 
                st.metric(LANGUAGES[lang]["real_processing_time_label"], f"{processing_time_total:.2f}s")
            with col_time2: 
                st.metric(LANGUAGES[lang]["total_time_label"], f"{elapsed_time:.2f}s")
            with col_time3: 
                st.metric(LANGUAGES[lang]["fps_label"], f"{fps_processing:.1f}")
            with col_time4: 
                st.metric(LANGUAGES[lang]["processed_frames_label"], frame_count)
            col1, col2 = st.columns([1, 1])
            with col1:
                fig1, ax1 = plt.subplots(figsize=(4, 3))
                if uniq:
                    normalized_values = [count / frame_count for count in uniq.values()]
                    ax1.bar(uniq.keys(), normalized_values, color="skyblue")
                    ax1.set_title(LANGUAGES[lang]["found_objects_title"], fontsize=10)
                    ax1.tick_params(axis='x', rotation=45, labelsize=8)
                    ax1.tick_params(axis='y', labelsize=8)
                st.pyplot(fig1)
            with col2:
                fig2, ax2 = plt.subplots(figsize=(4, 3))
                ax2.plot(counts_over, color="orange")
                ax2.set_title(LANGUAGES[lang]["detection_count_title"], fontsize=10)
                ax2.tick_params(axis='x', labelsize=8)
                ax2.tick_params(axis='y', labelsize=8)
                st.pyplot(fig2)
        
        time.sleep(0.1)
    
    cap.release()
    
    # Finalne przygotowanie danych CSV
    processing_duration = processing_time_total
    total_duration = time.time() - start_time
    csv = generate_csv_data(
        model_name, conf_thres, frame_count, processing_duration, 
        total_duration, uniq, counts_over, lang
    )
    
    return csv

def benchmark_model(video_path, model, conf_thres, model_name, lang="pl"):
    """Funkcja benchmarku - przetwarza cały film, pokazuje 3 kluczowe klatki i mierzy czasy"""
    st.write(f"### {LANGUAGES[lang]['benchmark_title']}: `{model_name}`")
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    video_duration = total_frames / fps_video if fps_video > 0 else 0
    
    # Indeksy kluczowych klatek do wyświetlenia
    key_frame_idxs = [int(total_frames*0.25), int(total_frames*0.5), int(total_frames*0.75)]
    key_frames = {}  # Przechowaj klatki do wyświetlenia
    
    processing_time_total = 0.0  # Czas rzeczywistego przetwarzania (tylko inference)
    frame_count = 0
    
    progress = st.progress(0)
    
    # Przetwarzaj cały film
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mierz tylko czysty czas inference (bez renderowania)
        process_start = time.time()
        results = model(frame, conf=conf_thres, verbose=False)
        processing_time_total += time.time() - process_start
        
        # Zapisz kluczowe klatki do wyświetlenia (renderuj tylko te 3)
        if frame_count in key_frame_idxs:
            img = results[0].plot()
            key_frames[frame_count] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        frame_count += 1
        progress.progress(frame_count / total_frames)
    
    cap.release()
    progress.empty()
    
    processing_time = processing_time_total
    fps_processing = frame_count / processing_time if processing_time > 0 else 0
    avg_time_per_frame = processing_time / frame_count if frame_count > 0 else 0
    
    # Wyświetl 3 kluczowe klatki
    if key_frames:
        st.markdown(LANGUAGES[lang]["selected_frames_title"])
        cols = st.columns(len(key_frames))
        for i, (idx, img) in enumerate(sorted(key_frames.items())):
            with cols[i]:
                st.image(img, caption=LANGUAGES[lang]["frame_caption"].format(i+1), use_container_width=True)
    
    # Wyświetl wyniki czasów
    st.success(LANGUAGES[lang]['benchmark_results_title'])
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(LANGUAGES[lang]["real_processing_time_label"], f"{processing_time:.2f} s")
    with col2:
        st.metric(LANGUAGES[lang]["fps_label"], f"{fps_processing:.2f}")
    with col3:
        st.metric("Średni czas na klatkę" if lang == "pl" else "Avg time per frame", f"{avg_time_per_frame*1000:.2f} ms")
    
    return {
        'processing_time': processing_time,
        'fps': fps_processing,
        'avg_time_per_frame': avg_time_per_frame
    }

def detect_objects_summary(video_path, model, conf_thres, model_name, lang="pl"):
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
    df = pd.DataFrame(list(summary.items()), columns=["Obiekt" if lang == "pl" else "Object", "Liczba" if lang == "pl" else "Count"])
    csv = f"model;threshold;time\n{model_name};{conf_thres};{duration:.2f}\n" + df.to_csv(index=False)
    return frames, csv

# ===================== UI =====================
st.set_page_config(layout="wide")

# Language selection
with st.sidebar:
    lang = st.selectbox("Language / Język", ["English", "Polski"], format_func=lambda x: x)
    lang_code = "en" if lang == "English" else "pl"

st.title(LANGUAGES[lang_code]["title"])

with st.sidebar:
    st.header(LANGUAGES[lang_code]["settings_header"])
    mode = st.radio(LANGUAGES[lang_code]["analysis_mode_label"], LANGUAGES[lang_code]["analysis_modes"])
    fi = st.file_uploader(LANGUAGES[lang_code]["upload_video_label"], type=LANGUAGES[lang_code]["upload_video_types"])

    if mode == LANGUAGES[lang_code]["analysis_modes"][0]:  # Detection
        model_version = st.selectbox(LANGUAGES[lang_code]["model_version_label"], LANGUAGES[lang_code]["model_versions"])
        model_size = st.selectbox(LANGUAGES[lang_code]["model_size_label"], LANGUAGES[lang_code]["model_sizes"])
        version_number = model_version.lower().replace("yolo", "")
        model_sel = f"yolo{version_number}{model_size[0]}"
        st.info(LANGUAGES[lang_code]["selected_model_info"].format(model_sel))
        conf = st.slider(LANGUAGES[lang_code]["detection_threshold_label"], 0.1, 1.0, 0.25, 0.05)
        summary_mode = st.checkbox(LANGUAGES[lang_code]["summary_mode_label"], value=False)
        benchmark_mode = st.checkbox(LANGUAGES[lang_code]["benchmark_mode_label"], value=False)

    if mode == LANGUAGES[lang_code]["analysis_modes"][1]:  # Environmental Analysis
        env_method = st.selectbox(LANGUAGES[lang_code]["env_method_label"], LANGUAGES[lang_code]["env_methods"])
        num_f = st.slider(LANGUAGES[lang_code]["num_frames_label"], 3, 30, 5)
        if env_method == LANGUAGES[lang_code]["env_methods"][0]:  # KMeans
            ncl = st.slider(LANGUAGES[lang_code]["num_clusters_label"], 3, 8, 4)
        else:
            ncl = None

if fi:
    with st.spinner(LANGUAGES[lang_code]["loading_video"]):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(fi.read())
            path = tmp.name

    if mode == LANGUAGES[lang_code]["analysis_modes"][0]:  # Detection
        with st.spinner(LANGUAGES[lang_code]["loading_model"]):
            model = YOLO(f"{model_sel}.pt")
        
        if benchmark_mode:
            # Tryb benchmarku - 3 kluczowe klatki z czasami przetwarzania
            benchmark_model(path, model, conf, model_sel, lang_code)
        elif summary_mode:
            # Tryb summary
            with st.spinner(LANGUAGES[lang_code]["processing_frames"]):
                frames, csv = detect_objects_summary(path, model, conf, model_sel, lang_code)
            st.markdown(LANGUAGES[lang_code]["selected_frames_title"])
            cols = st.columns(len(frames))
            for i, img in enumerate(frames):
                with cols[i]:
                    st.image(img, caption=LANGUAGES[lang_code]["frame_caption"].format(i+1), use_container_width=True)
            st.download_button(LANGUAGES[lang_code]["download_csv_button"], csv, file_name=LANGUAGES[lang_code]["download_csv_filename"])
        else:
            # Tryb realtime
            with st.spinner(LANGUAGES[lang_code]["processing_realtime"]):
                csv = detect_objects_realtime(path, model, conf, model_sel, lang_code)
            st.download_button(LANGUAGES[lang_code]["download_csv_button"], csv, file_name=LANGUAGES[lang_code]["download_csv_filename"])

    else:  # Environmental Analysis
        if env_method == LANGUAGES[lang_code]["env_methods"][0]:  # KMeans
            with st.spinner(LANGUAGES[lang_code]["processing_video"]):
                frames, glob = analyze_environment(path, num_f, ncl, lang_code)
        else:  # SegFormer
            with st.spinner(LANGUAGES[lang_code]["processing_segformer"]):
                frames, glob = analyze_segformer(path, num_f, lang_code)

        for i, (processed_img, raw_img, pct, labels) in enumerate(frames):
            with st.container():
                st.markdown(LANGUAGES[lang_code]["frame_title"].format(i+1))
                col_left, col_center, col_right = st.columns([1, 1, 1])
                with col_left:
                    st.image(processed_img, caption=LANGUAGES[lang_code]["clustering_caption"].format(i+1), use_container_width=True)
                with col_center:
                    st.image(raw_img, caption=LANGUAGES[lang_code]["original_frame_caption"].format(i+1), use_container_width=True)
                with col_right:
                    fig, ax = plt.subplots(figsize=(4, 4))
                    if pct:
                        lbl, val = zip(*pct.items())
                        col = [np.array(get_category_colors(lang_code)[0].get(l, (128,128,128)))/255.0 for l in lbl]
                        wedges, texts, autotexts = ax.pie(val, labels=None, autopct="%1.1f%%",
                                                          colors=col, textprops={'fontsize': 8})
                        ax.legend(wedges, lbl, loc="lower center", bbox_to_anchor=(0.5, -0.15),
                                  ncol=2, fontsize=8, frameon=False)
                        ax.set_title(LANGUAGES[lang_code]["category_share_title"], fontsize=9)
                    st.pyplot(fig)

        st.markdown(LANGUAGES[lang_code]["video_average_title"])
        col = st.columns([1, 2, 1])
        with col[1]:
            fig, ax = plt.subplots(figsize=(4, 4))
            if glob:
                lbl, val = zip(*glob.items())
                col = [np.array(get_category_colors(lang_code)[0].get(l, (128,128,128)))/255.0 for l in lbl]
                wedges, texts, autotexts = ax.pie(val, labels=None, autopct="%1.1f%%",
                                                  colors=col, textprops={'fontsize': 8})
                ax.legend(wedges, lbl, loc="lower center", bbox_to_anchor=(0.5, -0.15),
                          ncol=2, fontsize=8, frameon=False)
                ax.set_title(LANGUAGES[lang_code]["video_average_title"], fontsize=10)
            st.pyplot(fig)

    os.remove(path)