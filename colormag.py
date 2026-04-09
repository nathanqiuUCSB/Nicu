import cv2
import numpy as np
from scipy.signal import butter, filtfilt
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarkerOptions, RunningMode
from collections import deque

# -----------------------------
# CONFIG
# -----------------------------
BUFFER_SIZE = 150
FPS = 30
MODEL_PATH = "face_landmarker.task"

# Panel layout
CAM_W, CAM_H = 640, 480
PANEL_W = 400
TOTAL_W = CAM_W + PANEL_W
TOTAL_H = CAM_H

# Colors (BGR)
C_BG        = (15, 15, 20)
C_ACCENT    = (0, 200, 120)
C_RED       = (60, 60, 220)
C_YELLOW    = (0, 200, 220)
C_WHITE     = (240, 240, 240)
C_GRAY      = (80, 80, 90)
C_DARK      = (30, 30, 38)
C_BLUE      = (200, 120, 40)

# -----------------------------
# DSP helpers
# -----------------------------
def bandpass_filter(signal, low=0.8, high=3.0, fs=30):
    nyquist = 0.5 * fs
    b, a = butter(3, [low / nyquist, high / nyquist], btype='band')
    return filtfilt(b, a, signal)

def compute_pos(rgb_signals):
    rgb = np.array(rgb_signals)
    mean_rgb = np.mean(rgb, axis=0)
    norm = rgb / mean_rgb - 1
    X = norm[:, 0] - norm[:, 1]
    Y = norm[:, 0] + norm[:, 1] - 2 * norm[:, 2]
    std_X, std_Y = np.std(X), np.std(Y)
    if std_Y == 0:
        return X
    return X + (std_X / std_Y) * Y

def compute_bpm_and_spectrum(signal, fs=30):
    N = len(signal)
    padded = np.pad(signal, (0, N * 3))
    freqs = np.fft.fftfreq(len(padded), d=1 / fs)
    fft_vals = np.abs(np.fft.fft(padded))
    mask = (freqs > 0.8) & (freqs < 3.0)
    masked_freqs = freqs[mask]
    masked_vals  = fft_vals[mask]
    if len(masked_vals) == 0:
        return None, None, None
    peak_idx = np.argmax(masked_vals)
    if 0 < peak_idx < len(masked_vals) - 1:
        a_, b_, g_ = masked_vals[peak_idx-1], masked_vals[peak_idx], masked_vals[peak_idx+1]
        denom = a_ - 2*b_ + g_
        offset = (0.5*(a_-g_)/denom) if denom != 0 else 0.0
        peak_freq = masked_freqs[peak_idx] + offset*(masked_freqs[1]-masked_freqs[0])
    else:
        peak_freq = masked_freqs[peak_idx]
    return peak_freq * 60, masked_freqs * 60, masked_vals

# -----------------------------
# Drawing helpers
# -----------------------------
def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    if thickness == -1:
        cv2.rectangle(img, (x1+radius, y1), (x2-radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1+radius), (x2, y2-radius), color, -1)
        for cx, cy in [(x1+radius, y1+radius),(x2-radius, y1+radius),
                       (x1+radius, y2-radius),(x2-radius, y2-radius)]:
            cv2.circle(img, (cx, cy), radius, color, -1)
    else:
        cv2.rectangle(img, (x1+radius, y1), (x2-radius, y2), color, thickness)
        cv2.rectangle(img, (x1, y1+radius), (x2, y2-radius), color, thickness)

def draw_label(img, text, x, y, color=C_GRAY, scale=0.42, thickness=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def draw_waveform(panel, signal, box, color, label, step_label=""):
    x1, y1, x2, y2 = box
    draw_rounded_rect(panel, (x1, y1), (x2, y2), C_DARK, radius=6)
    draw_label(panel, label, x1+8, y1+14, C_WHITE, scale=0.38)
    if step_label:
        draw_label(panel, step_label, x2-55, y1+14, C_ACCENT, scale=0.35)
    if signal is None or len(signal) < 2:
        draw_label(panel, "waiting for data...", x1+8, (y1+y2)//2, C_GRAY)
        return
    sig = np.array(signal, dtype=float)
    mn, mx = sig.min(), sig.max()
    rng = mx - mn if mx != mn else 1.0
    pw = x2 - x1 - 16
    ph = y2 - y1 - 24
    pts = []
    for i, v in enumerate(sig):
        px = x1 + 8 + int(i / (max(len(sig)-1, 1)) * pw)
        py = y2 - 8 - int((v - mn) / rng * ph)
        pts.append((px, py))
    for i in range(len(pts)-1):
        cv2.line(panel, pts[i], pts[i+1], color, 1, cv2.LINE_AA)
    # Highlight latest point
    cv2.circle(panel, pts[-1], 3, C_WHITE, -1)

def draw_spectrum(panel, bpm_freqs, fft_vals, peak_bpm, box):
    x1, y1, x2, y2 = box
    draw_rounded_rect(panel, (x1, y1), (x2, y2), C_DARK, radius=6)
    draw_label(panel, "FREQUENCY SPECTRUM (FFT)", x1+8, y1+14, C_WHITE, scale=0.38)
    draw_label(panel, "STEP 4", x2-55, y1+14, C_ACCENT, scale=0.35)
    if bpm_freqs is None:
        draw_label(panel, "waiting for data...", x1+8, (y1+y2)//2, C_GRAY)
        return
    pw = x2 - x1 - 16
    ph = y2 - y1 - 30
    mx_val = fft_vals.max() if fft_vals.max() > 0 else 1.0
    # BPM axis ticks
    for bpm_tick in [60, 80, 100, 120, 140, 160]:
        tx = x1 + 8 + int((bpm_tick - 48) / (180 - 48) * pw)
        if x1+8 <= tx <= x2-8:
            cv2.line(panel, (tx, y2-8), (tx, y2-12), C_GRAY, 1)
            draw_label(panel, str(bpm_tick), tx-8, y2-1, C_GRAY, scale=0.3)
    # Bars
    bar_w = max(1, pw // len(fft_vals))
    for i, (freq, val) in enumerate(zip(bpm_freqs, fft_vals)):
        bx = x1 + 8 + int((freq - 48) / (180 - 48) * pw)
        bh = int((val / mx_val) * ph)
        is_peak = peak_bpm and abs(freq - peak_bpm) < 3
        color = C_RED if is_peak else C_BLUE
        cv2.rectangle(panel, (bx, y2-8-bh), (bx+bar_w, y2-8), color, -1)
    # Peak line + label
    if peak_bpm:
        px = x1 + 8 + int((peak_bpm - 48) / (180 - 48) * pw)
        cv2.line(panel, (px, y1+20), (px, y2-8), C_RED, 1, cv2.LINE_AA)
        draw_label(panel, f"{int(peak_bpm)} BPM", px-14, y1+30, C_RED, scale=0.38)

def draw_bpm_gauge(panel, bpm, box):
    x1, y1, x2, y2 = box
    draw_rounded_rect(panel, (x1, y1), (x2, y2), C_DARK, radius=6)
    cx, cy = (x1+x2)//2, (y1+y2)//2 + 10
    r = min((x2-x1), (y2-y1))//2 - 10
    # Arc background
    cv2.ellipse(panel, (cx, cy), (r, r), 0, 210, 330, C_GRAY, 3)
    if bpm:
        fraction = np.clip((bpm - 48) / (180 - 48), 0, 1)
        end_angle = 210 + int(fraction * 300) - 360
        end_angle = end_angle if end_angle >= 0 else end_angle + 360
        cv2.ellipse(panel, (cx, cy), (r, r), 0, 210, 210+int(fraction*300), C_RED, 4)
        cv2.putText(panel, f"{int(bpm)}", (cx-28, cy+8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, C_WHITE, 2, cv2.LINE_AA)
        cv2.putText(panel, "BPM", (cx-16, cy+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_ACCENT, 1, cv2.LINE_AA)
    else:
        draw_label(panel, "---", cx-12, cy+8, C_GRAY, scale=0.9)

def draw_rgb_bars(panel, rgb_buffer, box):
    x1, y1, x2, y2 = box
    draw_rounded_rect(panel, (x1, y1), (x2, y2), C_DARK, radius=6)
    draw_label(panel, "RAW RGB  (forehead avg)", x1+8, y1+14, C_WHITE, scale=0.38)
    draw_label(panel, "STEP 1", x2-55, y1+14, C_ACCENT, scale=0.35)
    if not rgb_buffer:
        draw_label(panel, "waiting for data...", x1+8, (y1+y2)//2, C_GRAY)
        return
    pw = x2 - x1 - 16
    ph = (y2 - y1 - 24) // 3
    rgb_arr = np.array(rgb_buffer)
    labels = ['R', 'G', 'B']
    colors = [(60,60,220),(60,180,60),(200,80,40)]
    for ch in range(3):
        sig = rgb_arr[:, ch]
        mn, mx = sig.min(), sig.max()
        rng = mx - mn if mx != mn else 1.0
        oy = y1 + 20 + ch * ph
        pts = []
        for i, v in enumerate(sig):
            px = x1 + 8 + int(i/(max(len(sig)-1, 1))*pw)
            py = oy + ph - 4 - int((v-mn)/rng*(ph-8))
            pts.append((px, py))
        for i in range(len(pts)-1):
            cv2.line(panel, pts[i], pts[i+1], colors[ch], 1, cv2.LINE_AA)
        draw_label(panel, labels[ch], x1+1, oy+ph//2+4, colors[ch], scale=0.35)

# -----------------------------
# MediaPipe setup
# -----------------------------
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.FaceLandmarker.create_from_options(options)

# -----------------------------
# State
# -----------------------------
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

rgb_buffer   = []
bpm_history  = deque(maxlen=10)
pos_history  = deque(maxlen=BUFFER_SIZE)
filt_history = deque(maxlen=BUFFER_SIZE)
timestamp_ms = 0
current_bpm  = None
bpm_freqs_cache = None
fft_vals_cache  = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (CAM_W, CAM_H))
    h, w = CAM_H, CAM_W

    # Build side panel
    panel = np.full((TOTAL_H, PANEL_W, 3), C_BG, dtype=np.uint8)

    # ── Header ──────────────────────────────────────────────
    draw_rounded_rect(panel, (8, 6), (PANEL_W-8, 36), (25, 25, 32), radius=6)
    cv2.putText(panel, "HEART RATE  MONITOR", (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_ACCENT, 1, cv2.LINE_AA)

    # ── MediaPipe face detection ─────────────────────────────
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results   = detector.detect_for_video(mp_image, timestamp_ms)
    timestamp_ms += int(1000 / FPS)

    face_detected = False
    if results.face_landmarks:
        face = results.face_landmarks[0]
        face_detected = True

        pts = [10, 338, 297, 332, 284]
        xs = [int(face[p].x * w) for p in pts]
        ys = [int(face[p].y * h) for p in pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        roi = frame[y1:y2, x1:x2]

        if roi.size > 0:
            avg_color = np.mean(roi.reshape(-1, 3), axis=0)
            rgb_buffer.append(avg_color)
            if len(rgb_buffer) > BUFFER_SIZE:
                rgb_buffer.pop(0)

        # Draw ROI on camera feed
        cv2.rectangle(frame, (x1, y1), (x2, y2), C_ACCENT[::-1], 2)
        draw_label(frame, "ROI", x1+4, y1-6, C_ACCENT[::-1], scale=0.45)

    # ── Signal processing ────────────────────────────────────
    if len(rgb_buffer) >= BUFFER_SIZE:
        pos_signal = compute_pos(rgb_buffer)
        pos_history.clear()
        pos_history.extend(pos_signal)

        filtered = bandpass_filter(pos_signal, fs=FPS)
        filt_history.clear()
        filt_history.extend(filtered)

        raw_bpm, bpm_freqs_cache, fft_vals_cache = compute_bpm_and_spectrum(filtered, fs=FPS)
        if raw_bpm:
            bpm_history.append(raw_bpm)
            current_bpm = np.mean(bpm_history)

    # ── Panel layout (5 sections) ────────────────────────────
    PAD = 8
    sections = [
        (42,  118),   # RGB bars
        (122, 188),   # POS signal
        (192, 258),   # Filtered signal
        (262, 328),   # FFT spectrum
        (332, 470),   # BPM gauge
    ]

    draw_rgb_bars(panel, rgb_buffer,
                  (PAD, sections[0][0], PANEL_W-PAD, sections[0][1]))

    draw_waveform(panel, list(pos_history),
                  (PAD, sections[1][0], PANEL_W-PAD, sections[1][1]),
                  C_YELLOW, "POS SIGNAL  (skin tone removed)", "STEP 2")

    draw_waveform(panel, list(filt_history),
                  (PAD, sections[2][0], PANEL_W-PAD, sections[2][1]),
                  C_ACCENT, "BANDPASS FILTERED  (48–180 BPM)", "STEP 3")

    draw_spectrum(panel, bpm_freqs_cache, fft_vals_cache, current_bpm,
                  (PAD, sections[3][0], PANEL_W-PAD, sections[3][1]))

    draw_bpm_gauge(panel, current_bpm,
                   (PAD, sections[4][0], PANEL_W-PAD, sections[4][1]))

    # ── Calibration overlay on camera feed ──────────────────
    if len(rgb_buffer) < BUFFER_SIZE:
        progress = int((len(rgb_buffer) / BUFFER_SIZE) * (CAM_W - 60))
        cv2.rectangle(frame, (30, CAM_H-40), (CAM_W-30, CAM_H-20), (40,40,40), -1)
        cv2.rectangle(frame, (30, CAM_H-40), (30+progress, CAM_H-20), C_ACCENT[::-1], -1)
        draw_label(frame, f"Calibrating... {int(len(rgb_buffer)/BUFFER_SIZE*100)}%",
                   30, CAM_H-46, C_ACCENT[::-1], scale=0.5)

    if not face_detected:
        draw_label(frame, "No face detected", 20, 30, (0,0,200), scale=0.7, thickness=2)

    # ── Stitch camera + panel ────────────────────────────────
    canvas = np.full((TOTAL_H, TOTAL_W, 3), C_BG, dtype=np.uint8)
    canvas[:, :CAM_W] = frame
    canvas[:, CAM_W:] = panel

    # Divider line
    cv2.line(canvas, (CAM_W, 0), (CAM_W, TOTAL_H), C_GRAY, 1)

    cv2.imshow("Heart Rate Monitor", canvas)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()