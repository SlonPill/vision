# fall_falldet_recorder.py
import os, time, math, json, datetime
import cv2
import numpy as np
from collections import deque, defaultdict
from ultralytics import YOLO

# ------------- НАСТРОЙКИ -------------
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'                 # без GPU, чтобы не зависало
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'

RTSP_URL   = "rtsp://admin:05010108Zz@10.186.77.65:554"  # rtsp://user:pass@ip:554/... ; пусто — встроенная камера
WEIGHTS    = "yolo11n-pose.pt"
SAVE_DIR   = "falls"          # куда писать клипы
PRE_SEC    = 5                # секунд до события
POST_SEC   = 7                # секунд после события
TARGET_W   = 0                # 0 = без ресайза; иначе ширина, высота подстроится
DRAW_FPS   = True

# Пороговая логика (подбирайте на своей сцене):
RATIO_THR_NORM   = 1.6        # (w/h)/baseline_ratio — горизонтальность
ANGLE_THR_DEG    = 45.0       # угол торса к вертикали - baseline_angle
FALL_SPEED_FR    = 12         # за сколько кадров смена стоя->лежа
LIE_CONFIRM_FR   = 18         # удержание "лежа" для подтверждения события
VEL_THR          = 3.0        # пикс/кадр вниз для центра бедра (подберите под разрешение)
# -------------------------------------

# --------- утилиты ---------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def now_str():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def resize_keep(frame, target_w):
    if not target_w or frame.shape[1] == target_w: return frame
    h, w = frame.shape[:2]
    nh = int(h * (target_w / w))
    return cv2.resize(frame, (target_w, nh), interpolation=cv2.INTER_AREA)

# --------- простейший IoU-трекер ---------
class SimpleTracker:
    def __init__(self, iou_thr=0.3, ttl=30):
        self.iou_thr = iou_thr
        self.ttl = ttl
        self.next_id = 1
        self.tracks = {}  # id -> {'box':(x1,y1,x2,y2),'lost':0}

    @staticmethod
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
        iw = max(0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        if inter <= 0: return 0.0
        area_a = (ax2-ax1)*(ay2-ay1); area_b = (bx2-bx1)*(by2-by1)
        return inter / (area_a + area_b - inter + 1e-6)

    def update(self, boxes):
        assigned = {}
        # матчинг по IoU
        for bi, b in enumerate(boxes):
            best_id, best_iou = None, 0.0
            for tid, tr in self.tracks.items():
                i = self.iou(b, tr['box'])
                if i > best_iou:
                    best_id, best_iou = tid, i
            if best_iou >= self.iou_thr:
                assigned[bi] = best_id

        used = set(assigned.values())
        for bi, b in enumerate(boxes):
            if bi not in assigned:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {'box': b, 'lost': 0}
                assigned[bi] = tid

        seen = set(assigned.values())
        for tid in list(self.tracks.keys()):
            if tid not in seen:
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] > self.ttl:
                    del self.tracks[tid]

        for bi, tid in assigned.items():
            self.tracks[tid] = {'box': boxes[bi], 'lost': 0}
        return [assigned[bi] for bi in range(len(boxes))]

# --------- состояния и признаки ---------
class PersonState:
    def __init__(self):
        self.state = 'standing'
        self.last_change = 0
        self.fall_reported = False
        self.ema_ratio = None
        self.ema_angle = None
        self.prev_hip_y = None
        self.vel_hist = deque(maxlen=30)
        self.ratio_hist = deque(maxlen=30)
        self.angle_hist = deque(maxlen=30)
        self.event_active = False  # идёт запись клипа

def torso_angle(kp):
    # keypoints (COCO): 0 nose, 5/6 shoulders, 11/12 hips, 15/16 ankles
    def ok(i): return np.isfinite(kp[i,0]) and np.isfinite(kp[i,1])
    if ok(0) and ok(15) and ok(16):
        v = ((kp[15] + kp[16]) / 2) - kp[0]
    elif ok(5) and ok(6) and ok(11) and ok(12):
        v = ((kp[11] + kp[12]) / 2) - ((kp[5] + kp[6]) / 2)
    else:
        return None
    dx, dy = float(abs(v[0])), float(abs(v[1]))
    return math.degrees(math.atan2(dx, dy + 1e-6))  # угол к вертикали

def hip_center(kp):
    if np.isfinite(kp[11,0]) and np.isfinite(kp[12,0]):
        return ((kp[11] + kp[12]) / 2.0).copy()
    return None

# --------- запись клипов (пре/пост) ---------
class ClipRecorder:
    def __init__(self, save_dir, pre_frames_max):
        ensure_dir(save_dir)
        self.save_dir = save_dir
        self.pre_buf = deque(maxlen=pre_frames_max)  # (frame)
        self.recorders = {}  # tid -> {'w':VideoWriter,'end_ts':float}

    def update_pre(self, frame):
        self.pre_buf.append(frame.copy())

    def start(self, tid, frame, fps):
        if tid in self.recorders:  # уже пишем
            self.recorders[tid]['end_ts'] = time.time() + POST_SEC
            self.recorders[tid]['fps'] = fps
            return
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        path = os.path.join(self.save_dir, f"{now_str()}_id{tid}.mp4")
        wr = cv2.VideoWriter(path, fourcc, max(fps, 1.0), (w, h))
        # дописать пре-буфер
        for f in list(self.pre_buf):
            wr.write(f)
        self.recorders[tid] = {'w': wr, 'end_ts': time.time() + POST_SEC, 'path': path, 'fps': fps}

    def write(self, tid, frame):
        rec = self.recorders.get(tid)
        if not rec: return
        rec['w'].write(frame)
        # авто-стоп по времени
        if time.time() > rec['end_ts']:
            rec['w'].release()
            del self.recorders[tid]

    def bump_post(self, tid):
        if tid in self.recorders:
            self.recorders[tid]['end_ts'] = time.time() + POST_SEC

    def close_all(self):
        for rec in list(self.recorders.values()):
            rec['w'].release()
        self.recorders.clear()

# --------- основной детектор ---------
class FallDetector:
    def __init__(self):
        self.model = YOLO(WEIGHTS)                # pose
        self.tracker = SimpleTracker()
        self.states = {}                          # id -> PersonState
        self.frame_i = 0
        self.fps_est = 0.0
        self.last_ts = time.time()
        ensure_dir(SAVE_DIR)
        self.logger = open(os.path.join(SAVE_DIR, "falls.jsonl"), "a", buffering=1)
        self.recorder = None  # инициализируем позже, когда узнаем fps

    def log_event(self, tid, norm_ratio, norm_angle):
        payload = {
            "ts": datetime.datetime.now().isoformat(),
            "id": int(tid),
            "frame": int(self.frame_i),
            "norm_ratio": float(norm_ratio),
            "norm_angle": float(norm_angle)
        }
        self.logger.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def step(self, frame):
        self.frame_i += 1
        # оценка FPS
        now = time.time()
        dt = now - self.last_ts
        if dt > 0:
            inst = 1.0 / dt
            self.fps_est = 0.9 * self.fps_est + 0.1 * inst if self.fps_est else inst
        self.last_ts = now

        if self.recorder is None:
            pre_frames = int(PRE_SEC * (self.fps_est or 25))
            self.recorder = ClipRecorder(SAVE_DIR, max(pre_frames, 1))

        # инференс только по классу "person"
        r = self.model(frame, device='cpu', classes=[0], verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0,4))
        kps   = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None

        # пополняем пре-буфер
        self.recorder.update_pre(frame)

        ids = self.tracker.update([tuple(map(float, b)) for b in boxes])

        for i, b in enumerate(boxes):
            x1,y1,x2,y2 = b; w,h = x2-x1, y2-y1
            if w <= 0 or h <= 0: continue
            aspect = float(w/h)
            tid = ids[i]
            st = self.states.get(tid)
            if st is None:
                st = PersonState(); self.states[tid] = st

            ang = None
            if kps is not None and i < len(kps):
                ang = torso_angle(kps[i])

            looks_standing = (aspect < 1.2) if ang is None else (ang < 20.0)
            if looks_standing:
                st.ema_ratio = aspect if st.ema_ratio is None else 0.95*st.ema_ratio + 0.05*aspect
                if ang is not None:
                    st.ema_angle = ang if st.ema_angle is None else 0.95*st.ema_angle + 0.05*ang

            base_ratio = st.ema_ratio if st.ema_ratio else 0.6
            base_angle = st.ema_angle if st.ema_angle is not None else 10.0
            norm_ratio = aspect / max(base_ratio, 1e-3)
            norm_angle = abs((ang if ang is not None else 0.0) - base_angle)

            vel = 0.0
            if kps is not None and i < len(kps):
                hip = hip_center(kps[i])
                if hip is not None:
                    if st.prev_hip_y is not None:
                        vel = float(hip[1] - st.prev_hip_y)
                    st.prev_hip_y = float(hip[1])
            st.vel_hist.append(vel)
            st.ratio_hist.append(norm_ratio)
            st.angle_hist.append(norm_angle)

            looks_lying = (norm_ratio > RATIO_THR_NORM) or (norm_angle > ANGLE_THR_DEG)
            fast_drop   = (np.mean(list(st.vel_hist)[-5:]) > VEL_THR)

            if st.state == 'standing' and (looks_lying and fast_drop):
                st.state = 'falling'; st.last_change = self.frame_i; st.fall_reported = False
            elif st.state == 'falling':
                if looks_lying and (self.frame_i - st.last_change >= LIE_CONFIRM_FR):
                    if not st.fall_reported:
                        self.log_event(tid, norm_ratio, norm_angle)
                        st.fall_reported = True
                    st.state = 'lying'
                elif not looks_lying and not fast_drop:
                    st.state = 'standing'
            elif st.state == 'lying' and not looks_lying:
                st.state = 'standing'; st.last_change = self.frame_i

            # управление записью клипа
            if st.state in ('falling', 'lying'):
                if not st.event_active:
                    self.recorder.start(tid, frame, self.fps_est or 25.0)
                    st.event_active = True
                else:
                    self.recorder.bump_post(tid)
                self.recorder.write(tid, frame)
            else:
                st.event_active = False  # запись сама закроется по POST_SEC

            # отрисовка
            color = (0,255,0) if st.state=='standing' else ((0,255,255) if st.state=='falling' else (0,0,255))
            cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
            cv2.putText(frame, f"ID{tid} {st.state} R={norm_ratio:.1f} A={norm_angle:.0f}",
                        (int(x1), max(0,int(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        if DRAW_FPS:
            cv2.putText(frame, f"{(self.fps_est or 0):.1f} FPS", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        return frame

    def close(self):
        if self.recorder: self.recorder.close_all()
        if self.logger: self.logger.close()

# ------------------ запуск ------------------
def main():
    cap = cv2.VideoCapture(RTSP_URL if RTSP_URL else 0, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видеопоток")

    det = FallDetector()
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if TARGET_W: frame = resize_keep(frame, TARGET_W)
            out = det.step(frame)
            cv2.imshow("Fall Detection", out)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        det.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
