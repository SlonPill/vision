# fall_minimal_falldet.py
import os, time, math
import cv2
import numpy as np
from ultralytics import YOLO

# Безопасно отключаем GPU, чтобы не было NVML/Freeze
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'

RTSP_URL = ""   # <— ВСТАВЬ СВОЙ URL, либо оставь "" для веб-камеры
WEIGHTS  = "yolo11n-pose.pt"           # лежит в корне

# ---- простой IoU-трекер (без Ultralytics.track) --------------------------------
class SimpleTracker:
    def __init__(self, iou_thr=0.3, ttl=30):
        self.next_id = 1
        self.iou_thr = iou_thr
        self.ttl = ttl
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
        # boxes: list of (x1,y1,x2,y2)
        assigned = {}
        # попытка матчить по IoU
        for bid, b in enumerate(boxes):
            best_id, best_iou = None, 0.0
            for tid, t in self.tracks.items():
                iou = self.iou(b, t['box'])
                if iou > best_iou:
                    best_id, best_iou = tid, iou
            if best_iou >= self.iou_thr:
                assigned[bid] = best_id

        # создать новые треки для немачнутых
        used = set(assigned.values())
        for bid, b in enumerate(boxes):
            if bid not in assigned:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {'box': b, 'lost': 0}
                assigned[bid] = tid

        # обновить треки, увеличить lost тем, кого не нашли
        seen_ids = set(assigned.values())
        for tid in list(self.tracks.keys()):
            if tid not in seen_ids:
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] > self.ttl:
                    del self.tracks[tid]

        # записать новые боксы
        for bid, tid in assigned.items():
            self.tracks[tid] = {'box': boxes[bid], 'lost': 0}
        return [assigned[bid] for bid in range(len(boxes))]

# ---- состояние по человеку ------------------------------------------------------
class PersonState:
    def __init__(self):
        self.state = 'standing'  # standing|falling|lying
        self.last_change = 0
        self.fall_reported = False
        self.ema_ratio = None     # базовая калибровка
        self.ema_angle = None
        self.prev_hip_y = None
        self.vel_hist = []
        self.ratio_hist = []
        self.angle_hist = []

# ---- помощники признаков --------------------------------------------------------
def torso_angle(kp):
    # индексы COCO: 11,12 - бёдра; 15,16 - лодыжки; 0 - нос; 5,6 - плечи
    def ok(idx):
        return np.isfinite(kp[idx,0]) and np.isfinite(kp[idx,1])
    # предпочтительно нос–середина лодыжек
    if ok(0) and ok(15) and ok(16):
        ank_mid = (kp[15] + kp[16]) / 2
        v = ank_mid - kp[0]
    # fallback: плечи–бедра
    elif ok(5) and ok(6) and ok(11) and ok(12):
        shoulder = (kp[5] + kp[6]) / 2
        hip      = (kp[11] + kp[12]) / 2
        v = hip - shoulder
    else:
        return None
    dx, dy = float(abs(v[0])), float(abs(v[1]))  # угол к вертикали
    return math.degrees(math.atan2(dx, dy + 1e-6))

def hip_center(kp):
    if np.isfinite(kp[11,0]) and np.isfinite(kp[12,0]):
        return ((kp[11] + kp[12]) / 2.0).copy()
    return None

# ---- детектор падений -----------------------------------------------------------
class FallDetector:
    def __init__(self):
        self.model = YOLO(WEIGHTS)
        self.tracker = SimpleTracker()
        self.states = {}     # id -> PersonState
        # Пороги (подкручиваются под ваши сцены)
        self.ratio_thr_norm = 1.6
        self.angle_thr_deg  = 45.0
        self.fall_speed_frames = 12     # за сколько кадров произошёл переход
        self.lie_confirm_frames = 18    # сколько кадров удерживается «лежа»
        self.frame_id = 0

    def step(self, frame):
        self.frame_id += 1
        res = self.model(frame, device='cpu', classes=[0], verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0,4))
        kps   = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None

        ids = self.tracker.update([tuple(map(float, b)) for b in boxes])

        for i, box in enumerate(boxes):
            x1,y1,x2,y2 = box
            w, h = x2-x1, y2-y1
            if h <= 0 or w <= 0: continue
            aspect = float(w/h)

            tid = ids[i]
            st = self.states.get(tid)
            if st is None:
                st = PersonState(); self.states[tid] = st

            # угол к вертикали
            ang = None
            if kps is not None and i < len(kps):
                ang = torso_angle(kps[i])

            # базовая калибровка, обновляем когда «похоже на стоя»
            looks_standing = (aspect < 1.2) if ang is None else (ang < 20.0)
            if looks_standing:
                st.ema_ratio = (aspect if st.ema_ratio is None else 0.95*st.ema_ratio + 0.05*aspect)
                if ang is not None:
                    st.ema_angle = (ang if st.ema_angle is None else 0.95*st.ema_angle + 0.05*ang)

            base_ratio = st.ema_ratio if st.ema_ratio else 0.6
            base_angle = st.ema_angle if st.ema_angle is not None else 10.0
            norm_ratio = aspect / max(base_ratio, 1e-3)
            norm_angle = abs((ang if ang is not None else 0.0) - base_angle)

            # вертикальная скорость центра бедра
            vel = 0.0
            hip = hip_center(kps[i]) if (kps is not None and i < len(kps)) else None
            if hip is not None:
                if st.prev_hip_y is not None:
                    vel = float(hip[1] - st.prev_hip_y)  # пикс/кадр вниз +
                st.prev_hip_y = float(hip[1])
            st.vel_hist.append(vel);  st.vel_hist = st.vel_hist[-30:]
            st.ratio_hist.append(norm_ratio); st.ratio_hist = st.ratio_hist[-30:]
            st.angle_hist.append(norm_angle); st.angle_hist = st.angle_hist[-30:]

            # правила
            looks_lying = (norm_ratio > self.ratio_thr_norm) or (norm_angle > self.angle_thr_deg)
            fast_drop   = (np.mean(st.vel_hist[-5:]) > 2.0)  # подберите под вашу геометрию

            if st.state == 'standing' and (looks_lying and fast_drop):
                st.state = 'falling'; st.last_change = self.frame_id; st.fall_reported = False
            elif st.state == 'falling':
                if looks_lying and (self.frame_id - st.last_change >= self.lie_confirm_frames):
                    if not st.fall_reported:
                        print(f"[FALL] id={tid} frame={self.frame_id}")
                        st.fall_reported = True
                    st.state = 'lying'
                elif not looks_lying and not fast_drop:
                    st.state = 'standing'
            elif st.state == 'lying' and not looks_lying:
                st.state = 'standing'; st.last_change = self.frame_id

            # рисуем
            color = (0,255,0) if st.state=='standing' else ((0,255,255) if st.state=='falling' else (0,0,255))
            cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
            cv2.putText(frame, f"ID{tid} {st.state} R={norm_ratio:.1f} A={norm_angle:.0f}",
                        (int(x1), max(0, int(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        return frame

def main():
    det = FallDetector()
    cap = cv2.VideoCapture(RTSP_URL if RTSP_URL else 0, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видеопоток")

    t0, frames = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        frames += 1
        out = det.step(frame)
        # FPS
        if frames % 10 == 0:
            fps = frames / (time.time()-t0+1e-6)
            cv2.putText(out, f"{fps:.1f} FPS", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        cv2.imshow("Fall Detection", out)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
