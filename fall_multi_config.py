import os, time, math, json, datetime, threading
from collections import deque
from dataclasses import dataclass
from typing import Optional, List, Dict

import cv2
import numpy as np

# зависимости: pip install ultralytics pyyaml
from ultralytics import YOLO

try:
    import yaml  # type: ignore
except Exception:
    yaml = None




# ========================= Конфиги =========================
@dataclass
class GlobalCfg:
    device = 'cuda'
    target_width: int = 0
    pre_sec: int = 5
    post_sec: int = 7
    ffmpeg_options: str = "rtsp_transport;tcp"
    frame_grabber_buffer: int = 1  # сколько последних кадров хранить в граббере (1 = без лага)

@dataclass
class CamCfg:
    name: str
    rtsp: str
    ratio_thr_norm: float = 1.6
    angle_thr_deg: float = 45.0
    vel_thr: float = 3.0
    fall_speed_frames: int = 12
    lie_confirm_frames: int = 18
    baseline_ratio: float = 0.60
    baseline_angle: float = 10.0
    auto_calibrate: bool = True

@dataclass
class RootCfg:
    save_dir: str
    global_cfg: GlobalCfg
    cams: List[CamCfg]

def load_config(path: str) -> RootCfg:
    with open(path, 'r', encoding='utf-8') as f:
        if path.endswith(('.yml', '.yaml')):
            if yaml is None:
                raise RuntimeError("Для YAML установите pyyaml или используйте JSON.")
            raw = yaml.safe_load(f)
        else:
            raw = json.load(f)

    g = raw.get('global', {})
    global_cfg = GlobalCfg(
        device=g.get('cuda'),
        target_width=int(g.get('target_width', 0)),
        pre_sec=int(g.get('pre_sec', 5)),
        post_sec=int(g.get('post_sec', 7)),
        ffmpeg_options=g.get('ffmpeg_options', 'rtsp_transport;tcp'),
        frame_grabber_buffer=int(g.get('frame_grabber_buffer', 1)),
    )

    cams = []
    for c in raw['cameras']:
        cams.append(CamCfg(
            name=c['name'],
            rtsp=c['rtsp'],
            ratio_thr_norm=float(c.get('ratio_thr_norm', 1.6)),
            angle_thr_deg=float(c.get('angle_thr_deg', 45)),
            vel_thr=float(c.get('vel_thr', 3.0)),
            fall_speed_frames=int(c.get('fall_speed_frames', 12)),
            lie_confirm_frames=int(c.get('lie_confirm_frames', 18)),
            baseline_ratio=float(c.get('baseline_ratio', 0.6)),
            baseline_angle=float(c.get('baseline_angle', 10.0)),
            auto_calibrate=bool(c.get('auto_calibrate', True)),
        ))
    return RootCfg(
        save_dir=raw.get('save_dir', 'falls'),
        global_cfg=global_cfg,
        cams=cams
    )


# ===================== Утилиты и буферы =====================
def ensure_dir(p: str): os.makedirs(p, exist_ok=True)
def now_str(): return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def resize_keep(frame, target_w):
    if not target_w or frame.shape[1] == target_w: return frame
    h, w = frame.shape[:2]
    nh = int(h * (target_w / w))
    return cv2.resize(frame, (target_w, nh), interpolation=cv2.INTER_AREA)


class FrameGrabber(threading.Thread):
    """
    Отдельный поток чтения кадров, чтобы UI и инференс не тормозили захват.
    Хранит только N последних кадров (по умолчанию 1), т.е. минимальная задержка.
    """
    def __init__(self, src: str, buffer_size: int, ffmpeg_opts: str):
        super().__init__(daemon=True)
        self.src = src
        self.buffer_size = max(1, buffer_size)
        self.latest_frames = deque(maxlen=self.buffer_size)
        self.stop_flag = threading.Event()
        self.cap = None
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_opts

    def run(self):
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG if isinstance(self.src, str) and self.src.startswith('rtsp') else 0)
        if not self.cap.isOpened():
            print(f"[Grabber] Не удалось открыть поток: {self.src}")
            return
        while not self.stop_flag.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            self.latest_frames.append(frame)

    def get(self) -> Optional[np.ndarray]:
        if self.latest_frames:
            return self.latest_frames[-1]
        return None

    def close(self):
        self.stop_flag.set()
        if self.cap: self.cap.release()


# ======================= Запись клипов ======================
class ClipRecorder:
    def __init__(self, save_dir: str, pre_sec: int, post_sec: int, fps_hint: float = 25.0):
        ensure_dir(save_dir)
        self.save_dir = save_dir
        self.pre_buf = deque()  # буфер кадров до события
        self.pre_len = int(max(1, pre_sec * fps_hint))
        self.post_sec = post_sec
        self.recorders: Dict[int, Dict] = {}  # tid -> dict

    def update_pre(self, frame):
        self.pre_buf.append(frame.copy())
        # ограничиваем размер пре-буфера
        while len(self.pre_buf) > self.pre_len:
            self.pre_buf.popleft()

    def start(self, camera_name: str, tid: int, frame, fps: float):
        if tid in self.recorders:
            self.recorders[tid]['end_ts'] = time.time() + self.post_sec
            return
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        path = os.path.join(self.save_dir, f"{now_str()}_{camera_name}_id{tid}.mp4")
        wr = cv2.VideoWriter(path, fourcc, max(fps, 1.0), (w, h))
        # дозапись пре-буфера
        for f in list(self.pre_buf):
            wr.write(f)
        self.recorders[tid] = {'w': wr, 'end_ts': time.time() + self.post_sec, 'path': path}

    def write(self, tid: int, frame):
        rec = self.recorders.get(tid)
        if not rec: return
        rec['w'].write(frame)
        if time.time() > rec['end_ts']:
            rec['w'].release()
            del self.recorders[tid]

    def bump_post(self, tid: int):
        if tid in self.recorders:
            self.recorders[tid]['end_ts'] = time.time() + self.post_sec

    def close_all(self):
        for rec in list(self.recorders.values()):
            rec['w'].release()
        self.recorders.clear()


# =================== Геометрические признаки ===================
def torso_angle(kp):
    # COCO: 0 nose, 5/6 shoulders, 11/12 hips, 15/16 ankles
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


# ======================= Трекер (IOU) =======================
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
        for bi, b in enumerate(boxes):
            best_id, best_iou = None, 0.0
            for tid, tr in self.tracks.items():
                i = self.iou(b, tr['box'])
                if i > best_iou:
                    best_id, best_iou = tid, i
            if best_iou >= self.iou_thr:
                assigned[bi] = best_id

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


# ====================== Детектор падений ======================
class FallDetector:
    def __init__(self, cam: CamCfg, save_dir: str, g: GlobalCfg):
        self.cam = cam
        self.g = g
        self.model = YOLO("yolo11n-pose.pt")  # веса в корне
        self.tracker = SimpleTracker()
        self.states: Dict[int, dict] = {}  # per-ID runtime state
        self.frame_i = 0
        self.fps_est = 0.0
        self.last_ts = time.time()

        self.save_dir = os.path.join(save_dir, cam.name)
        ensure_dir(self.save_dir)
        self.logger = open(os.path.join(self.save_dir, "falls.jsonl"), "a", buffering=1)
        self.recorder = ClipRecorder(self.save_dir, g.pre_sec, g.post_sec, fps_hint=25.0)

    def _state(self, tid: int) -> dict:
        st = self.states.get(tid)
        if st is None:
            st = {
                'state': 'standing',
                'last_change': 0,
                'fall_reported': False,
                'ema_ratio': self.cam.baseline_ratio,
                'ema_angle': self.cam.baseline_angle,
                'prev_hip_y': None,
                'vel_hist': deque(maxlen=30),
                'ratio_hist': deque(maxlen=30),
                'angle_hist': deque(maxlen=30),
                'event_active': False
            }
            self.states[tid] = st
        return st

    def log_event(self, tid: int, norm_ratio: float, norm_angle: float):
        payload = {
            "ts": datetime.datetime.now().isoformat(),
            "camera": self.cam.name,
            "id": int(tid),
            "frame": int(self.frame_i),
            "norm_ratio": float(norm_ratio),
            "norm_angle": float(norm_angle)
        }
        self.logger.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def step(self, frame):
        # FPS оценка
        self.frame_i += 1
        now = time.time()
        if (dt := now - self.last_ts) > 0:
            inst = 1.0 / dt
            self.fps_est = 0.9 * self.fps_est + 0.1 * inst if self.fps_est else inst
        self.last_ts = now

        # инференс
        res = self.model(frame, device=self.g.device, classes=[0], verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0,4))
        kps   = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None

        # пре-буфер для записи
        self.recorder.update_pre(frame)

        ids = self.tracker.update([tuple(map(float, b)) for b in boxes])

        for i, b in enumerate(boxes):
            x1,y1,x2,y2 = b; w,h = x2-x1, y2-y1
            if w <= 0 or h <= 0: continue
            aspect = float(w/h)
            tid = ids[i]
            st = self._state(tid)

            ang = None
            if kps is not None and i < len(kps):
                ang = torso_angle(kps[i])

            # авто-калибровка под стоячую позу
            looks_standing = (aspect < 1.2) if ang is None else (ang < 20.0)
            if self.cam.auto_calibrate and looks_standing:
                st['ema_ratio'] = 0.95*st['ema_ratio'] + 0.05*aspect if st['ema_ratio'] else aspect
                if ang is not None:
                    st['ema_angle'] = 0.95*st['ema_angle'] + 0.05*ang if st['ema_angle'] is not None else ang

            base_ratio = st['ema_ratio'] if st['ema_ratio'] else self.cam.baseline_ratio
            base_angle = st['ema_angle'] if st['ema_angle'] is not None else self.cam.baseline_angle
            norm_ratio = aspect / max(base_ratio, 1e-3)
            norm_angle = abs((ang if ang is not None else 0.0) - base_angle)

            vel = 0.0
            if kps is not None and i < len(kps):
                hip = hip_center(kps[i])
                if hip is not None:
                    if st['prev_hip_y'] is not None:
                        vel = float(hip[1] - st['prev_hip_y'])
                    st['prev_hip_y'] = float(hip[1])
            st['vel_hist'].append(vel)
            st['ratio_hist'].append(norm_ratio)
            st['angle_hist'].append(norm_angle)

            looks_lying = (norm_ratio > self.cam.ratio_thr_norm) or (norm_angle > self.cam.angle_thr_deg)
            fast_drop   = (np.mean(list(st['vel_hist'])[-5:]) > self.cam.vel_thr)

            if st['state'] == 'standing' and (looks_lying and fast_drop):
                st['state'] = 'falling'; st['last_change'] = self.frame_i; st['fall_reported'] = False
            elif st['state'] == 'falling':
                if looks_lying and (self.frame_i - st['last_change'] >= self.cam.lie_confirm_frames):
                    if not st['fall_reported']:
                        self.log_event(tid, norm_ratio, norm_angle)
                        st['fall_reported'] = True
                    st['state'] = 'lying'
                elif not looks_lying and not fast_drop:
                    st['state'] = 'standing'
            elif st['state'] == 'lying' and not looks_lying:
                st['state'] = 'standing'; st['last_change'] = self.frame_i

            # запись события (пре/пост)
            if st['state'] in ('falling', 'lying'):
                if not st['event_active']:
                    self.recorder.start(self.cam.name, tid, frame, self.fps_est or 25.0)
                    st['event_active'] = True
                else:
                    self.recorder.bump_post(tid)
                self.recorder.write(tid, frame)
            else:
                st['event_active'] = False

            # рисование
            color = (0,255,0) if st['state']=='standing' else ((0,255,255) if st['state']=='falling' else (0,0,255))
            cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
            cv2.putText(frame, f"{self.cam.name} ID{tid} {st['state']} R={norm_ratio:.1f} A={norm_angle:.0f}",
                        (int(x1), max(0,int(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # FPS
        cv2.putText(frame, f"{(self.fps_est or 0):.1f} FPS", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        return frame

    def close(self):
        try:
            self.recorder.close_all()
        except Exception: pass
        try:
            self.logger.close()
        except Exception: pass


# ======================= Воркер камеры =======================
class CameraWorker(threading.Thread):
    def __init__(self, cam: CamCfg, root: RootCfg):
        super().__init__(daemon=True)
        self.cam = cam
        self.root = root
        self.det = FallDetector(cam, root.save_dir, root.global_cfg)
        self.grabber = FrameGrabber(
            src=cam.rtsp if cam.rtsp else 0,
            buffer_size=root.global_cfg.frame_grabber_buffer,
            ffmpeg_opts=root.global_cfg.ffmpeg_options
        )
        self.stop_flag = threading.Event()

    def run(self):
        self.grabber.start()
        win = f"Fall Detection - {self.cam.name}"
        while not self.stop_flag.is_set():
            frame = self.grabber.get()
            if frame is None:
                time.sleep(0.01); continue
            if self.root.global_cfg.target_width:
                frame = resize_keep(frame, self.root.global_cfg.target_width)
            frame = self.det.step(frame)
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                self.stop_flag.set()
                break
        self.cleanup(win)

    def cleanup(self, win_name):
        try: self.grabber.close()
        except Exception: pass
        try: self.det.close()
        except Exception: pass
        try: cv2.destroyWindow(win_name)
        except Exception: pass


# ============================ MAIN ============================
def main():
    cfg_path = "cameras.json"  # или cameras.yaml
    cfg = load_config(cfg_path)
    ensure_dir(cfg.save_dir)

    workers = [CameraWorker(c, cfg) for c in cfg.cams]
    for w in workers: w.start()

    # Главный поток ждёт завершения воркеров
    try:
        while any(w.is_alive() for w in workers):
            time.sleep(0.2)
    finally:
        for w in workers: w.stop_flag.set()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
