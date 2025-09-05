# worker.py
# -*- coding: utf-8 -*-
import cv2, time, json, numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from ultralytics import YOLO
from geometry_fisheye import load_calib_json, undistort_points_fisheye, FisheyeCalib
from projection import PolarUnwrapCfg, unwrap_polar
from notifier import append_csv, post_teams, save_snapshot

KPT = {'L_SHOULDER':5,'R_SHOULDER':6,'L_HIP':11,'R_HIP':12}

def angle_to_vertical(p_hip, p_shoulder):
    v=p_shoulder-p_hip; n=np.linalg.norm(v)
    if n<1e-6: return None, None
    v=v/n; vertical=np.array([0.0,-1.0])
    cosang=np.clip(np.dot(v,vertical),-1.0,1.0)
    return float(np.degrees(np.arccos(cosang))), n

class TrackState:
    __slots__=("ema_tilt","last_center","last_t","frames_on","is_lying","last_vely","impact_t","last_bbox","still_start")
    def __init__(self):
        self.ema_tilt=None; self.last_center=None; self.last_t=None
        self.frames_on=0; self.is_lying=False; self.last_vely=0.0
        self.impact_t=None; self.last_bbox=None; self.still_start=None

class CameraWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray, dict)
    error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, cam_cfg: dict, parent=None):
        super().__init__(parent); self.cam_cfg=cam_cfg; self._running=False; self.states={}
        self.model=None; self.calib=None; self.unwrap_cfg=None

    def load_resources(self):
        self.model = YOLO(self.cam_cfg.get("model_pose", "../yolo11n-pose.pt"))
        if self.cam_cfg.get("calib_json"): self.calib = load_calib_json(self.cam_cfg["calib_json"])
        if self.cam_cfg.get("unwrap_json"):
            with open(self.cam_cfg["unwrap_json"],"r",encoding="utf-8") as f: obj=json.load(f)
            self.unwrap_cfg = PolarUnwrapCfg(center=(float(obj["center"][0]),float(obj["center"][1])),
                                             max_radius=float(obj["max_radius"]), out_w=int(obj["out_w"]),
                                             out_h=int(obj["out_h"]), flags=cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)

    def stop(self): self._running=False

    def _get_bbox(self, boxes, i):
        b=boxes.xyxy[i].cpu().numpy().astype(int); x1,y1,x2,y2=b.tolist()
        return x1,y1,x2,y2,(x2-x1),(y2-y1)

    def _process_pose_features(self, xy_i, cf_i, boxes, i, st, t_now):
        CONF_MIN_KPT=float(self.cam_cfg.get("conf_min_kpt",0.3))
        TILT_DEG_ON=float(self.cam_cfg.get("tilt_on",60.0))
        TILT_DEG_OFF=float(self.cam_cfg.get("tilt_off",45.0))
        MIN_FRAMES_ON=int(self.cam_cfg.get("min_frames_on",6))
        VEL_Y_SPIKE_NORM=float(self.cam_cfg.get("vely_norm_thr",2.8))
        EMA_ALPHA=float(self.cam_cfg.get("ema_alpha",0.35))
        OVERHEAD=bool(self.cam_cfg.get("overhead",False))
        RATIO_W_OVER_H=float(self.cam_cfg.get("ratio_w_over_h",1.25))
        TORSO_OVER_H_MIN=float(self.cam_cfg.get("torso_over_h_min",0.22))
        STILLNESS_SEC=float(self.cam_cfg.get("stillness_sec",1.0))

        ls,rs=xy_i[KPT['L_SHOULDER']],xy_i[KPT['R_SHOULDER']]
        lh,rh=xy_i[KPT['L_HIP']],xy_i[KPT['R_HIP']]
        cs=min(cf_i[KPT['L_SHOULDER']],cf_i[KPT['R_SHOULDER']]); ch=min(cf_i[KPT['L_HIP']],cf_i[KPT['R_HIP']])
        if cs<CONF_MIN_KPT or ch<CONF_MIN_KPT: return False,"low kpt",0.0

        mid_sh=(ls+rs)/2.0; mid_hp=(lh+rh)/2.0
        vely=0.0
        if st.last_center is not None and st.last_t is not None:
            dt=max(t_now-st.last_t,1e-3); vely=(mid_hp[1]-st.last_center[1])/dt
        st.last_center=mid_hp; st.last_t=t_now

        ang,torso_len=angle_to_vertical(mid_hp,mid_sh)
        if ang is not None: st.ema_tilt=ang if st.ema_tilt is None else EMA_ALPHA*ang+(1-EMA_ALPHA)*st.ema_tilt
        vely_norm= vely/(torso_len+1e-6) if torso_len else 0.0

        if st.ema_tilt is not None:
            if st.ema_tilt>=TILT_DEG_ON: st.frames_on+=1
            elif st.ema_tilt<=TILT_DEG_OFF: st.frames_on=0; st.is_lying=False

        x1,y1,x2,y2,bw,bh=self._get_bbox(boxes,i)
        ratio_wh=bw/(bh+1e-6); torso_over_h=(torso_len/(bh+1e-6)) if torso_len else 0.0

        impact=False
        if vely_norm>=2.5: st.impact_t=t_now; st.still_start=None; impact=True

        center=np.array([(x1+x2)/2,(y1+y2)/2])
        if st.last_bbox is not None and st.impact_t is not None:
            prev_c=np.array([(st.last_bbox[0]+st.last_bbox[2])/2,(st.last_bbox[1]+st.last_bbox[3])/2])
            motion=np.linalg.norm(center-prev_c)
            if motion<4.0: st.still_start=st.still_start or t_now
            else: st.still_start=None
        st.last_bbox=(x1,y1,x2,y2)

        is_fall=False; reason=""
        if not OVERHEAD:
            if (st.frames_on>=MIN_FRAMES_ON) and (vely_norm>=VEL_Y_SPIKE_NORM): is_fall=True; reason="tilt+vel"
        else:
            cond_shape=(ratio_wh>=RATIO_W_OVER_H) and (torso_over_h<=TORSO_OVER_H_MIN)
            cond_still=(st.still_start is not None) and ((t_now-st.still_start)>=STILLNESS_SEC)
            if (impact or (vely_norm>=VEL_Y_SPIKE_NORM)) and cond_shape and cond_still: is_fall=True; reason="overhead"

        if is_fall and not st.is_lying: st.is_lying=True
        overlay=f"tilt={st.ema_tilt:.1f} vY*={vely_norm:.2f} wh={ratio_wh:.2f} t/h={torso_over_h:.2f}"
        if reason: overlay+=f" [{reason}]"
        return st.is_lying, overlay, vely_norm

    def run(self):
        try: self.load_resources()
        except Exception as e: self.error.emit(f"Ошибка загрузки: {e}"); self.finished.emit(); return
        source=self.cam_cfg.get("source","0")
        try: src=int(source)
        except ValueError: src=source
        cap=cv2.VideoCapture(src)
        if not cap.isOpened(): self.error.emit(f"Не открыть источник: {source}"); self.finished.emit(); return

        self._running=True
        CONF=float(self.cam_cfg.get("conf",0.5)); IOU=float(self.cam_cfg.get("iou",0.45))
        TRACKER=self.cam_cfg.get("tracker","bytetrack.yaml"); mode=self.cam_cfg.get("mode","fisheye_points")

        while self._running:
            ok,frame=cap.read()
            if not ok: break
            t_now=time.time()
            img_proc = unwrap_polar(frame,self.unwrap_cfg) if (mode=="polar_unwrap" and self.unwrap_cfg) else frame
            try: res=self.model.track(img_proc,conf=CONF,iou=IOU,tracker=TRACKER,persist=True)
            except Exception as e: self.error.emit(f"Инференс: {e}"); break
            r0=res[0]; annotated=r0.plot(); kpts=r0.keypoints; boxes=r0.boxes
            stats={"falls":0}
            if kpts is not None and boxes is not None and len(kpts)==len(boxes):
                if hasattr(kpts,"xy") and hasattr(kpts,"conf"):
                    xy=np.array(kpts.xy); cf=np.array(kpts.conf)
                else:
                    data=np.array(kpts.data); xy=data[...,:2]; cf=data[...,2] if data.shape[-1]>2 else np.ones(xy.shape[:2])
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(len(kpts))
                falls=0
                for i,tid in enumerate(ids):
                    st=self.states.get(tid,TrackState())
                    xy_i=xy[i].copy(); cf_i=cf[i].copy()
                    if mode=="fisheye_points" and self.calib is not None:
                        xy_i=undistort_points_fisheye(xy_i,self.calib)
                    is_fall,overlay,_=self._process_pose_features(xy_i,cf_i,boxes,i,st,t_now)
                    self.states[tid]=st
                    b=boxes.xyxy[i].cpu().numpy().astype(int)
                    color=(0,0,255) if is_fall else (255,255,255)
                    cv2.putText(annotated, overlay, (b[0], max(20,b[1]-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3, cv2.LINE_AA)
                    cv2.putText(annotated, overlay, (b[0], max(20,b[1]-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
                    if is_fall:
                        falls+=1
                        cv2.rectangle(annotated,(b[0],b[1]),(b[2],b[3]),(0,0,255),2)
                        cv2.putText(annotated,"FALL",(b[0],b[1]-28),cv2.FONT_HERSHEY_SIMPLEX,0.75,(0,0,255),2,cv2.LINE_AA)
                        # logging
                        cam_name=self.cam_cfg.get("name", self.cam_cfg.get("source","camera"))
                        csv_path=self.cam_cfg.get("csv_path","logs/falls.csv")
                        snapshot_dir=self.cam_cfg.get("snapshot_dir","logs/snaps")
                        webhook=self.cam_cfg.get("teams_webhook","")
                        snap_path=save_snapshot(snapshot_dir, annotated, prefix=f"{cam_name}_fall")
                        row={"timestamp":time.strftime("%Y-%m-%d %H:%M:%S"),"camera":cam_name,"track_id":int(tid),
                             "source":str(self.cam_cfg.get("source","")),"mode":self.cam_cfg.get("mode",""),
                             "overhead":bool(self.cam_cfg.get("overhead",False)),"bbox_x1":int(b[0]),"bbox_y1":int(b[1]),
                             "bbox_x2":int(b[2]),"bbox_y2":int(b[3]),"overlay":overlay,"snapshot":snap_path or ""}
                        header=["timestamp","camera","track_id","source","mode","overhead","bbox_x1","bbox_y1","bbox_x2","bbox_y2","overlay","snapshot"]
                        try: append_csv(csv_path,row,header)
                        except Exception: pass
                        if webhook:
                            try: post_teams(webhook, f"FALL detected | {cam_name} | Track {tid} | {overlay}")
                            except Exception: pass
                stats["falls"]=falls
            self.frame_ready.emit(annotated, stats)
        cap.release(); self.finished.emit()