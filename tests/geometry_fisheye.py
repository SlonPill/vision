# geometry_fisheye.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
import json
import numpy as np
import cv2
from typing import List, Tuple

@dataclass
class FisheyeCalib:
    K: np.ndarray
    D: np.ndarray
    size: tuple[int, int]
    def validate(self) -> None:
        K = np.asarray(self.K, dtype=np.float32)
        D = np.asarray(self.D, dtype=np.float32)
        assert K.shape == (3, 3), "K должен быть (3,3)"
        assert D.shape in [(4,), (1,4)], "D должен содержать 4 коэффициента"
        w, h = self.size
        assert w > 0 and h > 0, "size = (w>0,h>0)"
        self.K = K; self.D = D.reshape(4,); self.size = (int(w), int(h))

def save_calib_json(path: str, calib: FisheyeCalib) -> None:
    calib.validate()
    w, h = calib.size
    fx, fy = float(calib.K[0,0]), float(calib.K[1,1])
    cx, cy = float(calib.K[0,2]), float(calib.K[1,2])
    k1, k2, k3, k4 = [float(x) for x in calib.D]
    obj = {"fx":fx,"fy":fy,"cx":cx,"cy":cy,"k1":k1,"k2":k2,"k3":k3,"k4":k4,"width":int(w),"height":int(h)}
    with open(path,"w",encoding="utf-8") as f: json.dump(obj,f,ensure_ascii=False,indent=2)

def load_calib_json(path: str) -> FisheyeCalib:
    with open(path,"r",encoding="utf-8") as f: obj=json.load(f)
    fx,fy,cx,cy = obj["fx"],obj["fy"],obj["cx"],obj["cy"]
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float32)
    D = np.array([obj["k1"],obj["k2"],obj["k3"],obj["k4"]],dtype=np.float32)
    size=(int(obj["width"]),int(obj["height"])); c=FisheyeCalib(K=K,D=D,size=size); c.validate(); return c

def undistort_points_fisheye(xy_pts: np.ndarray, calib: FisheyeCalib) -> np.ndarray:
    calib.validate()
    if xy_pts is None or len(xy_pts)==0: return xy_pts
    pts = np.asarray(xy_pts, dtype=np.float32).reshape(1,-1,2)
    pts_ud = cv2.fisheye.undistortPoints(pts, calib.K, calib.D, R=np.eye(3), P=calib.K)
    return pts_ud.reshape(-1,2)

class FrameUndistorter:
    def __init__(self, calib: FisheyeCalib, scale: float = 1.0):
        calib.validate(); self.calib=calib; K=calib.K.copy()
        if scale!=1.0: K[:2,:3]*=scale; K[2,2]=1.0
        self.P=K; w,h=calib.size
        self.map1,self.map2=cv2.fisheye.initUndistortRectifyMap(calib.K,calib.D,R=np.eye(3),P=self.P,size=(w,h),m1type=cv2.CV_16SC2)
    def remap(self, frame, interpolation=cv2.INTER_LINEAR):
        return cv2.remap(frame,self.map1,self.map2,interpolation)

# --- calibration utilities ---
def _generate_object_points(pattern_size: Tuple[int,int], square_size: float) -> np.ndarray:
    cols, rows = pattern_size
    objp = np.zeros((1, rows*cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1,2)
    objp[0,:,:2] = grid * square_size
    return objp

def calibrate_fisheye_from_images(images: List[np.ndarray], pattern_size: Tuple[int,int], square_size: float,
                                  criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,1e-6),
                                  refine_subpix: bool = True):
    if len(images)<8: raise ValueError("Нужно >=8 кадров (лучше 15–20).")
    objp = _generate_object_points(pattern_size,square_size)
    objpoints=[]; imgpoints=[]; h,w=images[0].shape[:2]
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim==3 else img
        ok,corners = cv2.fisheye.findChessboardCorners(gray, pattern_size,
                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH+cv2.CALIB_CB_FAST_CHECK+cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok: ok,corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if ok:
            if refine_subpix:
                corners = cv2.cornerSubPix(gray,corners,(5,5),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.1))
            objpoints.append(objp); imgpoints.append(corners.reshape(1,-1,2))
    if len(imgpoints)<8: raise RuntimeError(f"Недостаточно удачных кадров: {len(imgpoints)}")
    K=np.zeros((3,3),dtype=np.float64); D=np.zeros((4,1),dtype=np.float64); rvecs,tvecs=[],[]
    flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC|cv2.fisheye.CALIB_CHECK_COND|cv2.fisheye.CALIB_FIX_SKEW
    rms,_,_,_,_=cv2.fisheye.calibrate(objpoints,imgpoints,(w,h),K,D,rvecs,tvecs,flags=flags,criteria=criteria)
    calib=FisheyeCalib(K=K.astype(np.float32),D=D.reshape(-1).astype(np.float32),size=(w,h)); calib.validate(); return calib,float(rms)

def collect_chessboard_frames(video_source, pattern_size, needed: int = 20, show_window: bool = True):
    cap=cv2.VideoCapture(video_source); 
    if not cap.isOpened(): raise RuntimeError(f"Не открыть источник: {video_source}")
    frames=[]; win="Chessboard capture (SPACE=save, ESC=exit)"
    if show_window: cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        ok,img=cap.read()
        if not ok: break
        vis=img.copy()
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) if img.ndim==3 else img
        okcb,corners=cv2.fisheye.findChessboardCorners(gray,pattern_size,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH+cv2.CALIB_CB_FAST_CHECK+cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not okcb: okcb,corners=cv2.findChessboardCorners(gray,pattern_size,None)
        if okcb:
            cv2.drawChessboardCorners(vis,pattern_size,corners,okcb)
            color=(0,255,0); txt=f"DETECTED: SPACE save ({len(frames)}/{needed})"
        else:
            color=(0,0,255); txt=f"NOT DETECTED ({len(frames)}/{needed})"
        cv2.putText(vis,txt,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(vis,txt,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2,cv2.LINE_AA)
        if show_window: cv2.imshow(win,vis)
        key=cv2.waitKey(1)&0xFF
        if key==27: break
        if key==32 and okcb:
            frames.append(img.copy())
            if len(frames)>=needed: break
    cap.release()
    if show_window: cv2.destroyAllWindows()
    return frames

def calibrate_fisheye_interactive(video_source, pattern_size, square_size, needed_frames: int = 20, save_json_path: str|None=None):
    frames=collect_chessboard_frames(video_source,pattern_size,needed_frames,True)
    if len(frames)<max(8,needed_frames//2): raise RuntimeError(f"Слишком мало кадров: {len(frames)}")
    calib,rms=calibrate_fisheye_from_images(frames,pattern_size,square_size)
    if save_json_path: save_calib_json(save_json_path,calib)
    return calib,rms