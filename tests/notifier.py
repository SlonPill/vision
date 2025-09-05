# notifier.py
# -*- coding: utf-8 -*-
import csv, os, datetime, threading
import requests
import cv2

def ensure_dir(p): 
    if p: os.makedirs(p, exist_ok=True)

def save_snapshot(snapshot_dir: str, frame_bgr, prefix="fall"):
    if not snapshot_dir: return None
    ensure_dir(snapshot_dir)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(snapshot_dir, f"{prefix}_{ts}.jpg")
    try:
        cv2.imwrite(path, frame_bgr); return path
    except Exception:
        return None

def append_csv(csv_path: str, row: dict, header: list):
    if not csv_path: return
    dirname=os.path.dirname(csv_path); 
    if dirname: os.makedirs(dirname, exist_ok=True)
    write_header = not os.path.exists(csv_path)
    with open(csv_path,"a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=header)
        if write_header: w.writeheader()
        w.writerow(row)

def post_teams(webhook_url: str, text: str):
    if not webhook_url: return
    def _send(url, msg):
        try:
            requests.post(url, json={"text": msg}, timeout=5)
        except Exception:
            pass
    threading.Thread(target=_send, args=(webhook_url, text), daemon=True).start()