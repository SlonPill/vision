# gui.py
# -*- coding: utf-8 -*-
from PyQt5.QtWidgets import (QApplication,QWidget,QMainWindow,QLabel,QPushButton,QListWidget,QHBoxLayout,
    QVBoxLayout,QFileDialog,QDialog,QFormLayout,QLineEdit,QComboBox,QCheckBox,QMessageBox)
from PyQt5.QtGui import QImage,QPixmap
from PyQt5.QtCore import Qt
import json, os, sys, numpy as np
from worker import CameraWorker

DEFAULT_MODEL="yolo11n-pose.pt"; CONFIG_PATH="cameras.json"

def np_to_qpixmap(img_bgr):
    h,w=img_bgr.shape[:2]; img_rgb=img_bgr[...,::-1].copy()
    qimg=QImage(img_rgb.data,w,h,3*w,QImage.Format_RGB888); return QPixmap.fromImage(qimg)

class CameraDialog(QDialog):
    def __init__(self,parent=None,data=None):
        super().__init__(parent); self.setWindowTitle("Camera settings"); form=QFormLayout(self)
        self.ed_name=QLineEdit(self); self.ed_source=QLineEdit(self)
        self.ed_model=QLineEdit(self); self.ed_model.setText(DEFAULT_MODEL)
        self.cb_mode=QComboBox(self); self.cb_mode.addItems(["fisheye_points","polar_unwrap"])
        self.ed_calib=QLineEdit(self); self.ed_unwrap=QLineEdit(self)
        self.cb_overhead=QCheckBox("Top-down (overhead) heuristics", self)
        self.sp_conf=QLineEdit(self); self.sp_conf.setText("0.5")
        self.sp_iou=QLineEdit(self); self.sp_iou.setText("0.45")
        form.addRow("Name", self.ed_name); form.addRow("Source (index/URL)", self.ed_source)
        form.addRow("Pose model .pt", self.ed_model); form.addRow("Mode", self.cb_mode)
        form.addRow("Calib JSON (fisheye)", self.ed_calib); form.addRow("Unwrap JSON (polar)", self.ed_unwrap)
        form.addRow("", self.cb_overhead); form.addRow("Conf", self.sp_conf); form.addRow("IoU", self.sp_iou)
        # logging fields
        self.ed_csv=QLineEdit(self); self.ed_csv.setText("logs/falls.csv")
        self.ed_snap=QLineEdit(self); self.ed_snap.setText("logs/snaps")
        self.ed_webhook=QLineEdit(self)
        form.addRow("CSV path", self.ed_csv); form.addRow("Snapshot dir", self.ed_snap); form.addRow("Teams Webhook URL", self.ed_webhook)
        # thresholds
        self.ed_conf_kpt=QLineEdit(self); self.ed_conf_kpt.setText("0.3")
        self.ed_tilt_on=QLineEdit(self); self.ed_tilt_on.setText("60.0")
        self.ed_tilt_off=QLineEdit(self); self.ed_tilt_off.setText("45.0")
        self.ed_min_frames_on=QLineEdit(self); self.ed_min_frames_on.setText("6")
        self.ed_vely_thr=QLineEdit(self); self.ed_vely_thr.setText("2.8")
        self.ed_ratio=QLineEdit(self); self.ed_ratio.setText("1.25")
        self.ed_torsoh=QLineEdit(self); self.ed_torsoh.setText("0.22")
        self.ed_still=QLineEdit(self); self.ed_still.setText("1.0")
        self.ed_ema=QLineEdit(self); self.ed_ema.setText("0.35")
        form.addRow("conf_min_kpt", self.ed_conf_kpt); form.addRow("tilt_on", self.ed_tilt_on)
        form.addRow("tilt_off", self.ed_tilt_off); form.addRow("min_frames_on", self.ed_min_frames_on)
        form.addRow("vely_norm_thr", self.ed_vely_thr); form.addRow("ratio_w_over_h", self.ed_ratio)
        form.addRow("torso_over_h_min", self.ed_torsoh); form.addRow("stillness_sec", self.ed_still)
        form.addRow("ema_alpha", self.ed_ema)
        # buttons
        btns=QHBoxLayout(); self.bt_browse_model=QPushButton("... model")
        self.bt_browse_calib=QPushButton("... calib"); self.bt_browse_unwrap=QPushButton("... unwrap")
        self.bt_ok=QPushButton("OK"); self.bt_cancel=QPushButton("Cancel")
        btns.addWidget(self.bt_browse_model); btns.addWidget(self.bt_browse_calib); btns.addWidget(self.bt_browse_unwrap)
        btns.addStretch(1); btns.addWidget(self.bt_ok); btns.addWidget(self.bt_cancel); form.addRow(btns)
        self.bt_browse_model.clicked.connect(self._pick_model); self.bt_browse_calib.clicked.connect(self._pick_calib)
        self.bt_browse_unwrap.clicked.connect(self._pick_unwrap); self.bt_ok.clicked.connect(self.accept); self.bt_cancel.clicked.connect(self.reject)
        if data: self.from_dict(data)

    def _pick_model(self):
        p,_=QFileDialog.getOpenFileName(self,"Select pose model","","PyTorch model (*.pt)")
        if p: self.ed_model.setText(p)
    def _pick_calib(self):
        p,_=QFileDialog.getOpenFileName(self,"Select calib json","","JSON (*.json)")
        if p: self.ed_calib.setText(p)
    def _pick_unwrap(self):
        p,_=QFileDialog.getOpenFileName(self,"Select unwrap json","","JSON (*.json)")
        if p: self.ed_unwrap.setText(p)
    def to_dict(self):
        d={"name":self.ed_name.text().strip() or self.ed_source.text().strip(),
           "source":self.ed_source.text().strip(),"model_pose":self.ed_model.text().strip(),
           "mode":self.cb_mode.currentText(),"calib_json":self.ed_calib.text().strip() or None,
           "unwrap_json":self.ed_unwrap.text().strip() or None,"overhead":self.cb_overhead.isChecked(),
           "conf":float(self.sp_conf.text() or 0.5),"iou":float(self.sp_iou.text() or 0.45),
           "conf_min_kpt":float(self.ed_conf_kpt.text() or 0.3),"tilt_on":float(self.ed_tilt_on.text() or 60.0),
           "tilt_off":float(self.ed_tilt_off.text() or 45.0),"min_frames_on":int(self.ed_min_frames_on.text() or 6),
           "vely_norm_thr":float(self.ed_vely_thr.text() or 2.8),"ratio_w_over_h":float(self.ed_ratio.text() or 1.25),
           "torso_over_h_min":float(self.ed_torsoh.text() or 0.22),"stillness_sec":float(self.ed_still.text() or 1.0),
           "ema_alpha":float(self.ed_ema.text() or 0.35),"csv_path":self.ed_csv.text().strip(),
           "snapshot_dir":self.ed_snap.text().strip(),"teams_webhook":self.ed_webhook.text().strip()}
        return d
    def from_dict(self,d):
        self.ed_name.setText(d.get("name","")); self.ed_source.setText(str(d.get("source","")))
        self.ed_model.setText(d.get("model_pose",DEFAULT_MODEL))
        self.cb_mode.setCurrentText(d.get("mode","fisheye_points"))
        self.ed_calib.setText(d.get("calib_json","") or ""); self.ed_unwrap.setText(d.get("unwrap_json","") or "")
        self.cb_overhead.setChecked(bool(d.get("overhead",False)))
        self.sp_conf.setText(str(d.get("conf",0.5))); self.sp_iou.setText(str(d.get("iou",0.45)))
        self.ed_conf_kpt.setText(str(d.get("conf_min_kpt",0.3))); self.ed_tilt_on.setText(str(d.get("tilt_on",60.0)))
        self.ed_tilt_off.setText(str(d.get("tilt_off",45.0))); self.ed_min_frames_on.setText(str(d.get("min_frames_on",6)))
        self.ed_vely_thr.setText(str(d.get("vely_norm_thr",2.8))); self.ed_ratio.setText(str(d.get("ratio_w_over_h",1.25)))
        self.ed_torsoh.setText(str(d.get("torso_over_h_min",0.22))); self.ed_still.setText(str(d.get("stillness_sec",1.0)))
        self.ed_ema.setText(str(d.get("ema_alpha",0.35)))
        self.ed_csv.setText(d.get("csv_path","logs/falls.csv")); self.ed_snap.setText(d.get("snapshot_dir","logs/snaps"))
        self.ed_webhook.setText(d.get("teams_webhook",""))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("Fall Detection - Ceiling / Top-Down GUI"); self.resize(1200,720)
        self.cameras=[]; self.load_config()
        self.list=QListWidget(self); self.preview=QLabel(self); self.preview.setAlignment(Qt.AlignCenter); self.preview.setText("Preview")
        self.stats=QLabel(self); self.stats.setText("-")
        self.btn_add=QPushButton("Add"); self.btn_edit=QPushButton("Edit"); self.btn_del=QPushButton("Delete")
        self.btn_start=QPushButton("Start"); self.btn_stop=QPushButton("Stop")
        left=QVBoxLayout(); left.addWidget(self.list,1); lbtn=QHBoxLayout()
        lbtn.addWidget(self.btn_add); lbtn.addWidget(self.btn_edit); lbtn.addWidget(self.btn_del)
        left.addLayout(lbtn); left.addWidget(self.stats)
        right=QVBoxLayout(); right.addWidget(self.preview,1); rbtn=QHBoxLayout()
        rbtn.addWidget(self.btn_start); rbtn.addWidget(self.btn_stop); right.addLayout(rbtn)
        central=QWidget(self); lay=QHBoxLayout(central); lay.addLayout(left,1); lay.addLayout(right,2); self.setCentralWidget(central)
        self.btn_add.clicked.connect(self.add_camera); self.btn_edit.clicked.connect(self.edit_camera)
        self.btn_del.clicked.connect(self.delete_camera); self.btn_start.clicked.connect(self.start_camera)
        self.btn_stop.clicked.connect(self.stop_camera)
        self.worker=None; self.refresh_list()
    def load_config(self):
        if os.path.exists("cameras.json"):
            with open("cameras.json","r",encoding="utf-8") as f: self.cameras=json.load(f)
        else: self.cameras=[]
    def save_config(self):
        with open("cameras.json","w",encoding="utf-8") as f: json.dump(self.cameras,f,ensure_ascii=False,indent=2)
    def refresh_list(self):
        self.list.clear()
        for cam in self.cameras: self.list.addItem(cam.get("name", cam.get("source","camera")))
    def add_camera(self):
        dlg=CameraDialog(self)
        if dlg.exec_()==QDialog.Accepted: self.cameras.append(dlg.to_dict()); self.save_config(); self.refresh_list()
    def edit_camera(self):
        idx=self.list.currentRow()
        if idx<0: return
        dlg=CameraDialog(self,self.cameras[idx])
        if dlg.exec_()==QDialog.Accepted: self.cameras[idx]=dlg.to_dict(); self.save_config(); self.refresh_list()
    def delete_camera(self):
        idx=self.list.currentRow()
        if idx<0: return
        if self.worker is not None:
            QMessageBox.warning(self,"Busy","Остановите текущую камеру перед удалением."); return
        del self.cameras[idx]; self.save_config(); self.refresh_list()
    def start_camera(self):
        idx=self.list.currentRow()
        if idx<0: QMessageBox.information(self,"Info","Выберите камеру."); return
        if self.worker is not None: QMessageBox.information(self,"Info","Камера уже запущена."); return
        cam=self.cameras[idx]; self.worker=CameraWorker(cam)
        self.worker.frame_ready.connect(self.on_frame); self.worker.error.connect(self.on_error); self.worker.finished.connect(self.on_finished)
        self.worker.start()
    def stop_camera(self):
        if self.worker: self.worker.stop()
    def on_frame(self, frame_bgr, stats: dict):
        self.preview.setPixmap(np_to_qpixmap(frame_bgr)); self.stats.setText(f"Falls: {stats.get('falls',0)}")
    def on_error(self, msg): QMessageBox.critical(self,"Error",msg)
    def on_finished(self): self.worker=None

def main():
    app=QApplication(sys.argv); w=MainWindow(); w.show(); sys.exit(app.exec_())

if __name__=="__main__": main()