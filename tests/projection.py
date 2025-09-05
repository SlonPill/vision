# projection.py
# -*- coding: utf-8 -*-
import numpy as np, cv2
from dataclasses import dataclass
from typing import Tuple

@dataclass
class PolarUnwrapCfg:
    center: Tuple[float,float]
    max_radius: float
    out_h: int
    out_w: int
    flags: int = cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR

def unwrap_polar(img, cfg: PolarUnwrapCfg):
    return cv2.warpPolar(img,(cfg.out_w,cfg.out_h),(cfg.center[0],cfg.center[1]),cfg.max_radius,cfg.flags+cv2.WARP_POLAR_LINEAR+cv2.INTER_LINEAR)

def map_points_cart_to_polar(xy_pts, cfg: PolarUnwrapCfg):
    cx,cy=cfg.center; dx=xy_pts[:,0]-cx; dy=xy_pts[:,1]-cy
    r=np.sqrt(dx*dx+dy*dy); theta=(np.arctan2(dy,dx)+2*np.pi)%(2*np.pi)
    u=theta*(cfg.out_w/(2*np.pi)); v=r*(cfg.out_h/cfg.max_radius); return np.stack([u,v],axis=1)

def map_points_polar_to_cart(u_pts, cfg: PolarUnwrapCfg):
    theta=u_pts[:,0]*(2*np.pi/cfg.out_w); r=u_pts[:,1]*(cfg.max_radius/cfg.out_h)
    x=cfg.center[0]+r*np.cos(theta); y=cfg.center[1]+r*np.sin(theta); return np.stack([x,y],axis=1)