#!/usr/bin/env python3
"""
Desenvuelve un ojo VR180 (asumido equirect 180x180, la misma convencion que usa
build_vr180_maps en stereo3d.py) a una vista plana rectilinea, invirtiendo esa
misma formula. Aproximacion: el archivo real usa una malla propietaria de
YouTube ("ytmp"), no equirect puro -- se acepta el error geometrico.
"""
import cv2
import numpy as np


def equirect_to_flat(equirect_img, out_w, out_h, hfov_deg):
    eq_h, eq_w = equirect_img.shape[:2]
    px = (np.arange(out_w) + 0.5).reshape(1, out_w)
    py = (np.arange(out_h) + 0.5).reshape(out_h, 1)
    px = np.broadcast_to(px, (out_h, out_w))
    py = np.broadcast_to(py, (out_h, out_w))

    f = (out_w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    x = (px - out_w / 2.0) / f
    y = (out_h / 2.0 - py) / f
    r = np.sqrt(x**2 + y**2 + 1)
    X, Y, Z = x / r, y / r, 1 / r

    lat = np.arcsin(Y)
    lon = np.arctan2(X, Z)
    u = lon / np.pi + 0.5
    v = 0.5 - lat / np.pi

    map_x = (u * eq_w).astype(np.float32)
    map_y = (v * eq_h).astype(np.float32)
    return cv2.remap(equirect_img, map_x, map_y, cv2.INTER_LINEAR,
                      borderValue=(0, 0, 0))


if __name__ == "__main__":
    full = cv2.imread("full_0100.png")
    h, w = full.shape[:2]
    half = w // 2
    eq_L, eq_R = full[:, :half], full[:, half:]

    flat_L = equirect_to_flat(eq_L, 1280, 720, 65.0)
    flat_R = equirect_to_flat(eq_R, 1280, 720, 65.0)

    cv2.imwrite("test_eq_L.png", eq_L)
    cv2.imwrite("test_flat_L.png", flat_L)
    cv2.imwrite("test_flat_R.png", flat_R)
    cv2.imwrite("test_flat_LR.png", np.hstack([flat_L, flat_R]))
    print("listo")
