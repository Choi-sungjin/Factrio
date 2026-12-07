"""AprilTag 36h11 이미지 생성·검출·자세 추정 (OpenCV aruco).

카메라: Isaac sensor_color, 640x480, fx=fy=457.6, 주점 (320, 240) — 장면에서 잰 값.
"""
from pathlib import Path

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
MARKER_PX, MARGIN_PX = 160, 20          # 텍스처 200 px 중 검은 사각형 160 px
K = np.array([[457.6, 0, 320], [0, 457.6, 240], [0, 0, 1]], float)
# USD 카메라(-Z가 앞, +Y가 위) ↔ OpenCV 카메라(+Z가 앞, +Y가 아래)
USD_FROM_CV = np.diag([1., -1., -1.])


def make_tag_png(tag_id, path):
    path = Path(path)
    if not path.exists():
        marker = cv2.aruco.generateImageMarker(DICT, tag_id, MARKER_PX, borderBits=1)
        img = cv2.copyMakeBorder(marker, MARGIN_PX, MARGIN_PX, MARGIN_PX, MARGIN_PX, cv2.BORDER_CONSTANT, value=255)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
    return path


def marker_size(quad_size):
    """정사각형 판 한 변(m) → 검은 사각형 한 변(m)."""
    return quad_size * MARKER_PX / (MARKER_PX + 2 * MARGIN_PX)


def detect(rgb, size_m):
    """RGB 배열 → {id: (중심 xyz(OpenCV 카메라, m), 회전행렬, 꼭짓점 픽셀)}."""
    gray = cv2.cvtColor(np.asarray(rgb)[:, :, :3], cv2.COLOR_RGB2GRAY)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        corners, ids, _ = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    else:   # Isaac 환경의 OpenCV는 예전 함수만 있다
        corners, ids, _ = cv2.aruco.detectMarkers(gray, DICT, parameters=cv2.aruco.DetectorParameters_create()
                                                  if hasattr(cv2.aruco, 'DetectorParameters_create')
                                                  else cv2.aruco.DetectorParameters())
    out = {}
    if ids is None:
        return out
    h = size_m / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    for c, i in zip(corners, ids.ravel()):
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float32), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out[int(i)] = (tvec.ravel(), cv2.Rodrigues(rvec)[0], c.reshape(4, 2))
    return out


def to_world(p_cv, cam_pos, cam_rot):
    """OpenCV 카메라 좌표의 점 → 월드 좌표. cam_rot은 USD 카메라 → 월드 회전."""
    return np.asarray(cam_pos) + np.asarray(cam_rot) @ (USD_FROM_CV @ np.asarray(p_cv))
