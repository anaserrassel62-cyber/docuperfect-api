import io
import os
import zipfile
from typing import List, Tuple

import cv2
import fitz
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

APP_VERSION = "1.1.0"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_DETECT_SIDE = 900
PDF_RENDER_DPI = 300  # Render PDF pages at print-friendly resolution

app = FastAPI(title="DocuPerfect HD Correction API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"service": "DocuPerfect HD API", "version": APP_VERSION, "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "service": "docuperfect-hd-api", "version": APP_VERSION}


def order_quad(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    return np.array(
        [p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]],
        dtype=np.float32,
    )


def detect_document_quad(image: np.ndarray):
    """
    Segment the dominant sheet using GrabCut, then fit a four-corner polygon.
    Detection runs on a reduced copy to keep free-tier memory use manageable.
    Returns (quad, confidence, method) or (None, 0, reason).
    """
    h0, w0 = image.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / float(max(h0, w0)))
    if scale < 1.0:
        small = cv2.resize(
            image, (max(2, round(w0 * scale)), max(2, round(h0 * scale))),
            interpolation=cv2.INTER_AREA
        )
    else:
        small = image.copy()

    h, w = small.shape[:2]
    if h < 120 or w < 120:
        return None, 0.0, "Image is too small for reliable page detection"

    # Leave a narrow border as definite background; the interior is probable foreground.
    mx = max(2, int(w * 0.012))
    my = max(2, int(h * 0.020))
    rect = (mx, my, max(2, w - 2 * mx), max(2, h - 2 * my))
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None, 0.0, "Automatic foreground segmentation did not converge"

    fg = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    kx = max(3, int(w * 0.008) // 2 * 2 + 1)
    ky = max(3, int(h * 0.008) // 2 * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0, "No page-shaped foreground region found"

    contour = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(contour) / float(w * h)
    if area_ratio < 0.18 or area_ratio > 0.985:
        return None, 0.0, "Detected region is not a plausible document page"

    perimeter = cv2.arcLength(contour, True)
    quad = None
    for epsilon in (0.020, 0.025, 0.030, 0.035, 0.040, 0.050):
        approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
            break

    method = "grabcut-quadrilateral"
    if quad is None:
        # Min-area rectangle is a conservative fallback; confidence is deliberately low.
        rect = cv2.minAreaRect(contour)
        quad = cv2.boxPoints(rect).astype(np.float32)
        method = "grabcut-min-area-fallback"

    quad = order_quad(quad)
    quad /= scale

    # Geometry sanity checks: reject degenerate or implausible transforms.
    tl, tr, br, bl = quad
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    if width < 100 or height < 100:
        return None, 0.0, "Detected page is too small"
    ratio = width / max(height, 1.0)
    if not (0.30 <= ratio <= 2.5):
        return None, 0.0, "Detected page proportions are implausible"

    # Heuristic confidence, not a machine-learning probability.
    confidence = min(0.98, max(0.40, 0.50 + area_ratio * 0.35))
    if method.endswith("fallback"):
