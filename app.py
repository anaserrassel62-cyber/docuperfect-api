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

APP_VERSION = "1.1.1"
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
        confidence = min(confidence, 0.58)
    return quad, confidence, method


def warp_document(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    width = max(2, min(width, 6000))
    height = max(2, min(height, 8500))

    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    result = cv2.warpPerspective(
        image, matrix, (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return result


def gentle_enhance(image: np.ndarray, mode: str = "natural") -> np.ndarray:
    # Keep source colors and all document marks. Avoid binarization and OCR rewriting.
    if mode == "none":
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.25 if mode == "natural" else 1.55, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    # Very mild unsharp mask, preserving colored stamps and handwriting.
    blur = cv2.GaussianBlur(enhanced, (0, 0), 0.7)
    enhanced = cv2.addWeighted(enhanced, 1.12, blur, -0.12, 0)
    return enhanced


def process_page(image: np.ndarray, enhance: str, upscale: bool):
    quad, confidence, method = detect_document_quad(image)
    if quad is None:
        # Do not crop or distort a page when detection is uncertain.
        output = image.copy()
        detected = False
        method = "original-preserved"
    else:
        output = warp_document(image, quad)
        detected = True

    output = gentle_enhance(output, enhance)
    if upscale:
        h, w = output.shape[:2]
        if max(h, w) < 5000:
            output = cv2.resize(output, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    meta = {
        "detected": detected,
        "confidence": round(float(confidence), 2),
        "method": method,
        "width": int(output.shape[1]),
        "height": int(output.shape[0]),
    }
    return output, meta


def image_to_png_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Could not encode corrected page")
    return encoded.tobytes()


@app.post("/api/correct")
async def correct_document(
    file: UploadFile = File(...),
    enhance: str = Form("natural"),
    upscale: bool = Form(False),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 20 MB")
    name = file.filename or "document"
    is_pdf = name.lower().endswith(".pdf") or file.content_type == "application/pdf"

    pdf = None
    if is_pdf:
        try:
            pdf = fitz.open(stream=data, filetype="pdf")
        except Exception:
            raise HTTPException(status_code=400, detail="Could not open this PDF")
        if pdf.page_count > MAX_PDF_PAGES:
            pdf.close()
            raise HTTPException(status_code=413, detail=f"PDF is limited to {MAX_PDF_PAGES} pages per request")
        page_count = pdf.page_count
        page_iter = None  # PDF pages are rendered one at a time to limit memory use.
    else:
        arr = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Unsupported or damaged image file")
        page_count = 1
        page_iter = [image]

    out_buffer = io.BytesIO()
    metadata = []
    safe_base = os.path.splitext(os.path.basename(name))[0] or "document"

    def render_pdf_pages(document):
        scale = PDF_RENDER_DPI / 72.0
        for pdf_page in document:
            pix = pdf_page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            yield arr

    try:
        pages_to_process = render_pdf_pages(pdf) if pdf is not None else page_iter
        with zipfile.ZipFile(out_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for index, page in enumerate(pages_to_process, start=1):
                result, meta = process_page(
                    page,
                    enhance if enhance in {"natural", "document", "none"} else "natural",
                    upscale,
                )
                meta["page"] = index
                meta["source_dpi"] = PDF_RENDER_DPI if pdf is not None else None
                metadata.append(meta)
                zf.writestr(
                    f"{safe_base}_corrected_page_{index:03d}.png",
                    image_to_png_bytes(result),
                )
            zf.writestr(
                "processing_report.json",
                __import__("json").dumps(metadata, ensure_ascii=False, indent=2),
            )
    finally:
        if pdf is not None:
            pdf.close()

    out_buffer.seek(0)
    headers = {"X-DocuPerfect-Pages": str(len(metadata))}
    return StreamingResponse(
        out_buffer,
        media_type="application/zip",
        headers={**headers, "Content-Disposition": f'attachment; filename="{safe_base}_corrected.zip"'},
    )
