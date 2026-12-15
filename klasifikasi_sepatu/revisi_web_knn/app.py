"""Backend FastAPI untuk LAB-CV // UTM: menggabungkan mesin ML proyek utama (model_knn.py)
dengan modul deteksi gerakan & kamera real-time yang terpisah (motion_detector.py + camera_worker.py).
"""

import asyncio
import json
import os
import socket
import threading
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from io import BytesIO
from time import perf_counter
from typing import Any, Dict, List, Optional, Set, Union

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

# Mesin Machine Learning proyek utama (terpisah dari detektor gerakan)
from ekstraksi_fitur_rgb_glcm import ekstrak_fitur_klasik
from model_knn import BASE, FEATURE_COLS, train

# Modul deteksi gerakan & kamera real-time (terpisah dari ML)
from camera_worker import CameraMonitorService

bundle_lock = threading.Lock()
monitor_service: Optional[CameraMonitorService] = None
ws_clients: Set[WebSocket] = set()
main_loop: Optional[asyncio.AbstractEventLoop] = None


def _broadcast_from_thread(payload: Dict[str, Any]) -> None:
    if main_loop is None or not ws_clients:
        return

    async def _send_all() -> None:
        dead: List[WebSocket] = []
        for ws in list(ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            ws_clients.discard(ws)

    asyncio.run_coroutine_threadsafe(_send_all(), main_loop)


def _classify_bgr_using_main_ml(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """Menjalankan pipeline ML proyek utama pada frame BGR hasil tangkapan kamera."""
    rgb = frame_bgr[:, :, ::-1]
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    buf.seek(0)
    values = ekstrak_fitur_klasik(buf)["fitur_24_lengkap"]

    with bundle_lock:
        bundle = app.state.bundle
    res = predict_vector(values, "camera_roi_shoes.png", bundle)
    k_val = int(res["k"])
    votes_rapi = sum(1 for n in res["neighbors"] if n["label"] == "Rapi")
    votes_berantakan = k_val - votes_rapi
    return {
        "label": res["prediction"],
        "k": k_val,
        "votes": {
            "Rapi": votes_rapi,
            "Berantakan": votes_berantakan,
            "pct_Rapi": round(100.0 * votes_rapi / max(1, k_val), 1),
            "pct_Berantakan": round(100.0 * votes_berantakan / max(1, k_val), 1),
        },
        "neighbors": res["neighbors"],
        "features": res["features"],
        "duration_ms": res["inference_ms"],
    }


def _get_accuracy_from_main_ml() -> Dict[str, Any]:
    with bundle_lock:
        _, _, report = app.state.bundle
    return {
        "active_k": int(report["k"]),
        "active_accuracy": float(report["metrics"]["accuracy"]["mean"]),
        "active_f1_macro": float(report["metrics"]["f1"]["mean"]),
    }


def _set_k_in_main_ml(k: int) -> None:
    new_bundle = train(k)
    with bundle_lock:
        app.state.bundle = new_bundle


def _get_k_from_main_ml() -> int:
    with bundle_lock:
        _, _, report = app.state.bundle
    return int(report["k"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    global monitor_service, main_loop
    main_loop = asyncio.get_running_loop()
    app.state.bundle = await run_in_threadpool(train)
    monitor_service = CameraMonitorService(
        classify_bgr_fn=_classify_bgr_using_main_ml,
        get_accuracy_fn=_get_accuracy_from_main_ml,
        set_k_fn=_set_k_in_main_ml,
        get_k_fn=_get_k_from_main_ml,
        camera_index="browser",
    )
    monitor_service.add_listener(_broadcast_from_thread)
    yield
    if monitor_service is not None:
        monitor_service.stop_monitoring()


app = FastAPI(title="LAB-CV UTM | KNN 24 Fitur + Real-Time Motion Detection", lifespan=lifespan)
app.mount("/dataset", StaticFiles(directory=BASE / "dataset", check_dir=False), name="dataset")


class ConfigUpdate(BaseModel):
    k: Optional[int] = Field(default=None, ge=1, le=116)
    camera_source: Optional[Union[int, str]] = None
    sensitivity: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    countdown_sec: Optional[float] = Field(default=None, ge=1.0, le=15.0)
    cooldown_sec: Optional[float] = Field(default=None, ge=1.0, le=30.0)
    history_retention_hours: Optional[float] = Field(default=None, ge=0.0, le=8760.0)
    roi_human: Optional[List[float]] = None
    roi_shoes: Optional[List[float]] = None
    preview_enabled: Optional[bool] = None


class BrowserStart(BaseModel):
    preview_enabled: bool = True


class HistoryDeleteRequest(BaseModel):
    mode: str = Field(..., pattern="^(all|range|before|older_than)$")
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    older_than_minutes: Optional[int] = Field(default=None, ge=1, le=10080)


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


@app.get("/motion")
def index_motion():
    return FileResponse(BASE / "index.html")


@app.get("/assets/peringatan_berantakan.mp3")
def warning_audio():
    return FileResponse(BASE / "assets" / "peringatan_berantakan.mp3", media_type="audio/mpeg")


@app.get("/api/dataset")
def dataset():
    with bundle_lock:
        _, records, report = app.state.bundle
    return {"evaluation": report, "data": records}


@app.post("/api/retrain")
def retrain(k: Optional[int] = None):
    try:
        bundle = train(k)
    except (ValueError, OSError, KeyError) as e:
        raise HTTPException(400, str(e)) from e
    with bundle_lock:
        app.state.bundle = bundle
    if monitor_service is not None:
        monitor_service._notify()
    return {"evaluation": bundle[2], "data": bundle[1]}


def predict_bytes(content, filename, bundle):
    t0 = perf_counter()
    try:
        with Image.open(BytesIO(content)) as im:
            if im.width < 2 or im.width * im.height > 20_000_000:
                raise ValueError("Dimensi citra tidak didukung.")
        values = ekstrak_fitur_klasik(BytesIO(content))["fitur_24_lengkap"]
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise HTTPException(400, "Citra tidak valid atau melebihi 20 megapiksel.") from e
    return predict_vector(values, filename, bundle, started_at=t0)


def predict_vector(values, filename, bundle, started_at=None):
    t0 = started_at if started_at is not None else perf_counter()
    model, records, report = bundle
    x = np.round(np.asarray(values, dtype=float), 4).reshape(1, -1)
    z = model.named_steps["scaler"].transform(x)
    knn = model.named_steps["knn"]
    prediction = str(knn.predict(z)[0])
    dists, indices = knn.kneighbors(z)
    neighbors = [
        {
            "name": records[i]["Nama_Sampel"],
            "path": records[i]["Folder_Path"],
            "label": records[i]["Label_Kelas"],
            "distance": round(float(d), 6),
            "features": {c: float(records[i][c]) for c in FEATURE_COLS},
            "z_features": dict(
                zip(
                    FEATURE_COLS,
                    model.named_steps["scaler"].transform([[float(records[i][c]) for c in FEATURE_COLS]])[0].tolist(),
                )
            ),
        }
        for d, i in zip(dists[0], indices[0])
    ]
    return {
        "filename": filename,
        "prediction": prediction,
        "k": report["k"],
        "features": dict(zip(FEATURE_COLS, x[0].tolist())),
        "neighbors": neighbors,
        "nearest_distance": neighbors[0]["distance"],
        "vote_count": sum(n["label"] == prediction for n in neighbors),
        "z_features": dict(zip(FEATURE_COLS, z[0].tolist())),
        "inference_ms": round((perf_counter() - t0) * 1000, 2),
    }


@app.get("/api/sample/{sample_id}")
def predict_sample(sample_id: str):
    with bundle_lock:
        bundle = app.state.bundle
    row = next((r for r in bundle[1] if r["No"] == sample_id), None)
    if row is None:
        raise HTTPException(404, "Sampel tidak ditemukan.")
    result = predict_vector([float(row[c]) for c in FEATURE_COLS], row["Nama_Sampel"], bundle)
    result.update({"training_sample": True, "actual_label": row["Label_Kelas"]})
    return result


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    try:
        data = await file.read(10 * 1024 * 1024 + 1)
        if not data or len(data) > 10 * 1024 * 1024:
            raise HTTPException(413, "File kosong atau melebihi 10 MB.")
        with bundle_lock:
            bundle = app.state.bundle
        return await run_in_threadpool(predict_bytes, data, file.filename, bundle)
    finally:
        await file.close()


# --- Endpoint Real-Time Event-Driven Motion Detection & Kamera ---

@app.get("/api/status")
async def get_status():
    assert monitor_service is not None
    return monitor_service.get_status()


@app.post("/api/monitoring/start")
async def start_monitoring(cfg: BrowserStart):
    assert monitor_service is not None
    try:
        token = await run_in_threadpool(monitor_service.start_monitoring, cfg.preview_enabled)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"session": token, "status": monitor_service.get_status()}


@app.post("/api/monitoring/stop")
async def stop_monitoring(request: Request):
    assert monitor_service is not None
    token = request.headers.get("X-Camera-Session", "")
    if not token:
        raise HTTPException(403, "Sesi kamera diperlukan.")
    try:
        await run_in_threadpool(monitor_service.stop_monitoring, token)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return monitor_service.get_status()


@app.post("/api/browser/frame")
async def browser_frame(request: Request):
    assert monitor_service is not None
    token = request.headers.get("X-Camera-Session", "")
    if not monitor_service.owns_browser_session(token):
        raise HTTPException(409, "Sesi kamera tidak aktif.")
    if request.headers.get("content-type", "").split(";")[0].strip() != "image/jpeg":
        raise HTTPException(415, "Frame harus berupa JPEG.")
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > 2 * 1024 * 1024:
            raise HTTPException(413, "Frame terlalu besar.")
    def decode():
        try:
            with Image.open(BytesIO(data)) as im:
                if im.format != "JPEG" or im.width < 2 or im.height < 2 or im.width * im.height > 2_100_000:
                    raise ValueError("Resolusi atau format tidak didukung.")
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or not frame.size:
                raise ValueError("Frame JPEG rusak.")
            return frame
        except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Frame JPEG tidak valid.") from exc
    frame = await run_in_threadpool(decode)
    if not monitor_service.push_browser_frame(token, frame):
        raise HTTPException(409, "Sesi kamera sudah berakhir.")
    return Response(status_code=204)


@app.post("/api/capture/manual")
async def manual_capture(request: Request):
    assert monitor_service is not None
    if not monitor_service.owns_browser_session(request.headers.get("X-Camera-Session", "")):
        raise HTTPException(409, "Sesi monitoring belum aktif.")
    if not monitor_service.camera_connected:
        raise HTTPException(409, "Belum ada gambar kamera.")
    monitor_service.trigger_manual_capture()
    return {"ok": True, "message": "Pengambilan foto manual dijadwalkan."}


@app.post("/api/config")
async def update_config(cfg: ConfigUpdate):
    assert monitor_service is not None
    try:
        return await run_in_threadpool(monitor_service.update_config, cfg.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/cameras")
async def list_cameras():
    assert monitor_service is not None
    return {"active": "browser", "cameras": [], "mode": "browser"}


@app.post("/api/history/delete")
async def delete_history(req: HistoryDeleteRequest):
    assert monitor_service is not None
    try:
        res = monitor_service.delete_history(
            mode=req.mode,
            start_time=req.start_time,
            end_time=req.end_time,
            older_than_minutes=req.older_than_minutes,
        )
        return {"ok": True, **res, "status": monitor_service.get_status()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/preview/frame")
async def get_preview_frame():
    assert monitor_service is not None
    if not (monitor_service.preview_enabled and monitor_service.is_monitoring and monitor_service.camera_connected):
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    jpg = monitor_service.get_latest_preview_jpeg()
    if not jpg:
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        if monitor_service is not None:
            await websocket.send_json(monitor_service.get_status())
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_clients.discard(websocket)
    except Exception:
        ws_clients.discard(websocket)


# --- Endpoint ESP32-CAM bawaan proyek utama ---

def _normalize_esp32_url(url: str) -> str:
    clean = (url or "http://192.168.4.1").strip().rstrip("/")
    if not clean.startswith(("http://", "https://")):
        clean = "http://" + clean
    return clean


def _discover_esp32_sync():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(1.5)
            sock.sendto(b"SHOESENSE_DISCOVER", ("255.255.255.255", 4210))
            data, addr = sock.recvfrom(1024)
            text = data.decode("utf-8", errors="ignore").strip()
            try:
                info = json.loads(text)
                ip = info.get("ip") or addr[0]
            except json.JSONDecodeError:
                info = {"raw": text}
                ip = addr[0]
            return {"found": True, "url": f"http://{ip}", "method": "udp", "info": info}
    except OSError:
        pass

    for candidate in ("http://192.168.4.1", "http://shoesense-cam.local"):
        try:
            with urllib.request.urlopen(f"{candidate}/status", timeout=2.0) as resp:
                info = json.loads(resp.read().decode("utf-8", errors="ignore"))
                return {"found": True, "url": candidate, "method": "http", "info": info}
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            continue

    return {"found": False, "url": "http://192.168.4.1", "method": None, "info": None}


@app.get("/api/esp32/discover")
async def esp32_discover():
    return await run_in_threadpool(_discover_esp32_sync)


@app.get("/api/esp32/capture")
async def esp32_capture(url: str = "http://192.168.4.1"):
    base_url = _normalize_esp32_url(url)

    def _fetch():
        with urllib.request.urlopen(f"{base_url}/capture", timeout=6.0) as resp:
            return resp.read()

    try:
        img_bytes = await run_in_threadpool(_fetch)
        return Response(content=img_bytes, media_type="image/jpeg")
    except (OSError, urllib.error.URLError) as e:
        raise HTTPException(502, f"Gagal mengambil foto dari ESP32 ({base_url}): {e}") from e


@app.get("/api/esp32/led")
async def esp32_led(url: str = "http://192.168.4.1", state: str = "off"):
    base_url = _normalize_esp32_url(url)
    led_state = "on" if state == "on" else "off"

    def _toggle():
        with urllib.request.urlopen(f"{base_url}/led?state={led_state}", timeout=2.5) as resp:
            return resp.read().decode("utf-8", errors="ignore")

    try:
        res = await run_in_threadpool(_toggle)
        return {"ok": True, "state": led_state, "response": res}
    except (OSError, urllib.error.URLError) as e:
        raise HTTPException(502, f"Gagal mengontrol LED ESP32 ({base_url}): {e}") from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8063)))
