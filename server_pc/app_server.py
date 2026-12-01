from fastapi import FastAPI, File, UploadFile, Request
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from contextlib import asynccontextmanager
import uvicorn
import asyncio
import base64
import uuid
import time
import json
import socket
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
from cachetools import TTLCache

from pipeline.layout import run_layout_mem, load_layout_model
from pipeline.preprocess import preprocess_base, preprocess_for_layout, preprocess_for_ocr
from pipeline.ocr import run_ocr_mem, load_ocr_model
from pipeline.export_word import build_docx_mem
from pipeline.llm_error_corrector import LlmCorrector

from dotenv import load_dotenv
load_dotenv()

# Đổi tên để tương thích với code phía dưới
preprocess_image = preprocess_base
export_word = build_docx_mem

# Tắt LLM để test pipeline thuần OCR/layout.
# Đổi thành True nếu muốn bật lại hậu xử lý LLM sau này.
ENABLE_LLM_POST_EDITING = False
llm_corrector = None
if ENABLE_LLM_POST_EDITING:
    GOOGLE_API_KEY_HARDCODED = os.getenv("GOOGLE_API_KEY", "")
    if GOOGLE_API_KEY_HARDCODED:
        llm_corrector = LlmCorrector(api_key=GOOGLE_API_KEY_HARDCODED)
        print("[INIT] LLM corrector đã bật")
    else:
        print("[INIT] LLM corrector TẮT (không có GOOGLE_API_KEY)")
else:
    print("[INIT] LLM corrector TẮT theo cấu hình ENABLE_LLM_POST_EDITING=False")

#  CẤU HÌNH
BASE_DIR       = Path(__file__).resolve().parent
OUTPUT_FOLDER  = BASE_DIR / "data" / "output"
MAX_QUEUE_SIZE = 10     # Số job tối đa trong hàng đợi
JOB_TTL        = 1800   # Kết quả job sống tối đa 30 phút trong RAM
PI_BUFFER_TTL  = 600    # Buffer ảnh Pi tự xóa sau 10 phút nếu không được lấy

#  ASYNC-SAFE TTL CACHE
#  Bọc cachetools.TTLCache bằng asyncio.Lock khởi tạo Lazy (Lazy Initialization) để tránh lỗi "attached to a different loop" trên Python 3.10+
class AsyncTTLCache:
    """
    TTLCache thread-safe cho asyncio.
    Dùng kỹ thuật Lazy Initialization cho asyncio.Lock để đảm bảo Lock luôn được tạo và gắn chính xác vào Event Loop đang chạy thực sự.
    """
    def __init__(self, maxsize: int, ttl: int):
        self._cache = TTLCache(maxsize=maxsize, ttl=ttl)
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        """Tạo khóa an toàn ngay tại thời điểm được gọi lần đầu tiên."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def set(self, key, value):
        async with self._get_lock():
            self._cache[key] = value

    async def get(self, key, default=None):
        async with self._get_lock():
            return self._cache.get(key, default)

    async def pop(self, key, default=None):
        async with self._get_lock():
            return self._cache.pop(key, default)

    async def contains(self, key) -> bool:
        async with self._get_lock():
            return key in self._cache

    async def size(self) -> int:
        async with self._get_lock():
            return len(self._cache)

    # Cho phép dùng trực tiếp như dict trong các hàm đồng bộ (ai_worker chạy trong executor)
    # Chỉ dùng khi CHẮC CHẮN không có concurrent access từ async context
    def _sync_set(self, key, value):
        self._cache[key] = value

    def _sync_get(self, key, default=None):
        return self._cache.get(key, default)


#  BIẾN GLOBAL
layout_model  = None
ocr_model     = None
job_queue: asyncio.Queue = None

# Khởi tạo sau khi asyncio event loop đã chạy (trong lifespan)
job_results: AsyncTTLCache  = None
pi_buffers: AsyncTTLCache   = None

# Lưu preview ảnh gốc (JPEG bytes → base64) của mỗi job để broadcast
# cho Web UI hiển thị trong dialog "Xử lý ảnh tiếp theo?"
# key = job_id, value = base64 string ảnh gốc
job_previews: AsyncTTLCache = None

# Hàng đợi ảnh chờ xác nhận — sau khi ai_worker xử lý xong 1 ảnh,
# worker tạm dừng và chờ Web UI confirm trước khi lấy job tiếp theo.
# pending_confirm: asyncio.Event — set() khi user bấm "Xử lý tiếp" HOẶC "Bỏ qua"
# skip_event:      asyncio.Event — set() CHỈ khi user bấm "Bỏ qua"
#   Worker dùng skip_event để phân biệt 2 hành động, tránh xử lý thẳng sau skip.
pending_confirm: asyncio.Event = None
skip_event:      asyncio.Event = None

# job_id của job tiếp theo trong queue (để broadcast preview cho Web UI)
next_job_preview_b64: str = None

#  WEBSOCKET CONNECTION MANAGER
class ConnectionManager:
    """
    Quản lý tất cả Web UI đang kết nối qua WebSocket.
    - broadcast()      : Gửi binary frame video tới tất cả client
    - broadcast_text() : Gửi JSON notification tới tất cả client
    Tự động dọn sạch connection chết sau mỗi lần broadcast.
    """
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WS] Web UI kết nối. Tổng: {len(self.active_connections)} client")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"[WS] Web UI ngắt kết nối. Còn lại: {len(self.active_connections)} client")

    # (song song — không block nhau):
    async def broadcast(self, message: bytes):
        if not self.active_connections:
            return
        results = await asyncio.gather(
            *[conn.send_bytes(message) for conn in self.active_connections],
            return_exceptions=True
        )
        dead = [
            conn for conn, result in zip(self.active_connections, results)
            if isinstance(result, Exception)
        ]
        for conn in dead:
            self.disconnect(conn)

    async def broadcast_text(self, message: str):
        """Gửi JSON text (notification) cho tất cả Web UI, tự dọn connection chết."""
        dead = []
        for conn in self.active_connections:
            try:
                await conn.send_text(message)
            except Exception:
                dead.append(conn)
        for conn in dead:
            self.disconnect(conn)

stream_manager = ConnectionManager()

#  AI PIPELINE (ĐỒNG BỘ — chạy trong ThreadPoolExecutor)
def run_ai_pipeline(img_bgr: np.ndarray, job_id: str = None) -> dict:
    """
    Toàn bộ pipeline AI chạy đồng bộ trong threadpool để không block event loop.
    Trả về dict chứa kết quả layout, OCR, file Word dạng base64 và timing.

    Pipeline:
        1. preprocess_base     → warp + deskew ảnh gốc
        2. preprocess_for_layout → resize về max_width cho YOLO
        3. run_layout_mem      → detect bbox trên img_layout
        4. scale bbox          → chuyển tọa độ sang không gian img_ocr
        5. preprocess_for_ocr  → enhance contrast/sharpness cho VietOCR
        6. run_ocr_mem         → crop + OCR từng dòng
        7. LLM post-editing    → sửa lỗi bằng Gemini (tuỳ chọn)
        8. build_docx_mem      → xuất file Word

    Ghi chú về scale bbox (bước 4):
        YOLO chạy trên img_layout (đã resize về max_width=1400).
        Nó trả về tọa độ bbox theo không gian của img_layout.
        preprocess_for_ocr cũng resize về max_width=1400 nhưng bắt đầu
        từ img_warped (ảnh đã warp, không copy từ img_layout) nên có thể
        khác kích thước nếu CLAHE/bilateral thay đổi kích thước — thực tế
        không xảy ra, nhưng để an toàn ta luôn kiểm tra và scale nếu lệch.
    """
    timings = {}
    if not job_id:
        job_id = uuid.uuid4().hex

    # ── Bước 1: Tiền xử lý cơ bản ────────────────────────────────────────────
    t0 = time.perf_counter()

    img_warped = preprocess_base(img_bgr)

    # img_layout: ảnh YOLO sẽ chạy trên đây — giữ màu, chỉ resize
    img_layout = preprocess_for_layout(img_warped.copy())

    timings["preprocess_sec"] = round(time.perf_counter() - t0, 4)

    layout_h, layout_w = img_layout.shape[:2]
    print(f"[PIPELINE] Bước 1 xong | img_layout={layout_w}x{layout_h}")

    # ── Bước 2: Layout detection (YOLO) ──────────────────────────────────────
    t0 = time.perf_counter()

    boxes_list, annotated_img = run_layout_mem(
        img_layout, model=layout_model, conf=0.1, debug=True
    )

    timings["layout_sec"] = round(time.perf_counter() - t0, 4)
    print(f"[PIPELINE] Bước 2 xong | Detect được {len(boxes_list)} box")
    for b in boxes_list:
        bbox_int = [int(v) for v in b["bbox"]]
        print(f"  label={b['label']:<12} score={b.get('score', 0):.2f}  bbox={bbox_int}")

    # ── Bước 3a: Preprocess OCR (enhance sau khi đã có bbox đúng) ────────────
    t0_pre = time.perf_counter()

    # QUAN TRỌNG: preprocess_for_ocr nhận img_layout (không phải img_warped)
    # để đảm bảo kích thước đầu ra khớp với tọa độ bbox YOLO trả về.
    # preprocess_for_ocr sẽ KHÔNG resize thêm vì img_layout đã <= max_width.
    img_ocr = preprocess_for_ocr(img_layout.copy())

    ocr_h, ocr_w = img_ocr.shape[:2]
    print(f"[PIPELINE] Bước 3a xong | img_ocr={ocr_w}x{ocr_h}")

    # ── Bước 3b: Scale bbox nếu kích thước vẫn lệch ──────────────────────────
    # Trường hợp bình thường: scale_x = scale_y = 1.0 → không tốn chi phí.
    # Trường hợp lệch (hiếm): scale toàn bộ bbox sang không gian img_ocr.
    if (ocr_w, ocr_h) != (layout_w, layout_h):
        scale_x = ocr_w / layout_w
        scale_y = ocr_h / layout_h
        print(f"[PIPELINE] ⚠ Kích thước lệch! scale_x={scale_x:.4f}, scale_y={scale_y:.4f} — đang scale bbox...")
        scaled_boxes = []
        for b in boxes_list:
            x1, y1, x2, y2 = b["bbox"]
            scaled_boxes.append({
                **b,
                "bbox": [
                    x1 * scale_x,
                    y1 * scale_y,
                    x2 * scale_x,
                    y2 * scale_y,
                ]
            })
        boxes_list = scaled_boxes
    else:
        print("[PIPELINE] Kích thước khớp — không cần scale bbox")

    timings["preprocess_sec"] += round(time.perf_counter() - t0_pre, 4)

    # ── Bước 3c: OCR (VietOCR) ───────────────────────────────────────────────
    t0 = time.perf_counter()

    ocr_res_raw = run_ocr_mem(img_ocr, boxes_list, predictor=ocr_model)

    timings["ocr_sec"] = round(time.perf_counter() - t0, 4)

    n_items = len(ocr_res_raw.get("content_with_labels", []))
    n_lines = len(ocr_res_raw.get("content", []))
    print(f"[PIPELINE] Bước 3 xong | content_with_labels={n_items}  content={n_lines}")

    if n_items == 0:
        print("[PIPELINE] ⚠ OCR không trả về text nào! "
              "Kiểm tra: (1) bbox có nằm trong ảnh không, "
              "(2) _split_block_into_lines có trả về dòng không, "
              "(3) _filter_pred có lọc sạch không.")

    # ── Bước 4: LLM Post-Editing (tuỳ chọn) ─────────────────────────────────
    t0 = time.perf_counter()

    if llm_corrector is not None and ocr_res_raw.get("content_with_labels"):
        try:
            corrected_items = llm_corrector.correct_text(
                ocr_res_raw["content_with_labels"]
            )
            ocr_res_raw["content_with_labels"] = corrected_items
            ocr_res_raw["content"] = [
                item.get("text", "") for item in corrected_items
            ]
            print("[PIPELINE] LLM post-editing thành công")
        except Exception as e:
            print(f"[PIPELINE] ⚠ Lỗi LLM post-editing (bỏ qua): {e}")

    timings["llm_sec"] = round(time.perf_counter() - t0, 4)

    # ── Bước 5: Xuất file Word ────────────────────────────────────────────────
    t0 = time.perf_counter()

    doc_stream = build_docx_mem([{
        "content":             ocr_res_raw["content"],
        "content_with_labels": ocr_res_raw["content_with_labels"],
    }])

    timings["export_docx_sec"] = round(time.perf_counter() - t0, 4)

    # ── Encode kết quả sang base64 ────────────────────────────────────────────
    doc_b64 = base64.b64encode(doc_stream.read()).decode()

    _, buf = cv2.imencode(".jpg", annotated_img)
    layout_img_b64 = base64.b64encode(buf).decode()

    # ── Tổng kết timing ───────────────────────────────────────────────────────
    total = sum(timings.values())
    print(
        f"[PIPELINE] Tổng={total:.2f}s | "
        f"pre={timings['preprocess_sec']}s "
        f"layout={timings['layout_sec']}s "
        f"ocr={timings['ocr_sec']}s "
        f"llm={timings['llm_sec']}s "
        f"docx={timings['export_docx_sec']}s"
    )

    return {
        "layout": [{"image": "capture.jpg", "boxes": boxes_list}],
        "ocr": [{
            "image":               "capture.jpg",
            "content":             ocr_res_raw["content"],
            "content_with_labels": ocr_res_raw["content_with_labels"],
        }],
        "docx_filename":    f"ket_qua_{job_id[:6]}.docx",
        "docx_base64":      doc_b64,
        "job_id":           job_id,
        "layout_image_url": f"data:image/jpeg;base64,{layout_img_b64}",
        "timings":          timings,
    }

#  AI WORKER (ASYNC — chạy ngầm, nhận job từ queue)
async def ai_worker():
    """
    Coroutine chạy ngầm suốt vòng đời server.

    Quy trình:
      1. Lấy job từ job_queue (FIFO — tuần tự).
      2. Chạy pipeline AI trong threadpool.
      3. Broadcast kết quả + preview lên tất cả Web UI.
      4. CHỜ người dùng xác nhận (bấm "Xử lý tiếp") trước khi
         lấy job tiếp theo từ queue.

    Cơ chế này áp dụng cho cả ảnh từ Pi lẫn web upload.
    """
    print("[WORKER] AI Worker đã sẵn sàng nhận job!")
    while True:
        job_id, img_bgr = await job_queue.get()
        await job_results.set(job_id, {"status": "processing"})
        print(f"[WORKER] Bắt đầu xử lý job: {job_id[:8]}... (queue còn {job_queue.qsize()} job)")

        try:
            loop   = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, run_ai_pipeline, img_bgr, job_id)
            await job_results.set(job_id, {"status": "done", "data": result})
            print(f"[WORKER] Hoàn thành job: {job_id[:8]}")

            # Broadcast kết quả + preview lên Web UI
            # Web UI sẽ hiện dialog xác nhận trước khi cho phép xử lý job tiếp
            notification = json.dumps({
                "type":       "job_done",
                "job_id":     job_id,
                "queue_size": job_queue.qsize(),
                "layout_image_url": result.get("layout_image_url", ""),
                "docx_filename":    result.get("docx_filename", ""),
            })
            await stream_manager.broadcast_text(notification)

        except Exception as e:
            print(f"[WORKER] Lỗi job {job_id[:8]}: {e}")
            await job_results.set(job_id, {"status": "error", "error": str(e)})
            # Broadcast lỗi để Web UI biết
            await stream_manager.broadcast_text(json.dumps({
                "type":   "job_error",
                "job_id": job_id,
                "error":  str(e),
            }))

        finally:
            job_queue.task_done()

        # Sau mỗi job: nếu còn job trong queue → hỏi Web UI liên tục cho đến khi
        # user bấm "Xử lý tiếp" (không phải "Bỏ qua").
        while job_queue.qsize() > 0:
            queue_count = job_queue.qsize()
            print(f"[WORKER] Còn {queue_count} ảnh trong queue — chờ xác nhận từ Web UI...")

            # Peek job đầu queue để hiển thị preview
            next_job_id    = None
            next_image_b64 = None
            try:
                items = list(job_queue._queue)
                if items:
                    next_job_id, next_image = items[0]
                    _, buffer = cv2.imencode('.jpg', next_image)
                    next_image_b64 = base64.b64encode(buffer).decode('utf-8')
                    print(f"[WORKER] Peek job tiếp theo: {next_job_id[:8]}")
            except Exception as e:
                print(f"[WORKER] Lỗi khi peek image: {e}")

            # Broadcast queue_pending với preview ảnh tiếp theo
            await stream_manager.broadcast_text(json.dumps({
                "type":           "queue_pending",
                "queue_size":     queue_count,
                "next_job_id":    next_job_id,
                "next_image_b64": next_image_b64,
            }))

            # Chờ user quyết định (confirm HOẶC skip — cả 2 đều set pending_confirm)
            pending_confirm.clear()
            skip_event.clear()
            await pending_confirm.wait()

            if skip_event.is_set():
                # User bấm "Bỏ qua" — job đã bị xóa bởi /skip_next, hỏi lại vòng tiếp
                print("[WORKER] User bỏ qua — hỏi lại về job tiếp theo trong queue")
            else:
                # User bấm "Xử lý tiếp" — thoát vòng lặp, worker lấy job kế tiếp
                print("[WORKER] Người dùng xác nhận — tiếp tục xử lý job tiếp theo")
                break

#  LIFESPAN — Quản lý khởi động & tắt server
@asynccontextmanager
async def lifespan(app: FastAPI):
    global layout_model, ocr_model, job_queue, job_results, pi_buffers, pending_confirm, skip_event, job_previews

    # Khởi tạo AsyncTTLCache SAU KHI event loop đã chạy
    job_results  = AsyncTTLCache(maxsize=200, ttl=JOB_TTL)
    pi_buffers   = AsyncTTLCache(maxsize=20,  ttl=PI_BUFFER_TTL)
    job_previews = AsyncTTLCache(maxsize=50,  ttl=JOB_TTL)

    print("[INIT] Đang tải model YOLO...")
    layout_model = load_layout_model()
    print("[INIT] Đang tải model VietOCR...")
    ocr_model = load_ocr_model()
    # print("[INIT] TẠM THỜI VÔ HIỆU HÓA TẤT CẢ MODEL")

    job_queue = asyncio.Queue()
    pending_confirm = asyncio.Event()
    pending_confirm.set()  # Mặc định: không chờ confirm khi queue trống
    skip_event = asyncio.Event()  # Phân biệt skip vs confirm
    asyncio.create_task(ai_worker()) # ĐÃ KÍCH HOẠT LẠI
    # print("[INIT] TẠM THỜI VÔ HIỆU HÓA AI WORKER")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    print("[INIT] Server sẵn sàng phục vụ!")
    yield

    # Cleanup khi server tắt
    print("[SHUTDOWN] Đang dọn dẹp tài nguyên...")
    layout_model = None
    ocr_model    = None
    print("[SHUTDOWN] Hoàn tất.")

#  KHỞI TẠO APP
app       = FastAPI(title="DocScan AI API", lifespan=lifespan)
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

#  ROUTES — HTTP
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Trả về trang Web UI chính."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
async def health():
    """
    Endpoint kiểm tra sức khỏe server.
    Frontend dùng để hiển thị trạng thái online/offline.
    """
    return JSONResponse(content={
        "status":     "ok",
        "queue_size": job_queue.qsize() if job_queue else 0,
    })


@app.post("/process")
async def process(image: UploadFile = File(...)):
    """
    Nhận ảnh từ Web UI → validate → xếp hàng → trả job_id ngay lập tức.
    Frontend dùng job_id để polling /result/{job_id}.
    """
    # Kiểm tra hàng đợi trước khi nhận thêm job
    if job_queue.qsize() >= MAX_QUEUE_SIZE:
        print(f"[QUEUE] Từ chối — hàng đợi đầy ({job_queue.qsize()}/{MAX_QUEUE_SIZE})")
        return JSONResponse(
            status_code=429,
            content={"status": "error", "error": "Server đang bận, vui lòng thử lại sau."}
        )

    try:
        file_bytes = await image.read()
        nparr      = np.frombuffer(file_bytes, np.uint8)
        img_bgr    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "File không phải ảnh hợp lệ."}
            )

        job_id = uuid.uuid4().hex
        await job_results.set(job_id, {"status": "queued"})

        # Lưu preview ảnh gốc để broadcast cho Web UI khi hỏi confirm
        _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 60])
        preview_b64 = base64.b64encode(buf).decode()
        await job_previews.set(job_id, preview_b64)

        await job_queue.put((job_id, img_bgr))

        # Broadcast thông báo "job mới vào queue" cho tất cả Web UI
        # (quan trọng khi có nhiều job upload liên tiếp)
        await stream_manager.broadcast_text(json.dumps({
            "type":       "job_queued",
            "job_id":     job_id,
            "queue_size": job_queue.qsize(),
            "image_b64":  preview_b64,
            "source":     "upload",
        }))

        print(f"[QUEUE] Job {job_id[:8]} đã vào hàng. Hàng đợi: {job_queue.qsize()} job")
        return JSONResponse(content={"status": "queued", "job_id": job_id})

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": str(e)}
        )

@app.post("/confirm_next")
async def confirm_next():
    """
    Web UI gọi endpoint này khi người dùng bấm "Xử lý ảnh tiếp theo".
    ai_worker đang chờ event này để tiếp tục lấy job từ queue.
    """
    print("[CONFIRM] POST /confirm_next được gọi!")
    if pending_confirm is not None:
        pending_confirm.set()
        print(f"[CONFIRM] Event đã được set. Queue còn {job_queue.qsize() if job_queue else 0} job")
    else:
        print("[CONFIRM] pending_confirm = None (chưa khởi tạo)")
    return JSONResponse(content={
        "status": "ok",
        "queue_size": job_queue.qsize() if job_queue else 0
    })


@app.post("/skip_next")
async def skip_next():
    """
    Web UI goi endpoint nay khi nguoi dung bam "Bo qua".
    - Xoa job dau queue (khong xu ly), danh dau skipped trong cache.
    - Set skip_event TRUOC khi set pending_confirm de ai_worker biet
      day la skip chu khong phai confirm -> worker hoi lai thay vi xu ly.
    """
    print("[SKIP] POST /skip_next duoc goi!")
    if job_queue is None or job_queue.qsize() == 0:
        print("[SKIP] Queue trong, khong co gi de bo qua")
        return JSONResponse(content={"status": "ok", "skipped": False, "queue_size": 0})

    try:
        # Lay job ra khoi queue ma khong xu ly
        job_id, _ = job_queue.get_nowait()
        job_queue.task_done()

        # Danh dau job la da bi bo qua trong cache (de polling khong bi treo)
        await job_results.set(job_id, {
            "status": "skipped",
            "error":  "Anh da bi bo qua boi nguoi dung."
        })

        remaining = job_queue.qsize()
        print(f"[SKIP] Da bo qua job {job_id[:8]}. Queue con {remaining} job")

        # Broadcast de Web UI biet job bi skip
        await stream_manager.broadcast_text(json.dumps({
            "type":       "job_skipped",
            "job_id":     job_id,
            "queue_size": remaining,
        }))

    except asyncio.QueueEmpty:
        print("[SKIP] Queue trong khi co lay job (race condition)")

    # Set skip_event TRUOC -> worker nhan ra day la skip, hoi lai
    # Set pending_confirm SAU -> giai phong worker khoi await
    if skip_event is not None:
        skip_event.set()
        print("[SKIP] skip_event da duoc set")
    if pending_confirm is not None:
        pending_confirm.set()
        print("[SKIP] pending_confirm da duoc set — worker thoat wait, vao lai vong hoi")

    return JSONResponse(content={
        "status":     "ok",
        "skipped":    True,
        "queue_size": job_queue.qsize() if job_queue else 0,
    })


from typing import List
from pydantic import BaseModel

class BatchExportRequest(BaseModel):
    job_ids: List[str]

@app.post("/export_batch_docx")
async def export_batch_docx(req: BatchExportRequest):
    """
    Tạo một file DOCX duy nhất từ danh sách các job_id (nhiều ảnh)
    """
    combined_ocr_results = []
    
    print(f"[EXPORT_BATCH] Yêu cầu gộp job_ids: {req.job_ids}")
    
    for jid in req.job_ids:
        job_data = await job_results.get(jid)
        if job_data and job_data.get("status") == "done":
            data = job_data.get("data", {})
            ocr_list = data.get("ocr", [])
            if ocr_list and len(ocr_list) > 0:
                combined_ocr_results.append(ocr_list[0])
            else:
                print(f"[EXPORT_BATCH] job_id {jid} không có dữ liệu ocr")
        else:
            print(f"[EXPORT_BATCH] job_id {jid} không tìm thấy dữ liệu (status != 'done' hoặc không có trong cache): {job_data}")
            
    print(f"[EXPORT_BATCH] combined_ocr_results length: {len(combined_ocr_results)}")
                
    if not combined_ocr_results:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Không có dữ liệu OCR để xuất"})
        
    doc_stream = build_docx_mem(combined_ocr_results)
    doc_b64 = base64.b64encode(doc_stream.read()).decode()
    
    return {
        "status": "ok", 
        "docx_base64": doc_b64, 
        "docx_filename": f"ket_qua_gom_{len(combined_ocr_results)}_trang.docx"
    }

@app.get("/result/{job_id}")
async def get_result(job_id: str):
    """
    Frontend polling để lấy kết quả xử lý.
    Khi job hoàn thành hoặc lỗi → trả kết quả và xóa khỏi RAM.
    """
    result = await job_results.get(job_id)
    if result is None:
        return JSONResponse(
            status_code=404,
            content={"error": "Job không tồn tại hoặc đã hết hạn."}
        )

    # KHÔNG xóa result ngay — để TTL cache tự dọn sau JOB_TTL giây (30 phút).
    # Việc xóa sớm gây race condition: nếu polling và WS job_done cùng fetch,
    # lần fetch thứ hai sẽ nhận 404 dù job đã hoàn thành bình thường.
    return JSONResponse(content=result)

@app.post("/api/pi_upload")
async def pi_upload(image: UploadFile = File(...), device_id: str = "pi_01"):
    """
    Raspberry Pi gửi ảnh chụp lên đây.

    Luồng xử lý:
      1. Lưu ảnh vào pi_buffers (để stream preview lên Web UI).
      2. Decode ảnh → đưa vào job_queue (xử lý tuần tự như web upload).
      3. Broadcast preview + thông báo "ảnh mới vào queue" lên Web UI.

    Web UI sẽ hiển thị preview và chờ người dùng xác nhận trước khi
    ai_worker tiếp tục xử lý job tiếp theo trong queue.
    """
    if job_queue.qsize() >= MAX_QUEUE_SIZE:
        print(f"[PI] Từ chối — hàng đợi đầy ({job_queue.qsize()}/{MAX_QUEUE_SIZE})")
        return JSONResponse(
            status_code=429,
            content={"status": "error", "error": "Queue đầy, vui lòng chờ."}
        )

    img_bytes = await image.read()

    # Decode để lấy numpy array cho pipeline
    nparr   = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Ảnh không hợp lệ"})

    # Lưu vào buffer để stream preview
    await pi_buffers.set(device_id, img_bytes)

    # Đưa vào job_queue — xử lý tuần tự bởi ai_worker
    job_id = uuid.uuid4().hex
    await job_results.set(job_id, {"status": "queued"})

    # Lưu preview ảnh gốc vào job_previews
    img_b64 = base64.b64encode(img_bytes).decode()
    await job_previews.set(job_id, img_b64)

    await job_queue.put((job_id, img_bgr))

    # Broadcast preview + thông báo lên Web UI (thống nhất với upload)
    notification = json.dumps({
        "type":       "job_queued",
        "device_id":  device_id,
        "job_id":     job_id,
        "queue_size": job_queue.qsize(),
        "image_b64":  img_b64,
        "source":     "pi",
    })
    await stream_manager.broadcast_text(notification)
    print(f"[PI] Job {job_id[:8]} từ {device_id} đã vào queue. Queue: {job_queue.qsize()} job")

    return JSONResponse(content={"status": "queued", "job_id": job_id, "device": device_id})

#  ROUTES — WEBSOCKET
# (broadcast chạy nền, vòng lặp tiếp tục nhận ngay):
@app.websocket("/ws/pi_stream")
async def websocket_pi_stream(websocket: WebSocket):
    await websocket.accept()
    print("[WS] Raspberry Pi đã kết nối Live Stream.")
    broadcasting = False  # Cờ kiểm soát — bỏ qua frame nếu đang broadcast
    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            if broadcasting:
                continue  # Bỏ qua frame này, không tạo task mới
            broadcasting = True
            async def do_broadcast(data):
                nonlocal broadcasting
                try:
                    await stream_manager.broadcast(data)
                finally:
                    broadcasting = False
            asyncio.create_task(do_broadcast(frame_bytes))
    except WebSocketDisconnect:
        print("[WS] Raspberry Pi đã ngắt kết nối Live Stream.")
    except Exception as e:
        print(f"[WS] Lỗi Pi stream: {e}")

@app.websocket("/ws/web_viewer")
async def websocket_web_viewer(websocket: WebSocket):
    """
    Web UI kết nối vào đây để nhận:
      - Binary bytes : Frame video live stream từ Pi
      - Text JSON    : Thông báo có ảnh mới {"type": "new_image", ...}

    Client chỉ nhận, không cần gửi gì lên server.
    Dùng receive() thay vì receive_text() để detect disconnect chính xác
    kể cả khi client đóng tab trình duyệt.
    """
    await stream_manager.connect(websocket)
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break  # ← thoát ngay khi nhận disconnect
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        stream_manager.disconnect(websocket)

#  TIỆN ÍCH
def find_free_port(start_port: int = 5000) -> int:
    """Tìm port còn trống bắt đầu từ start_port."""
    for port in range(start_port, start_port + 100):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("0.0.0.0", port))
                return port
        except OSError:
            continue
    return start_port

#  ENTRY POINT
if __name__ == "__main__":
    port = find_free_port(5000)
    print(f"[START] Khởi động server tại http://0.0.0.0:{port}")
    uvicorn.run(
        "app_server:app",
        host    = "0.0.0.0",
        port    = port,
        reload  = False,  # Không dùng reload để tránh mất state khi code thay đổi
        ws_ping_interval = None,
        ws_ping_timeout  = None,
    )