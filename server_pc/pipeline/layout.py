import cv2
import torch
from pathlib import Path

# Khai báo sẵn biến toàn cục để tránh NameError
YOLO = None

# IMPORT CLASS TỪ THƯ VIỆN ĐÃ CÀI QUA PIP
try:
    from doclayout_yolo import YOLOv10 as YOLO
    print("[INFO] Đã load thư viện ultralytics (qua pip)")
except Exception as e:
    print(f"[CẢNH BÁO] Lỗi khi load ultralytics: {e}\n")

# HÀM LOAD MODEL YOLO CHO LAYOUT
def load_layout_model():
    """
    Tìm file trọng số (weights) của model YOLO trong thư mục 'weights' và nạp model vào bộ nhớ RAM/ vRAM.
    """
    if YOLO is None:
        raise RuntimeError("Hệ thống dừng: Không thể nạp model YOLO do lỗi Import thư viện.")
    
    # Lấy thư mục gốc của project
    base_path = Path(__file__).resolve().parent.parent
    
    # Trỏ vào thư mục chứa trọng số
    model_name = "doclayout_yolo_docstructbench_imgsz1024.pt"
    full_model_path = base_path / "weights" / model_name
    
    # Kiểm tra xem file có tồn tại không trước khi load để tránh lỗi
    if not full_model_path.exists():
        raise FileNotFoundError(f"[ERROR] Không tìm thấy file model tại: {full_model_path}")

    print(f"[INFO] Đang nạp model YOLO từ: {full_model_path}")
    
    # GIẢI PHÁP CHO LỖI "Weights only load failed"
    # 1. Lưu lại hàm torch.load gốc
    original_load = torch.load
    
    # 2. Tạo hàm load giả mạo, ép weights_only=False
    def safe_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return original_load(*args, **kwargs)

    try:
        # 3. Tạm thời thay thế torch.load bằng hàm giả mạo của chúng ta
        torch.load = safe_load
        # Tải model. Ultralytics sẽ sử dụng hàm torch.load đã bị thay thế.
        model = YOLO(str(full_model_path))
        return model
    except Exception as e:
        print(f"[ERROR] Lỗi nghiêm trọng khi nạp model YOLO: {e}")
        raise e
    finally:
        # 4. QUAN TRỌNG: Khôi phục lại hàm torch.load gốc để không ảnh hưởng đến các phần khác
        torch.load = original_load

def run_layout_mem(img_array, model, conf=0.15, debug=False):
    """
    Chạy layout trực tiếp trên mảng ảnh trong RAM
    Nó nhận đầu vào là bức ảnh đã được làm sạch từ bước Preprocess và trả về danh sách các vùng tọa độ
    cùng nhãn tương ứng, cũng như ảnh đã được vẽ box (dùng để hiển thị trên Web UI).
    """
    device_str = 0 if torch.cuda.is_available() else 'cpu'
    results = model.predict(img_array, imgsz=1024, conf=conf, device=device_str)
    res = results[0]
    items = []
    
    if res.boxes is not None:
        for box in res.boxes:
            bbox = box.xyxy[0].cpu().numpy().tolist()
            cls_id = int(box.cls[0])
            label = res.names[cls_id]
            score = float(box.conf[0]) if hasattr(box, "conf") else 0.0
            items.append({"bbox": bbox, "label": label, "score": score})
            
    # Lấy luôn ảnh đã vẽ box để hiển thị lên Web UI
    # XỬ LÝ CỜ DEBUG
    if debug:
        annotated_img = img_array.copy()
        for item in items:
            x1, y1, x2, y2 = [int(v) for v in item["bbox"]]
            # Vẽ khung chữ nhật đỏ, độ dày nét vẽ là 2 pixel bằng OpenCV
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            # Ghi chú thêm nhãn và độ tự tin (conf score)
            cv2.putText(annotated_img, f'{item["label"]} {item["score"]:.2f}',
                        (x1, max(10, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        # Nếu không bật debug, dùng mặc định của YOLO
        annotated_img = res.plot()
    return items, annotated_img