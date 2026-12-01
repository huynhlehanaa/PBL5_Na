"""
Script thu thập data train VietOCR.

Quy trình:
  1. Đọc ảnh đầu vào (đã chụp từ camera Pi)
  2. Chạy preprocess_base() — warp, deskew
  3. Chạy preprocess_for_ocr() — denoise, CLAHE, unsharp mask
  4. Chạy DocLayout-YOLO — detect bbox
  5. Áp dụng NMS + merge + split 2 cột (giống hệt app_server)
  6. Crop từng bbox với padding chuẩn (giống hệt app_server)
  7. Tách từng bbox thành dòng bằng _split_block_into_lines()
  8. Hiển thị từng dòng → người dùng gõ text tương ứng
  9. Lưu crop + annotation vào thư mục output

Cách chạy:
  python server_pc_1/collect_data.py -i D:\pbl\server_pc_1\data\1.jpg

Phím tắt khi gán nhãn:
  Gõ text rồi Enter  → lưu và sang crop tiếp theo
  Enter (bỏ trống)   → bỏ qua crop này (không lưu)
  q + Enter          → thoát, lưu những gì đã làm
"""

import cv2
import os
import sys
import argparse
from pathlib import Path

BASE_DIR     = Path(__file__).resolve().parent
PIPELINE_DIR = BASE_DIR / "pipeline"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(PIPELINE_DIR))

from pipeline.preprocess import preprocess_base, preprocess_for_ocr
from pipeline.layout import load_layout_model, run_layout_mem
from pipeline.ocr import (
    _non_max_suppress_boxes,
    _merge_boxes_into_lines,
    _split_two_column_lines,
    _split_block_into_lines,
)

# ── CẤU HÌNH ─────────────────────────────────────────────────────────────────
CONF_THRESHOLD = 0.15

# Padding giống hệt ocr.py → đảm bảo VietOCR có đủ context
PADDING_LEFT  = 42
PADDING_RIGHT = 8
PADDING_Y     = 5

TEXT_LABELS = {
    "plain text", "plaintext", "text", "paragraph",
    "title", "header", "footer", "caption",
    "list", "footnote", "formula",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ── TIỆN ÍCH ─────────────────────────────────────────────────────────────────

def get_next_crop_index(output_dir: Path) -> int:
    """Tìm số thứ tự tiếp theo để đánh số crop liên tục qua nhiều phiên."""
    max_idx = 0
    for f in output_dir.glob("*.jpg"):
        stem = f.stem
        if stem.isdigit():
            max_idx = max(max_idx, int(stem))
    return max_idx + 1


def _show_crop(crop, label_str: str):
    """Hiển thị crop trong cửa sổ OpenCV để người gán nhãn thấy."""
    h, w = crop.shape[:2]
    if w < 400:
        scale = 400 / w
        crop  = cv2.resize(crop, (400, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    cv2.imshow(label_str, crop)
    cv2.waitKey(1)


# ── XỬ LÝ TỪNG ẢNH ───────────────────────────────────────────────────────────

def process_image(img_path: Path, model, output_dir: Path, ann_file, crop_counter: list) -> int:
    """
    Xử lý 1 ảnh: preprocess → YOLO → NMS/merge → crop chuẩn → tách dòng → gán nhãn → lưu.
    Pipeline bbox giống hệt run_ocr_mem() trong ocr.py để đảm bảo nhất quán.
    Trả về số crop đã lưu.
    """
    print(f"\n{'='*60}")
    print(f"Đang xử lý: {img_path.name}")
    print(f"{'='*60}")

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[LỖI] Không đọc được ảnh: {img_path}")
        return 0

    # ── Bước 1: Preprocess base (warp + deskew) ──────────────────────────────
    try:
        warped = preprocess_base(img)
        print(f"[OK] preprocess_base xong — shape: {warped.shape}")
    except Exception as e:
        print(f"[WARN] preprocess_base thất bại ({e}), dùng ảnh gốc")
        warped = img

    # ── Bước 2: Preprocess cho OCR (denoise, CLAHE, unsharp) ─────────────────
    # Làm trước khi crop — giống hệt run_ocr_mem() trong ocr.py
    img_ocr = preprocess_for_ocr(warped.copy())
    page_h, page_w = img_ocr.shape[:2]
    print(f"[OK] preprocess_for_ocr xong — {page_w}x{page_h}")

    # ── Bước 3: YOLO layout detection ────────────────────────────────────────
    try:
        raw_boxes, _ = run_layout_mem(img_ocr, model, conf=CONF_THRESHOLD, debug=False)
        print(f"[OK] YOLO detect: {len(raw_boxes)} bbox thô")
    except Exception as e:
        print(f"[LỖI] YOLO thất bại: {e}")
        return 0

    # ── Bước 4: Lọc text labels → NMS → merge dòng → tách 2 cột ─────────────
    # Đây là phần bị thiếu trong collect_data cũ — giờ dùng đúng hàm từ ocr.py
    candidate_boxes = [
        b for b in raw_boxes
        if str(b.get("label", "")).strip().lower() in TEXT_LABELS
    ]
    candidate_boxes = sorted(
        candidate_boxes,
        key=lambda b: (int(b["bbox"][1]), int(b["bbox"][0]))
    )

    boxes = _non_max_suppress_boxes(candidate_boxes, iou_thresh=0.25, iom_thresh=0.7)
    boxes = _merge_boxes_into_lines(boxes)
    boxes = _split_two_column_lines(boxes, page_w)

    print(f"[OK] Sau NMS + merge + split: {len(boxes)} bbox text")

    if not boxes:
        print("[WARN] Không có bbox text nào — bỏ qua ảnh này")
        return 0

    # ── Bước 5: Crop từng bbox + tách dòng + gán nhãn ────────────────────────
    saved_count = 0

    for block_idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
        label = str(box.get("label", "plain text")).strip().lower()
        score = float(box.get("score", 0.0))

        # Padding giống hệt ocr.py (fixed, đã tinh chỉnh cho VietOCR)
        x1 = max(0, x1 - PADDING_LEFT)
        y1 = max(0, y1 - PADDING_Y)
        x2 = min(page_w, x2 + PADDING_RIGHT)
        y2 = min(page_h, y2 + PADDING_Y)

        crop = img_ocr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # Tách block thành từng dòng bằng hàm chuẩn từ ocr.py
        line_data_list = _split_block_into_lines(crop, label=label)

        print(f"\nBlock {block_idx+1}/{len(boxes)} | label={label} | score={score:.2f} | {len(line_data_list)} dòng")

        for line_idx, l_data in enumerate(line_data_list):
            l_crop   = l_data["image"]
            h_c, w_c = l_crop.shape[:2]
            if w_c < 10 or h_c < 10:
                continue

            # Hiển thị dòng
            win_title = f"Block {block_idx+1}.{line_idx+1}/{len(line_data_list)} | {label} | conf={score:.2f}"
            _show_crop(l_crop, win_title)

            print(f"  Dòng {line_idx+1}/{len(line_data_list)}:")
            print("  Gõ text (Enter bỏ qua, 'q' thoát):")

            try:
                text = input("  > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[THOÁT]")
                cv2.destroyAllWindows()
                return saved_count

            if text.lower() == "q":
                print("[THOÁT]")
                cv2.destroyAllWindows()
                return saved_count

            if not text:
                print("  [BỎ QUA]")
                continue

            # Lưu — đánh số liên tục qua nhiều phiên (00001.jpg, 00002.jpg, ...)
            crop_name = f"{crop_counter[0]:05d}.jpg"
            crop_path = output_dir / crop_name

            cv2.imwrite(str(crop_path), l_crop)
            ann_file.write(f"{crop_name}\t{text}\n")
            ann_file.flush()

            crop_counter[0] += 1
            saved_count += 1
            print(f"  [LƯU] {crop_name}")

    cv2.destroyAllWindows()
    print(f"\n[XONG] {img_path.name} — đã lưu {saved_count} crop")
    return saved_count


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Thu thập data train VietOCR")
    parser.add_argument("--input",  "-i", required=True,
                        help="Đường dẫn ảnh hoặc thư mục chứa ảnh")
    parser.add_argument("--output", "-o", default="crops",
                        help="Thư mục lưu crop (mặc định: crops/)")
    parser.add_argument("--ann",    "-a", default="all_annotations.txt",
                        help="File annotation (mặc định: all_annotations.txt)")
    parser.add_argument("--conf",   "-c", type=float, default=0.15,
                        help="Ngưỡng confidence YOLO (mặc định: 0.15)")
    args = parser.parse_args()

    global CONF_THRESHOLD
    CONF_THRESHOLD = args.conf

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    ann_path = Path(args.ann)

    print(f"[INIT] Output crops : {output_dir.resolve()}")
    print(f"[INIT] Annotation   : {ann_path.resolve()}")
    print(f"[INIT] YOLO conf    : {CONF_THRESHOLD}")

    # Lấy danh sách ảnh
    input_path = Path(args.input)
    if input_path.is_dir():
        img_paths = sorted([
            p for p in input_path.iterdir()
            if p.suffix.lower() in VALID_EXTS
        ])
    elif input_path.is_file() and input_path.suffix.lower() in VALID_EXTS:
        img_paths = [input_path]
    else:
        print(f"[LỖI] Không tìm thấy ảnh tại: {input_path}")
        sys.exit(1)

    print(f"[INIT] Tìm thấy {len(img_paths)} ảnh")

    # Load model
    print("[INIT] Đang load model YOLO...")
    try:
        model = load_layout_model()
        print("[INIT] Load model xong!")
    except Exception as e:
        print(f"[LỖI] Không load được model: {e}")
        sys.exit(1)

    # crop_counter là list 1 phần tử để truyền by-reference
    crop_counter = [get_next_crop_index(output_dir)]
    print(f"[INIT] Bắt đầu đánh số crop từ: {crop_counter[0]:05d}")

    total_saved = 0
    with open(ann_path, "a", encoding="utf-8") as ann_file:
        for i, img_path in enumerate(img_paths):
            print(f"\n[{i+1}/{len(img_paths)}] {img_path.name}")
            n = process_image(img_path, model, output_dir, ann_file, crop_counter)
            total_saved += n

    print(f"\n{'='*60}")
    print(f"HOÀN TẤT — Tổng số crop đã lưu: {total_saved}")
    print(f"Annotation file: {ann_path.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()