# VinBigData Phát Hiện Bệnh X-quang Ngực — Pipeline Hai Giai Đoạn

## 📋 Mô Tả Dự Án

Dự án này triển khai một **pipeline học sâu hai giai đoạn** để phát hiện tự động 14 loại bệnh từ ảnh X-quang ngực (CXR).

- **Giai Đoạn 1 (Binary Classifier)**: EfficientNet-B4 để lọc bỏ ~70% ảnh bình thường
- **Giai Đoạn 2 (Object Detector)**: YOLOv8m + FPN để phát hiện vị trí và loại bệnh trên ảnh bất thường

### 14 Loại Bệnh

```
0:  Aortic enlargement
1:  Atelectasis (hiếm: <200 chú thích)
2:  Calcification (bbox nhỏ)
3:  Cardiomegaly (bbox lớn)
4:  Consolidation
5:  ILD (Interstitial Lung Disease, bbox lớn)
6:  Infiltration
7:  Lung Opacity
8:  Nodule/Mass (bbox nhỏ)
9:  Other lesion
10: Pleural effusion
11: Pleural thickening
12: Pneumothorax (hiếm: <200 chú thích)
13: Pulmonary fibrosis
```

---

## 📊 Tập Dữ Liệu

- **Kích thước**: 15,000 ảnh DICOM (CXR)
- **Phân bố**: 71% normal, 29% abnormal
- **Chú thích**: Consensus ≥ 2/3 từ 3 bác sĩ
- **Định dạng**: DICOM 12-bit → PNG 8-bit (resize 512×512)

### Chiến Lược Xử Lý Dữ Liệu

Thay vì lọc theo consensus cứng nhắc, sử dụng **soft weighting**:

```
weight_cuối = weight_bác_sĩ × weight_thỏa_thuận

- weight_bác_sĩ    : độ tin cậy dựa trên số chú thích của từng bác sĩ [0.5, 1.0]
- weight_thỏa_thuận : số bác sĩ đồng ý (1 rad=0.33, 2=0.67, 3=1.0)

Lợi ích:
  ✓ Giữ 100% dữ liệu (không bỏ rare class)
  ✓ Model học được "box nào đáng tin hơn"
  ✓ Ảnh ambiguous vẫn được giữ với weight thấp
```

### Post-Processing

- **WBF (Weighted Boxes Fusion)**: Gộp nhiều box dự đoán của cùng lesion thành 1 box chính xác
- **Oversampling**: Nhân đôi ảnh có rare class + high-confidence box để tăng tần suất xuất hiện

---

## 🏗️ Kiến Trúc Pipeline

### Giai Đoạn 1: Binary Classifier

```
┌─────────────────────────────────┐
│     X-ray Image (512×512)       │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│   EfficientNet-B4 Backbone      │
│   + Dropout(0.3)                │
│   + Linear(1280 → 1)            │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  Sigmoid → Prob(abnormal)       │
│  Threshold = 0.35 (tunable)     │
└────────────┬────────────────────┘
             │
      ┌──────┴──────┐
      ▼             ▼
   NORMAL        ABNORMAL
   (71%) ──→ → Stage 2
            (29%)
```

**Chi tiết training:**
- Loss: Weighted Focal Loss (α=0.25, γ=2.0)
- Optimizer: AdamW (lr=1e-4)
- Epochs: 15
- Batch: 8 (giảm để tránh OOM)
- AMP: Bật (giảm 50% VRAM)
- Gradient Accumulation: ×4 (effective batch = 32)

**Data Augmentation:**
- HorizontalFlip (p=0.5) — không VFlip (sai giải phẫu)
- Rotate ±10° (p=0.4)
- CLAHE (contrast enhancement)
- GaussNoise (p=0.3)
- RandomBrightness/Contrast (p=0.3)

### Giai Đoạn 2: Object Detector

```
┌─────────────────────────────────────┐
│   Ảnh Abnormal (640×640 YOLO)       │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│   YOLOv8m Backbone + Neck + Head    │
│   + FPN (multi-scale features)      │
│   + Focal Loss + CIoU Loss          │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│   Detect bounding boxes + scores    │
│   Conf threshold: 0.25              │
│   IoU threshold (NMS): 0.50         │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│   WBF Post-processing (IoU=0.55)    │
│   Merge overlapping boxes           │
└────────────┬────────────────────────┘
             │
             ▼
   Bounding Boxes + Classes
```

**Chi tiết training:**
- Model: YOLOv8m (pretrained COCO)
- Optimizer: AdamW (lr=1e-3)
- Epochs: 30
- Batch: 16
- Image size: 640×640
- Class weights: `1/log(freq)` — ưu tiên rare class

**Data Augmentation (YOLOv8):**
- Mosaic (p=1.0) — tăng rare class
- HFlip (p=0.5) —không VFlip
- Rotate ±10°
- HSV-V [0.4] — chỉ brightness (grayscale)
- Mixup (p=0.1)

---

## 🚀 Hướng Dẫn Chạy

### 1. Cài Đặt Thư Viện

```bash
pip install -q timm albumentations ensemble-boxes ultralytics torch torchvision
pip install pydicom pandas opencv-python pillow scikit-learn matplotlib tqdm pyyaml
```

### 2. Cấu Hình

Chỉnh các tham số trong **Cell 2** của notebook:

```python
BASE_DIR   = '/path/to/data'        # Thư mục gốc VinBigData
TRAIN_CSV  = 'train.csv'
TRAIN_DIR  = 'train'               # Thư mục DICOM
TEST_DIR   = 'test'

OUTPUT_DIR = './outputs'            # Lưu kết quả
DEBUG      = True                   # True: test nhanh 1000 ảnh
DEBUG_N    = 1000
```

### 3. Chạy Từng Giai Đoạn

Mở notebook và chạy tuần tự các Cell:

| Cell | Mục Đích |
|------|----------|
| 1-2 | Cài thư viện + cấu hình |
| 3 | Import |
| 4-8 | Xử lý dữ liệu (WBF, convert DICOM→PNG, split) |
| 9-11 | Huấn luyện Stage 1 (phoân loại) |
| 12-13 | Đánh giá & tune threshold Stage 1 |
| 14-15 | Huấn luyện Stage 2 (phát hiện) |
| 16 | Đánh giá Stage 2 (mAP per class) |
| 17-19 | Inference toàn bộ test set + format submission |

### 4. Debug Mode

Để test nhanh:
```python
DEBUG = True
DEBUG_N = 1000  # Chỉ dùng 1000 ảnh random để kiểm tra pipeline
```

Set lại `DEBUG = False` để chạy full dataset.

---

## 📈 Kết Quả Kỳ Vọng

### Giai Đoạn 1 (Classifier)

| Metric | Mục tiêu |
|--------|----------|
| **AUC-ROC** | ≥ 0.90 |
| **Recall @ threshold=0.35** | ≥ 0.95 (không bỏ sót ảnh bệnh) |
| **Filter rate** | 70% (lọc bỏ ảnh bình thường) |

### Giai Đoạn 2 (Detector)

| Metric | Mục tiêu |
|--------|----------|
| **mAP50** | ≥ 0.20 (dataset khó, nhiều scale variation) |
| **mAP50-95** | ≥ 0.12 |
| **Recall (common class)** | ≥ 0.70 |
| **Recall (rare class)** | ≥ 0.40 |

---

## 📁 Cấu Trúc Output

```
outputs/
├── train_clf.csv              # Image → label cho Giai Đoạn 1 (train)
├── val_clf.csv                # Image → label cho Giai Đoạn 1 (val)
├── train_det.csv              # Boxes để train Giai Đoạn 2
├── val_det.csv
├── image_dims.csv             # Original size từng ảnh
├── images/                    # PNGs converted từ DICOM
│   └── *.png (512×512)
├── yolo_data/
│   ├── labels/{train,val}/    # YOLO format labels
│   ├── images/{train,val}/    # Symlinks tới ảnh
│   ├── dataset.yaml           # YOLO config
│   └── hyp.yaml               # Augmentation params
├── best_classifier.pth        # Best Stage 1 weights
├── yolo_runs/
│   └── cxr_detector/
│       ├── weights/best.pt    # Best Stage 2 weights
│       └── plots/             # Training curves
└── submission.csv             # Kết quả nộp Kaggle
```

---

## 🔧 Tuning Tips

### Nếu Stage 1 overfitting (gap train-val lớn):

```python
CLF_FOCAL_ALPHA = 0.5    # Tăng từ 0.25
CLF_LR = 5e-5            # Giảm từ 1e-4
GRAD_ACCUM = 8           # Tăng từ 4
```

### Nếu Stage 1 underfitting (cả train-val loss cao):

```python
CLF_EPOCHS = 20          # Tăng từ 15
CLF_BATCH = 16           # Tăng từ 8 (nếu VRAM đủ)
CLF_IMG_SIZE = 512       # Tăng từ 384 (nếu VRAM đủ)
USE_AMP = True           # Giữ bật
```

### Nếu Stage 2 miss rare boxes:

```python
DET_EPOCHS = 40          # Tăng từ 30
# Trong hyp.yaml:
'cls': 2.0               # Tăng từ 1.5
'mosaic': 1.0            # Giữ cao để rare class xuất hiện nhiều
```

### Nếu quá nhiều false positive ở Stage 2:

```python
DET_CONF = 0.35          # Tăng từ 0.25
DET_IOU = 0.60           # Tăng từ 0.50 (NMS chặt hơn)
```

---

## ⚡ Tối Ưu Hóa Bộ Nhớ

Pipeline sử dụng các kỹ thuật để giảm VRAM:

1. **Mixed Precision (AMP)**
   - Forward pass fp16 → giảm ~50% VRAM
   - Backward fp32 (gradient accumulation)

2. **Gradient Accumulation ×4**
   - Effective batch = 8 × 4 = 32
   - Không tăng VRAM mà bỏ sung lơn model

3. **Smaller batch + smaller image size**
   - Batch: 8 (giảm từ 32)
   - Image: 384 (giảm từ 512, tiết kiệm 44% memory/img)

4. **torch.cuda.empty_cache()**
   - Giải phóng cache sau mỗi epoch

**Yêu cầu GPU tối thiểu**: NVIDIA card ≥ 6GB VRAM (RTX 3060, A40, V100)

---

## 📊 Kỹ Thuật Chính

### 1. Soft Weighting (thay vì hard filter)

```python
# Giữ TẤT CẢ dữ liệu, gán weight theo độ tin cậy

weight = rad_weight × agree_weight

rad_weight    = frequency bác sĩ annotate (0.5-1.0)
agree_weight  = số bác sĩ đồng ý (0.33-1.0)
```

### 2. Weighted Boxes Fusion (WBF)

```
Input:  Multiple overlapping boxes từ 3 radiologists
Output: Merging các box thành 1 dự đoán chính xác

score_merged = Σ(box_i × weight_i) / Σ weight_i
```

### 3. Focal Loss (xử lý imbalance)

```
FL = α × (1 - p_t)^γ × BCE

α = 0.25   (ưu tiên hard negatives)
γ = 2.0    (down-weight easy samples)
```

### 4. YOLOv8 + FPN (multi-scale detection)

```
FPN (Feature Pyramid Network):
  ✓ Phát hiện object nhỏ (Calcification, Nodule)
  ✓ Phát hiện object lớn (Cardiomegaly, ILD)
  ✓ Shared feature representations
```

---

## 🎯 Expected Workflow

```
1. Prepare data (Cell 4-8)
   ├─ Raw DICOM → PNG
   ├─ Gán soft weights
   ├─ WBF fusion boxes
   └─ Stratified split train/val

2. Train Stage 1 (Cell 9-13)
   ├─ Binary classifier
   ├─ Tune threshold
   └─ Target AUC ≥ 0.90

3. Train Stage 2 (Cell 14-15)
   ├─ Object detector
   └─ Target mAP50 ≥ 0.20

4. Inference (Cell 17-19)
   ├─ Stage 1: filter normal
   ├─ Stage 2: detect abnormal
   ├─ WBF post-processing
   └─ Submission.csv
```

---

## 📝 Ghi Chú Quan Trọng

- ✅ **Không VFlip**: X-ray có anatomy bất đối xứng
- ✅ **CLAHE**: Tăng local contrast trên ảnh grayscale
- ✅ **VOI LUT**: Chuyển DICOM raw pixel sang dạng "readable"
- ✅ **Consensus ≥ 2/3**: Giảm noise nhưng soft weighting giữ 100% data
- ✅ **Class weights**: Hiếm class (Pneumothorax) được ưu tiên

---

## 🤝 Tham Khảo

- [EfficientNet](https://arxiv.org/abs/1905.11946)
- [YOLOv8](https://docs.ultralytics.com/)
- [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302)
- [Focal Loss](https://arxiv.org/abs/1708.02002)
- [VinBigData Challenge](https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection)

---

**Last Updated**: April 2026  
**Author**: VinBigData CXR Detection Pipeline
