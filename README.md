# Fruit Classification Dataset (`fruit-classification-dataset`)

Tập dữ liệu hình ảnh phân loại trái cây và đánh giá độ chín/chất lượng gồm **9 lớp** phân loại, tập trung vào 3 loại quả: **Cam**, **Chuối**, **Xoài** qua 3 trạng thái: **Chưa chín / Xanh**, **Chín**, và **Bị hỏng**.

Dữ liệu được tổ chức theo chuẩn `ImageFolder` (chia sẵn `train`, `val`, `test`), tương thích trực tiếp với các framework Học Sâu phổ biến như PyTorch (`torchvision`), TensorFlow/Keras, HuggingFace `datasets`.

---

## 1. Tổng quan & Thống kê dữ liệu

- **Tổng số ảnh:** 1.800 ảnh (định dạng JPG, PNG, JPEG).
- **Trạng thái giải mã:** 100% giải mã thành công (0 ảnh lỗi / corrupt).
- **Tỷ lệ phân hoạch:** Chuẩn 70% Train (1.260 ảnh), 15% Validation (270 ảnh), 15% Test (270 ảnh).
- **Cân bằng lớp:** Mỗi lớp có đúng **140** ảnh train, **30** ảnh validation và **30** ảnh test (200 ảnh/lớp, cân bằng 100%).
- **Độ phân giải:** Đa dạng độ phân giải thực tế (phổ biến: `224×224`, `416×416`, `512×512`, `300×300`, `255×255`, `320×258`, `640×480`).

### Bảng phân bố số lượng ảnh chi tiết

| Thư mục lớp | Train | Validation | Test | Tổng cộng |
|---|---:|---:|---:|---:|
| `cam-chin` | 140 | 30 | 30 | 200 |
| `cam-chua-chin` | 140 | 30 | 30 | 200 |
| `cam-hong` | 140 | 30 | 30 | 200 |
| `chuoi-chin` | 140 | 30 | 30 | 200 |
| `chuoi-chua-chin` | 140 | 30 | 30 | 200 |
| `chuoi-hong` | 140 | 30 | 30 | 200 |
| `xoai-chin` | 140 | 30 | 30 | 200 |
| `xoai-chua-chin` | 140 | 30 | 30 | 200 |
| `xoai-hong` | 140 | 30 | 30 | 200 |
| **Tổng cộng** | **1.260** | **270** | **270** | **1.800** |

---

## 2. Ánh xạ nhãn & Phẩm cấp thương mại

Các thư mục `*-hong` đại diện cho trái cây bị hư hại, nấm mốc hoặc thâm úng nghiêm trọng (loại bỏ khỏi chuỗi cung ứng), không gộp chung với trạng thái quá chín thông thường.

| Nhãn tiếng Anh (Class Name) | Nhãn tiếng Việt | Tên thư mục | Phẩm cấp chất lượng |
|---|---|---|---|
| Orange Unripe | Cam · Chưa chín | `cam-chua-chin` | Đạt chuẩn tiêu thụ (Loại 2) |
| Orange Ripe | Cam · Chín | `cam-chin` | Đạt chuẩn xuất sắc (Loại 1) |
| Orange Spoiled | Cam · Bị hỏng | `cam-hong` | Không đạt chuẩn (Loại bỏ) |
| Banana Unripe | Chuối · Chưa chín | `chuoi-chua-chin` | Đạt chuẩn lưu kho (Loại 2) |
| Banana Ripe | Chuối · Chín | `chuoi-chin` | Đạt chuẩn xuất sắc (Loại 1) |
| Banana Spoiled | Chuối · Bị hỏng | `chuoi-hong` | Không đạt chuẩn (Loại bỏ) |
| Mango Unripe | Xoài · Chưa chín | `xoai-chua-chin` | Đạt chuẩn tiêu thụ (Loại 2) |
| Mango Ripe | Xoài · Chín | `xoai-chin` | Đạt chuẩn xuất sắc (Loại 1) |
| Mango Spoiled | Xoài · Bị hỏng | `xoai-hong` | Không đạt chuẩn (Loại bỏ) |

---

## 3. Cấu trúc thư mục

```text
fruit-classification-dataset/
├── README.md
├── .gitignore
├── train/
│   ├── cam-chin/
│   ├── cam-chua-chin/
│   ├── cam-hong/
│   ├── chuoi-chin/
│   ├── chuoi-chua-chin/
│   ├── chuoi-hong/
│   ├── xoai-chin/
│   ├── xoai-chua-chin/
│   └── xoai-hong/
├── val/
│   └── (tương tự 9 lớp)
└── test/
    └── (tương tự 9 lớp)
```

---

## 4. Hướng dẫn sử dụng nhanh

### PyTorch (`torchvision`)

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder("train", transform=transform)
val_dataset = datasets.ImageFolder("val", transform=transform)
test_dataset = datasets.ImageFolder("test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
print("Các nhãn:", train_dataset.classes)
```

### TensorFlow / Keras

```python
import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory(
    "train",
    image_size=(224, 224),
    batch_size=32,
    label_mode="categorical",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    "val",
    image_size=(224, 224),
    batch_size=32,
    label_mode="categorical",
)
```

---

## 5. Nguồn gốc & Giấy phép (License)

Dữ liệu được kế thừa và tinh gọn từ nguồn Roboflow Universe và các tập dữ liệu trái cây cộng đồng theo giấy phép [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Bạn được phép tự do:
- **Chia sẻ:** Sao chép và phân phối lại tài liệu ở bất kỳ phương tiện hoặc định dạng nào.
- **Thích nghi:** Phối lại, chuyển đổi và xây dựng dựa trên tài liệu cho bất kỳ mục đích nào, kể cả thương mại.

Với điều kiện ghi nhận nguồn phù hợp và thông báo các thay đổi (nếu có).
