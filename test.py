from ultralytics import YOLO
import cv2

# Load mô hình YOLO đã train
model = YOLO("best.pt")

# Đọc ảnh test và resize về 700x700
img_path = "test.jpg"
img = cv2.imread(img_path)
img_resized = cv2.resize(img, (700, 700))

# Chạy mô hình trên ảnh đã resize
results = model(img_resized)

# Lấy kết quả đầu tiên
r = results[0]

# Vẽ bounding boxes lên ảnh
for box in r.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])       # Tọa độ bbox
    conf = float(box.conf[0])                   # Độ tin cậy
    cls_id = int(box.cls[0])                    # ID lớp
    label = f'{model.names[cls_id]} {conf:.2f}'  # Nhãn + độ tin cậy
    print(label)

    # Vẽ khung và nhãn
    cv2.rectangle(img_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img_resized, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Hiển thị ảnh và chờ nhấn phím Q để thoát
while True:
    cv2.imshow("Detection Result", img_resized)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
