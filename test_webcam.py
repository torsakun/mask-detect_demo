import cv2
import numpy as np
from tensorflow import keras
import os
from datetime import datetime
import tensorflow as tf
import threading


print(tf.config.list_physical_devices())
print("🎥 เริ่มโปรแกรมตรวจจับหน้ากาก (macOS Version)")

# =============================
# โหลดโมเดล
# =============================
model_path = 'models/mask_detector.h5'
if not os.path.exists(model_path):
    print(f"❌ ไม่พบโมเดลที่ {model_path}")
    exit()

model = keras.models.load_model(model_path)
print("✅ โหลดโมเดลสำเร็จ")

# =============================
# โหลด Face Detector
# =============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# =============================
# ตั้งค่า
# =============================
IMG_SIZE = 128
labels = ['Without Mask ⚠️', 'With Mask ✓']
colors = [(0, 0, 255), (0, 255, 0)]

total_people_detected = 0
people_without_mask = 0
people_with_mask = 0

tracked_faces = {}
face_id_counter = 0
tracking_threshold = 100

last_beep_time = None
beep_cooldown = 2  # วินาที

# =============================
# ฟังก์ชันช่วย
# =============================
def calculate_distance(pos1, pos2):
    return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

def find_matching_face(current_pos, tracked_faces, threshold):
    for face_id, data in tracked_faces.items():
        if calculate_distance(current_pos, data['last_pos']) < threshold:
            return face_id
    return None

import threading

def mac_beep():
    threading.Thread(
        target=lambda: os.system("say 'Warning no mask detected'"),
        daemon=True
    ).start()
# =============================
# เปิด Webcam
# =============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ไม่สามารถเปิด webcam ได้")
    exit()

print("✅ เปิด webcam สำเร็จ")
print("📹 กด 'q' เพื่อออกจากโปรแกรม")
print("📹 กด 'r' เพื่อรีเซ็ตตัวนับ")
print("🔊 จะมีเสียงแจ้งเตือนเมื่อตรวจพบคนไม่ใส่หน้ากาก\n")

# =============================
# Loop หลัก
# =============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ ไม่สามารถอ่านภาพจาก webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    has_no_mask = False
    current_frame_faces = []

    for (x, y, w, h) in faces:
        face_center = (x + w//2, y + h//2)

        # crop หน้า
        face_img = frame[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
        face_img = face_img / 255.0
        face_img = np.expand_dims(face_img, axis=0)

        # ทำนาย
        prediction = model.predict(face_img, verbose=0)[0][0]
        label_idx = 1 if prediction > 0.7 else 0
        label = labels[label_idx]
        confidence = prediction if label_idx == 1 else (1 - prediction)
        color = colors[label_idx]

        matching_id = find_matching_face(face_center, tracked_faces, tracking_threshold)

        if matching_id is not None:
            tracked_faces[matching_id]['last_pos'] = face_center
            tracked_faces[matching_id]['frames_missing'] = 0
            face_id = matching_id
        else:
            face_id = face_id_counter
            face_id_counter += 1
            total_people_detected += 1

            if label_idx == 0:
                people_without_mask += 1
            else:
                people_with_mask += 1

            tracked_faces[face_id] = {
                'last_pos': face_center,
                'label': label_idx,
                'frames_missing': 0
            }

            print(f"👤 ตรวจพบคนใหม่ #{total_people_detected}: {label}", flush=True)

        current_frame_faces.append(face_id)

        if label_idx == 0:
            has_no_mask = True

        # วาดกรอบ
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)

        text = f"{label}: {confidence*100:.1f}%"
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)

    # ลบใบหน้าที่หายไป
    faces_to_remove = []
    for face_id in tracked_faces:
        if face_id not in current_frame_faces:
            tracked_faces[face_id]['frames_missing'] += 1
            if tracked_faces[face_id]['frames_missing'] > 30:
                faces_to_remove.append(face_id)

    for face_id in faces_to_remove:
        del tracked_faces[face_id]

    # =============================
    # เล่นเสียงเตือน (macOS)
    # =============================
    if has_no_mask:
        current_time = datetime.now()
        if last_beep_time is None or \
           (current_time - last_beep_time).total_seconds() >= beep_cooldown:
            mac_beep()
            last_beep_time = current_time

        cv2.putText(frame, "WARNING: No Mask Detected!",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3)

    # =============================
    # แสดงสถิติ
    # =============================
    stats_y = frame.shape[0] - 100

    cv2.putText(frame, f"Total: {total_people_detected}",
                (10, stats_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)

    cv2.putText(frame, f"With Mask: {people_with_mask}",
                (10, stats_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2)

    cv2.putText(frame, f"Without Mask: {people_without_mask}",
                (10, stats_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255), 2)

    if total_people_detected > 0:
        compliance = (people_with_mask / total_people_detected) * 100
        cv2.putText(frame, f"Compliance: {compliance:.1f}%",
                    (10, stats_y + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 0), 2)

    cv2.imshow('Mask Detection (macOS) - Q to quit, R to reset', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        total_people_detected = 0
        people_without_mask = 0
        people_with_mask = 0
        tracked_faces = {}
        face_id_counter = 0
        print("\n🔄 รีเซ็ตตัวนับเรียบร้อย\n")

# =============================
# ปิดโปรแกรม
# =============================
cap.release()
cv2.destroyAllWindows()

print("\n📊 สรุปผล")
print(f"👥 จำนวนคนทั้งหมด: {total_people_detected}")
print(f"✅ ใส่หน้ากาก: {people_with_mask}")
print(f"❌ ไม่ใส่หน้ากาก: {people_without_mask}")

if total_people_detected > 0:
    compliance = (people_with_mask / total_people_detected) * 100
    print(f"📈 อัตราการใส่หน้ากาก: {compliance:.1f}%")

print("👋 ปิดโปรแกรมเรียบร้อย")

