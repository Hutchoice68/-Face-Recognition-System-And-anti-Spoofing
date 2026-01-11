import face_recognition
import pickle
import os
import cv2
import numpy as np
from albumentations import Compose, GaussianBlur, RandomBrightnessContrast, GaussNoise

# ตั้งค่าพารามิเตอร์
main_data_folder = "D:\\Main_PRO_IOT\\Z_Face_Recognition\\Data_Person"  # โฟลเดอร์หลักที่เก็บโฟลเดอร์ย่อยทั้งหมด
output_encodings_file = "D:\\Main_PRO_IOT\\Z_Face_Recognition\\face_encodings.pkl"

known_encodings = []
known_names = []
known_labels = []

# ฟังก์ชันตรวจสอบภาพเบลอ
def is_blurry(image, threshold=100):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var < threshold

# ฟังก์ชันเพิ่มความคมชัด
def sharpen_image(image):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)

# ฟังก์ชันปรับแต่งภาพ (Augmentation)
def augment_image(image):
    transform = Compose([
        GaussianBlur(blur_limit=(3, 5), p=0.3),
        RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        GaussNoise(var_limit=(10.0, 30.0)),
    ])
    return transform(image=image)["image"]

# ประมวลผลทุกโฟลเดอร์ในโฟลเดอร์หลัก
for person_folder in os.listdir(main_data_folder):
    folder_path = os.path.join(main_data_folder, person_folder)
    
    # ตรวจสอบว่าเป็นโฟลเดอร์จริงๆ
    if not os.path.isdir(folder_path):
        continue
    
    # ทำความสะอาดชื่อโฟลเดอร์ (ลบช่องว่างส่วนเกิน)
    name = ' '.join(person_folder.split())
    print(f"🔍 Processing folder: {name}")
    
    # ประมวลผลทุกไฟล์ในโฟลเดอร์ย่อย
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(folder_path, filename)
            
            # อ่านภาพ
            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️ Could not read image {filename}, skipping...")
                continue
                
            # กรองภาพเบลอ
            if is_blurry(img):
                print(f"⚠️ Skipping blurry image: {filename}")
                continue
            
            # ปรับแสงและ Contrast
            img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(img)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            img = cv2.merge((l, a, b))
            img = cv2.cvtColor(img, cv2.COLOR_LAB2BGR)

            # ทำให้ภาพคมชัดขึ้น
            img = sharpen_image(img)

            # Data Augmentation
            img = augment_image(img)

            # แปลงเป็นรูปแบบที่ใช้กับ face_recognition
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_img)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(name)
                known_labels.append(name)
                print(f"✅ Processed {filename} as {name}")
            else:
                print(f"⚠️ No face found in {filename}")

# บันทึกข้อมูลลงไฟล์
if known_encodings:
    data = {"encodings": known_encodings, "names": known_names, "labels": known_labels}
    with open(output_encodings_file, "wb") as f:
        pickle.dump(data, f)
    print(f"\n🎉 Successfully saved {len(known_encodings)} face encodings from {len(set(known_names))} persons to {output_encodings_file}")
else:
    print("\n❌ No valid face encodings were generated")