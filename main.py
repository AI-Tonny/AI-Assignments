import torch
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import requests
import pygame

from collections import Counter
import time
import datetime

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

yolov5_model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
yolov5_model.eval()

resnet50_model = models.resnet50(pretrained=True)
resnet50_model.eval()

device = torch.device('cpu')

yolov5_model = yolov5_model.to(device)
resnet50_model = resnet50_model.to(device)

LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"

labels_en = requests.get(LABELS_URL).json()
labels_ua = {
    "person": "людина", "bicycle": "велосипед", "car": "автомобіль", "motorcycle": "мотоцикл",
    "airplane": "літак", "bus": "автобус", "train": "потяг", "truck": "вантажівка",
    "boat": "човен", "traffic light": "світлофор", "fire hydrant": "гідрант", "stop sign": "знак стоп",
    "parking meter": "паркувальний автомат", "bench": "лавка", "bird": "птах", "cat": "кіт",
    "dog": "собака", "horse": "кінь", "sheep": "вівця", "cow": "корова",
    "elephant": "слон", "bear": "ведмідь", "zebra": "зебра", "giraffe": "жирафа",
    "backpack": "рюкзак", "umbrella": "парасоля", "handbag": "сумка", "tie": "краватка",
    "suitcase": "валіза", "frisbee": "фрісбі", "skis": "лижі", "snowboard": "сноуборд",
    "sports ball": "спортивний м'яч", "kite": "повітряний змій", "baseball bat": "beйсбольна біта", "baseball glove": "бейсбольна рукавиця",
    "skateboard": "скейтборд", "surfboard": "серфборд", "tennis racket": "тенісна ракетка", "bottle": "пляшка",
    "wine glass": "келих", "cup": "чашка", "fork": "виделка", "knife": "ніж",
    "spoon": "ложка", "bowl": "миска", "banana": "банан", "apple": "яблуко",
    "sandwich": "сендвіч", "orange": "апельсин", "broccoli": "броколі", "carrot": "морква",
    "hot dog": "хот-дог", "pizza": "піца", "donut": "пончик", "cake": "торт",
    "chair": "стілець", "couch": "диван", "potted plant": "вазон", "bed": "ліжко",
    "dining table": "обідній стіл", "toilet": "унітаз", "tv": "телевізор", "laptop": "ноутбук",
    "mouse": "миша", "remote": "пульт", "keyboard": "клавіатура", "cell phone": "телефон",
    "microwave": "мікрохвильовка", "oven": "піч", "toaster": "тостер", "sink": "раковина",
    "refrigerator": "холодильник", "book": "книга", "clock": "годинник", "vase": "ваза",
    "scissors": "ножиці", "teddy bear": "плюшеве ведмежа", "hair drier": "фен", "toothbrush": "зубна щітка"
}

roi_start, roi_end = None, None
is_selecting = False

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def select_roi(event, x, y, flags, param):
    global roi_start, roi_end, is_selecting
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_start, is_selecting = (x, y), True
    elif event == cv2.EVENT_MOUSEMOVE and is_selecting:
        roi_end = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        roi_end, is_selecting = (x, y), False

def predict_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = transform(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = resnet50_model(img_tensor)

    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    top_prob, top_idx = torch.max(probabilities, 0)

    top_class = labels_en[top_idx.item()]
    confidence = top_prob.item()

    return top_class, confidence

def draw_text_with_background(frame, text, position, font_scale=0.8, thickness=2):
    font = cv2.FONT_HERSHEY_COMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y - text_height - baseline), (x + text_width, y + baseline), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)

def draw_info_about_detected_objects(frame, detected_objects):
    h, w, _ = frame.shape
    x_offset = w - 250
    y_offset = 60

    cv2.putText(frame, "TOP 3:", (x_offset, y_offset - 30), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 255), 2)

    for i, (name, count) in enumerate(detected_objects):
        text = f"{name}: {count}"
        y = y_offset + (i * 30)

        cv2.putText(frame, text, (x_offset, y), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, text, (x_offset, y), cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 255, 255), 2)

def run_real_time_detection(camera_id=0, confidence_threshold=0.3):
    global roi_start, roi_end
    pygame.mixer.init()
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened(): return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow('Real-Time Object Detection')
    cv2.setMouseCallback('Real-Time Object Detection', select_roi)

    print("Починаємо обробку відеопотоку. Натисніть 'q' для виходу.")

    min_area, max_area = 50000, 500000
    objects_detected = set()
    fps_start_time = time.time()
    fps_counter, fps = 0, 0
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]

    with open("detections.txt", "a", encoding="utf-8") as file:
        while True:
            ret, frame = cap.read()
            if not ret: break

            try:
                results = yolov5_model(frame)
                detections = results.pandas().xyxy[0]

                rx1, ry1, rx2, ry2 = 0, 0, 1280, 720
                if roi_start and roi_end:
                    rx1, ry1 = min(roi_start[0], roi_end[0]), min(roi_start[1], roi_end[1])
                    rx2, ry2 = max(roi_start[0], roi_end[0]), max(roi_start[1], roi_end[1])
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
                    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)

                current_objects = set(detections[detections['confidence'] >= confidence_threshold]['name'].tolist())
                objects_detected = current_objects & objects_detected

                names_on_frame = [labels_ua.get(name, name) for name in detections['name']]
                top_three = Counter(names_on_frame).most_common(3)

                for idx, detection in detections.iterrows():
                    confidence = detection['confidence']
                    if confidence < confidence_threshold: continue

                    x1, y1, x2, y2 = int(detection['xmin']), int(detection['ymin']), int(detection['xmax']), int(detection['ymax'])
                    cx, cy, area = (x1 + x2) // 2, (y1 + y2) // 2, (x2 - x1) * (y2 - y1)

                    in_zone = (rx1 < cx < rx2) and (ry1 < cy < ry2)
                    correct_size = (min_area <= area <= max_area)

                    if not (in_zone and correct_size): continue

                    if detection["name"] not in objects_detected:
                        match detection["name"]:
                            case "person":
                                pygame.mixer.Sound("detection_sounds/person_detected_sound.mp3").play()
                            case "cell phone":
                                pygame.mixer.Sound("detection_sounds/cell_phone_detected_sound.mp3").play()
                            case "book":
                                pygame.mixer.Sound("detection_sounds/book_detected_sound.mp3").play()
                            case "cup":
                                pygame.mixer.Sound("detection_sounds/cup_detected_sound.mp3").play()
                            case "chair":
                                pygame.mixer.Sound("detection_sounds/chair_detected_sound.mp3").play()

                    objects_detected.add(detection["name"])

                    class_name = labels_ua.get(detection['name'], detection['name'])
                    color = colors[idx % len(colors)]

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    label = f"{class_name} - {round(confidence * 100, 2)}%"
                    draw_info_about_detected_objects(frame, top_three)
                    draw_text_with_background(frame, label, (x1, y1 - 10))
            except Exception as e: print(f"Помилка при обробці кадру: {e}")

            fps_counter +=  1
            if time.time() - fps_start_time >= 1.0:
                for _, detection in detections.iterrows():
                    file.write(f"[{datetime.datetime.now()}] Виявлено: {labels_ua.get(detection['name'], detection['name'])} ({(detection['confidence'] * 100):.2f} %)\n")
                fps, fps_counter, fps_start_time = fps_counter, 0, time.time()

            draw_text_with_background(frame, f"FPS: {fps}", (10, 30))
            draw_text_with_background(frame, f"Area: {min_area}-{max_area} | W(inc)/S(dec) E(inc)/D(dec)", (10, 70), 0.5)
            draw_text_with_background(frame, f"R: Reset ROI", (10, 100), 0.5)
            cv2.imshow('Real-Time Object Detection', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('w'): min_area += 1500
            elif key == ord('s'): min_area = max(0, min_area - 1500)
            elif key == ord('e'): max_area += 5000
            elif key == ord('d'): max_area = max(min_area + 500, max_area - 5000)
            elif key == ord('r'): roi_start = roi_end = None

    cap.release()
    cv2.destroyAllWindows()

def main():
    try:
        run_real_time_detection(camera_id=0, confidence_threshold=0.4)
    except KeyboardInterrupt:
        print("Завершення роботи за запитом користувача.")
    except Exception as e:
        print(f"Помилка: {e}")


if __name__ == '__main__':
    main()