import cv2
import numpy as np
import time
import os
import logging
from pathlib import Path
import face_recognition
from ultralytics import YOLO
import threading
from deepface import DeepFace

logging.basicConfig(filename='events.log', level=logging.INFO,
                    format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')


class FrameGrabber(threading.Thread):
    def __init__(self, src=0, width=1280, height=720):
        super().__init__(daemon=True)
        self.capture = cv2.VideoCapture(src)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = True
        if not self.capture.isOpened():
            raise RuntimeError("Failed to open camera!")

    def run(self):
        while self.running:
            ret, frame = self.capture.read()
            if ret:
                with self.lock:
                    self.latest_frame = frame

    def read(self):
        with self.lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def stop(self):
        self.running = False
        self.capture.release()


class FaceRecognitionSystem:
    def __init__(self):
        self.known_faces_encodings = []
        self.known_faces_names = []
        self.face_locations = []
        self.face_names = []
        self.face_emotions = []
        self.people_boxes = []
        self.phone_boxes = []
        self.user_stats = {}
        self.anomaly_timers = {}
        self.is_recording = False
        self.video_writer = None
        self.record_end_time = 0
        self.pose_model = YOLO("yolov8n-pose.pt")
        self.object_model = YOLO("yolov8n.pt")
        device = "cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
        self.pose_model.to(device)
        self.object_model.to(device)
        self.frame_count = 0
        self.lock = threading.Lock()

    def determine_pose(self, keypoints):
        if keypoints is None:
            return "Unknown"
        pts = keypoints.cpu().numpy()
        if pts.shape[0] < 17:
            return "Unknown"

        def valid(idx):
            return pts[idx][0] > 0 or pts[idx][1] > 0

        if not (valid(5) and valid(6) and valid(11) and valid(12)):
            return "Unknown"

        s_y = (pts[5][1] + pts[6][1]) / 2
        h_y = (pts[11][1] + pts[12][1]) / 2

        k_y = None
        if valid(13) and valid(14):
            k_y = (pts[13][1] + pts[14][1]) / 2

        a_y = None
        if valid(15) and valid(16):
            a_y = (pts[15][1] + pts[16][1]) / 2

        if a_y is not None and abs(s_y - a_y) < 150:
            return "Lying"

        if k_y is not None and k_y < h_y + 50:
            return "Sitting"

        if s_y > h_y - 30:
            return "Leaning"

        return "Standing"

    def load_known_faces(self, folder="photos"):
        if not os.path.exists(folder):
            return False
        for p_folder in Path(folder).iterdir():
            if p_folder.is_dir():
                for p_path in list(p_folder.glob("*.jpg")) + list(p_folder.glob("*.png")):
                    img = face_recognition.load_image_file(str(p_path))
                    enc = face_recognition.face_encodings(img)
                    if enc:
                        self.known_faces_encodings.append(enc[0])
                        self.known_faces_names.append(p_folder.name)
        return len(self.known_faces_encodings) > 0

    def update_analytics(self, name, pose, phone, frame):
        now = time.time()
        if name not in self.user_stats:
            self.user_stats[name] = {"start": now, "poses": {}, "last_pose": None, "total_sec": 0}
            self.anomaly_timers[name] = {"Lying": 0, "Leaning": 0}
            logging.info(f"New person: {name}")

        stats = self.user_stats[name]
        stats["total_sec"] = int(now - stats["start"])
        stats["poses"][pose] = stats["poses"].get(pose, 0) + 1

        if pose != stats["last_pose"]:
            logging.info(f"Pose change: {name} -> {pose}")
            stats["last_pose"] = pose

        if phone:
            logging.warning(f"Phone detected: {name}")
            self.start_rec(frame)

        for p_type in ["Lying", "Leaning"]:
            if pose == p_type:
                if self.anomaly_timers[name][p_type] == 0:
                    self.anomaly_timers[name][p_type] = now
                limit = 30 if p_type == "Lying" else 15
                if now - self.anomaly_timers[name][p_type] > limit:
                    logging.error(f"ANOMALY: {name} {p_type} > {limit}s")
                    self.start_rec(frame)
            else:
                self.anomaly_timers[name][p_type] = 0

        if pose == "Lying":
            self.start_rec(frame)

    def start_rec(self, frame):
        self.record_end_time = time.time() + 5
        if not self.is_recording:
            self.is_recording = True
            os.makedirs("incidents", exist_ok=True)
            path = f"incidents/inc_{time.strftime('%Y%m%d_%H%M%S')}.avi"
            self.video_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'XVID'), 10.0,
                                                (frame.shape[1], frame.shape[0]))

    def get_emotion(self, frame, face_index, num_faces):
        try:
            results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)
            if isinstance(results, dict):
                results = [results]
            if face_index < len(results):
                return results[face_index].get('dominant_emotion', 'neutral')
        except Exception:
            pass
        return "neutral"

    def find_person_pose(self, face_l, face_t, face_r, face_b, p_boxes):
        face_cx = (face_l + face_r) / 2
        face_cy = (face_t + face_b) / 2
        for x1, y1, x2, y2, st in p_boxes:
            if x1 <= face_cx <= x2 and y1 <= face_cy <= y2:
                return st
        return p_boxes[0][4] if p_boxes else "Unknown"

    def process_frame(self, frame):
        p_boxes = []
        ph_boxes = []

        res_p = self.pose_model.predict(frame, verbose=False)
        for r in res_p:
            if r.boxes is not None and r.keypoints is not None:
                for b, k in zip(r.boxes, r.keypoints.xy):
                    c = b.xyxy[0]
                    st = self.determine_pose(k)
                    p_boxes.append((int(c[0]), int(c[1]), int(c[2]), int(c[3]), st))

        res_o = self.object_model.predict(frame, classes=[67], conf=0.5, verbose=False)
        for r in res_o:
            if r.boxes is not None:
                for b in r.boxes:
                    c = b.xyxy[0]
                    ph_boxes.append((int(c[0]), int(c[1]), int(c[2]), int(c[3])))

        if self.is_recording:
            if time.time() < self.record_end_time:
                if self.video_writer is not None:
                    self.video_writer.write(frame)
            else:
                self.is_recording = False
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None

        if self.frame_count % 5 == 0:
            scale = 0.25
            small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb)
            encs = face_recognition.face_encodings(rgb, locs)

            names, emos, scaled_locs = [], [], []

            for i, enc in enumerate(encs):
                name = "Unknown"
                if self.known_faces_encodings:
                    match = face_recognition.compare_faces(self.known_faces_encodings, enc, 0.6)
                    if any(match):
                        name = self.known_faces_names[
                            np.argmin(face_recognition.face_distance(self.known_faces_encodings, enc))]
                names.append(name)

                t, r, b, l = locs[i]
                st = int(t / scale), int(r / scale), int(b / scale), int(l / scale)
                scaled_locs.append(st)
                ft, fr, fb, fl = st

                emo = self.get_emotion(frame, i, len(encs))
                emos.append(emo)

                is_ph = any(fl >= px1 and fr <= px2 and ft >= py1 and fb <= py2
                            for px1, py1, px2, py2 in ph_boxes)
                cur_p = self.find_person_pose(fl, ft, fr, fb, p_boxes)
                self.update_analytics(name, cur_p, is_ph, frame)

            with self.lock:
                self.face_locations = scaled_locs
                self.face_names = names
                self.face_emotions = emos

        with self.lock:
            self.people_boxes = p_boxes
            self.phone_boxes = ph_boxes

        self.frame_count += 1

    def draw(self, frame, fps):
        with self.lock:
            pose_colors = {
                "Standing": (0, 255, 0),
                "Sitting": (0, 255, 0),
                "Leaning": (0, 255, 255),
                "Lying": (0, 0, 255),
                "Unknown": (255, 0, 0),
            }

            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 0, 0.7, (0, 255, 255), 2)

            for x1, y1, x2, y2, st in self.people_boxes:
                color = pose_colors.get(st, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, st, (x1, y1 - 10), 0, 0.6, color, 2)

            for x1, y1, x2, y2 in self.phone_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "Phone", (x1, y1 - 10), 0, 0.6, (0, 0, 255), 2)

            for i, (loc, name) in enumerate(zip(self.face_locations, self.face_names)):
                t, r, b, l = loc
                emo = self.face_emotions[i] if i < len(self.face_emotions) else ""
                timer = self.user_stats.get(name, {}).get("total_sec", 0)
                label = f"{name} {timer}s [{emo}]"
                face_color = (255, 0, 0) if name == "Unknown" else (255, 255, 0)
                cv2.rectangle(frame, (l, t), (r, b), face_color, 2)
                cv2.putText(frame, label, (l, t - 10), 0, 0.5, (255, 255, 255), 1)

            if self.is_recording:
                cv2.putText(frame, "RECORDING", (10, 60), 0, 0.7, (0, 0, 255), 2)

            panel_x = frame.shape[1] - 280
            cv2.rectangle(frame, (panel_x, 0), (frame.shape[1], len(self.user_stats) * 60 + 50), (30, 30, 30), -1)
            cv2.putText(frame, f"People: {len(self.people_boxes)}", (panel_x + 10, 25), 0, 0.6, (255, 255, 255), 1)

            for idx, (uname, stats) in enumerate(self.user_stats.items()):
                y = 50 + idx * 60
                pose = stats.get("last_pose", "?") or "?"
                total = stats.get("total_sec", 0)
                color = pose_colors.get(pose, (255, 255, 255))
                cv2.putText(frame, uname, (panel_x + 10, y), 0, 0.55, color, 1)
                cv2.putText(frame, f"{pose} | {total}s", (panel_x + 10, y + 20), 0, 0.45, (200, 200, 200), 1)
                poses_str = " ".join([f"{k[0]}:{v}" for k, v in list(stats["poses"].items())[:3]])
                cv2.putText(frame, poses_str, (panel_x + 10, y + 38), 0, 0.38, (150, 150, 150), 1)

    def cleanup(self):
        if self.video_writer is not None:
            self.video_writer.release()


def run():
    sys = FaceRecognitionSystem()
    sys.load_known_faces()
    grab = FrameGrabber()
    grab.start()
    p_time = time.time()
    try:
        while True:
            f = grab.read()
            if f is not None:
                c_time = time.time()
                fps = 1 / max(c_time - p_time, 1e-6)
                p_time = c_time
                sys.process_frame(f)
                sys.draw(f, fps)
                cv2.imshow("Smart Monitor", f)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        grab.stop()
        sys.cleanup()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()