'''import time
import csv
import pickle
import os

import cv2
import face_recognition
from picamera2 import Picamera2
from ultralytics import YOLO


def main():
    # ========== Load encodings and YOLO ==========
    print("[INFO] loading encodings...")
    with open("encodings.pickle", "rb") as f:
        data = pickle.load(f)
    known_encodings = data["encodings"]
    known_names = data["names"]

    print("[INFO] loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")
    target_classes = {39: "bottle", 56: "couch"}

    # ========== Init Picamera2 ==========
    picam2 = Picamera2()
    cam_res = (640, 480)
    cam_config = picam2.create_preview_configuration(
        main={"format": "XRGB8888", "size": cam_res}
    )
    picam2.configure(cam_config)
    picam2.start()
    time.sleep(2)

    # ========== Paths and logging ==========
    video_name = "video_20s.mp4"
    csv_name = "detections_20s.csv"
    frames_dir = "frames_20s"
    os.makedirs(frames_dir, exist_ok=True)

    log_rows = []
    VIDEO_DURATION = 20.5  # seconds
    start_time = time.time()
    cv_scale = 2

    # Colors
    FACE_COLOR = (255, 255, 0)
    OBJ_COLOR_BOTTLE = (255, 0, 255)
    OBJ_COLOR_COUCH = (0, 255, 255)
    TEXT_COLOR = (0, 255, 255)

    print("[INFO] capturing ~20.5-second sequence + detections...")

    frame_index = 0

    try:
        while True:
            elapsed = time.time() - start_time
            if elapsed >= VIDEO_DURATION:
                print("[INFO] capture window complete!")
                break

            current_t = elapsed

            # -------- Capture frame --------
            frame = picam2.capture_array()  # BGRA
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # -------- FACE RECOGNITION --------
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            small_rgb = cv2.resize(
                rgb, (rgb.shape[1] // cv_scale, rgb.shape[0] // cv_scale)
            )

            boxes_small = face_recognition.face_locations(small_rgb)
            encodings = face_recognition.face_encodings(small_rgb, boxes_small)

            names_conf = []
            for enc in encodings:
                matches = face_recognition.compare_faces(known_encodings, enc)
                name = "Unknown"
                conf = 0.0

                if True in matches:
                    matched_idxs = [i for i, b in enumerate(matches) if b]
                    counts = {}
                    for idx in matched_idxs:
                        person = known_names[idx]
                        counts[person] = counts.get(person, 0) + 1
                    name = max(counts, key=counts.get)
                    conf = counts[name] / float(sum(counts.values()))

                names_conf.append((name, conf))

            # Scale boxes back up
            boxes_full = []
            for (top, right, bottom, left) in boxes_small:
                boxes_full.append((
                    top * cv_scale,
                    right * cv_scale,
                    bottom * cv_scale,
                    left * cv_scale
                ))

            # Draw faces + log
            for ((t, r, b, l), (name, conf)) in zip(boxes_full, names_conf):
                cv2.rectangle(frame_bgr, (l, t), (r, b), FACE_COLOR, 3)
                cv2.putText(frame_bgr, f"{name} {conf:.2f}", (l, t - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, FACE_COLOR, 2)

                log_rows.append({
                    "time": current_t,
                    "type": "face",
                    "label": name,
                    "confidence": f"{conf:.4f}",
                })

            # -------- YOLO (bottle + couch only) --------
            results = model(frame_bgr, classes=[39, 56], conf=0.3, verbose=False)
            dets = results[0].boxes

            for det in dets:
                cls_id = int(det.cls.item())
                conf = float(det.conf.item())
                if cls_id not in target_classes:
                    continue

                label = target_classes[cls_id]
                x1, y1, x2, y2 = map(int, det.xyxy[0])

                box_color = OBJ_COLOR_BOTTLE if label == "bottle" else OBJ_COLOR_COUCH
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 3)
                cv2.putText(frame_bgr, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

                log_rows.append({
                    "time": current_t,
                    "type": "object",
                    "label": label,
                    "confidence": f"{conf:.4f}",
                })

            # -------- Time overlays --------
            wall_time = time.strftime("%H:%M:%S", time.localtime())
            cv2.putText(frame_bgr, wall_time, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame_bgr, f"{elapsed:4.1f}/{VIDEO_DURATION:.1f} s", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

            # -------- Save frame as image --------
            frame_path = os.path.join(frames_dir, f"frame_{frame_index:04d}.jpg")
            cv2.imwrite(frame_path, frame_bgr)
            frame_index += 1

            # Optional preview
            cv2.imshow("20s Detection Recording", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] stopped early by user")
                break

    finally:
        picam2.close()
        cv2.destroyAllWindows()

        # Save CSV
        with open(csv_name, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["time", "type", "label", "confidence"]
            )
            writer.writeheader()
            writer.writerows(log_rows)

        print(f"[INFO] Saved detections CSV: {csv_name}")
        print(f"[INFO] Saved {frame_index} frames in {frames_dir}")

    # ========== Build video from saved frames (trim invalid) ==========
    valid_frames = []
    for i in range(frame_index):
        frame_path = os.path.join(frames_dir, f"frame_{i:04d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        valid_frames.append(frame)

    num_valid = len(valid_frames)
    if num_valid > 1:
        # Compute FPS from valid frames; playback may still be <20 s on slow Pi
        fps = max(0.5, num_valid / VIDEO_DURATION)
        print(f"[INFO] Building video at {fps:.2f} FPS from {num_valid} valid frames...")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(video_name, fourcc, fps, cam_res)

        for frame in valid_frames:
            out.write(frame)

        out.release()
        print(f"[INFO] Saved video: {video_name}")
    else:
        print("[WARN] Not enough valid frames to build video")


if __name__ == "__main__":
    main()
'''
import time
import csv
import pickle
import os

import cv2
import face_recognition
from picamera2 import Picamera2
from ultralytics import YOLO


def main():
    # ========== Load encodings and YOLO ==========
    print("[INFO] loading encodings...")
    with open("encodings.pickle", "rb") as f:
        data = pickle.load(f)
    known_encodings = data["encodings"]
    known_names = data["names"]

    print("[INFO] loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")
    target_classes = {39: "bottle", 56: "couch"}

    # ========== Init Picamera2 ==========
    picam2 = Picamera2()
    cam_res = (640, 480)
    cam_config = picam2.create_preview_configuration(
        main={"format": "XRGB8888", "size": cam_res}
    )
    picam2.configure(cam_config)
    picam2.start()
    time.sleep(2)

    # ========== Paths and logging ==========
    video_name = "video_22s_outdoor.mp4"
    csv_name = "detections_22s_outdoor.csv"
    frames_dir = "frames_22s_outdoor"
    os.makedirs(frames_dir, exist_ok=True)

    log_rows = []
    VIDEO_DURATION = 22.0  # seconds (extended window)
    start_time = time.time()
    cv_scale = 2

    # Colors
    FACE_COLOR = (255, 255, 0)
    OBJ_COLOR_BOTTLE = (255, 0, 255)
    OBJ_COLOR_COUCH = (0, 255, 255)
    TEXT_COLOR = (0, 255, 255)

    print("[INFO] capturing ~22-second bright sequence + detections...")

    frame_index = 0

    try:
        while True:
            elapsed = time.time() - start_time
            if elapsed >= VIDEO_DURATION:
                print("[INFO] capture window complete!")
                break

            current_t = elapsed

            # -------- Capture frame --------
            frame = picam2.capture_array()  # BGRA
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # -------- FACE RECOGNITION --------
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            small_rgb = cv2.resize(
                rgb, (rgb.shape[1] // cv_scale, rgb.shape[0] // cv_scale)
            )

            boxes_small = face_recognition.face_locations(small_rgb)
            encodings = face_recognition.face_encodings(small_rgb, boxes_small)

            names_conf = []
            for enc in encodings:
                matches = face_recognition.compare_faces(known_encodings, enc)
                name = "Unknown"
                conf = 0.0

                if True in matches:
                    matched_idxs = [i for i, b in enumerate(matches) if b]
                    counts = {}
                    for idx in matched_idxs:
                        person = known_names[idx]
                        counts[person] = counts.get(person, 0) + 1
                    name = max(counts, key=counts.get)
                    conf = counts[name] / float(sum(counts.values()))

                names_conf.append((name, conf))

            # Scale boxes back up
            boxes_full = []
            for (top, right, bottom, left) in boxes_small:
                boxes_full.append((
                    top * cv_scale,
                    right * cv_scale,
                    bottom * cv_scale,
                    left * cv_scale
                ))

            # Draw faces + log
            for ((t, r, b, l), (name, conf)) in zip(boxes_full, names_conf):
                cv2.rectangle(frame_bgr, (l, t), (r, b), FACE_COLOR, 3)
                cv2.putText(frame_bgr, f"{name} {conf:.2f}", (l, t - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, FACE_COLOR, 2)

                log_rows.append({
                    "time": current_t,
                    "type": "face",
                    "label": name,
                    "confidence": f"{conf:.4f}",
                })

            # -------- YOLO (bottle + couch only) --------
            results = model(frame_bgr, classes=[39, 56], conf=0.3, verbose=False)
            dets = results[0].boxes

            for det in dets:
                cls_id = int(det.cls.item())
                conf = float(det.conf.item())
                if cls_id not in target_classes:
                    continue

                label = target_classes[cls_id]
                x1, y1, x2, y2 = map(int, det.xyxy[0])

                box_color = OBJ_COLOR_BOTTLE if label == "bottle" else OBJ_COLOR_COUCH
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 3)
                cv2.putText(frame_bgr, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

                log_rows.append({
                    "time": current_t,
                    "type": "object",
                    "label": label,
                    "confidence": f"{conf:.4f}",
                })

            # -------- Time overlays --------
            wall_time = time.strftime("%H:%M:%S", time.localtime())
            cv2.putText(frame_bgr, wall_time, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame_bgr, f"{elapsed:4.1f}/{VIDEO_DURATION:.1f} s", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

            # -------- Save frame as image --------
            frame_path = os.path.join(frames_dir, f"frame_{frame_index:04d}.jpg")
            cv2.imwrite(frame_path, frame_bgr)
            frame_index += 1

            # Optional preview
            cv2.imshow("22s Detection Recording (bright)", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] stopped early by user")
                break

    finally:
        picam2.close()
        cv2.destroyAllWindows()

        # Save CSV
        with open(csv_name, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["time", "type", "label", "confidence"]
            )
            writer.writeheader()
            writer.writerows(log_rows)

        print(f"[INFO] Saved detections CSV: {csv_name}")
        print(f"[INFO] Saved {frame_index} frames in {frames_dir}")

    # ========== Build video from saved frames (trim invalid) ==========
    valid_frames = []
    for i in range(frame_index):
        frame_path = os.path.join(frames_dir, f"frame_{i:04d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        valid_frames.append(frame)

    num_valid = len(valid_frames)
    if num_valid > 1:
        fps = max(0.5, num_valid / VIDEO_DURATION)
        print(f"[INFO] Building video at {fps:.2f} FPS from {num_valid} valid frames...")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(video_name, fourcc, fps, cam_res)

        for frame in valid_frames:
            out.write(frame)

        out.release()
        print(f"[INFO] Saved video: {video_name}")
    else:
        print("[WARN] Not enough valid frames to build video")


if __name__ == "__main__":
    main()
