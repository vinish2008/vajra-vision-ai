from collections import deque
from datetime import datetime, timezone
import json
import os
import cv2
from detector import FireSmokeDetector


class StreamFireSmokeMonitor:

  def __init__(self, weights_path="engine_fire_smoke/best.pt", confirm_frames=3):
    self.detector = FireSmokeDetector(
        weights_path=weights_path, conf_thresh=0.40
    )
    self.confirm_frames = confirm_frames
    self.history = deque(maxlen=confirm_frames)

  def process_stream(
      self, source=0, max_frames=60, save_video="engine_fire_smoke/outputs/day6_stream_demo.mp4"
  ):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
      raise RuntimeError(f"Unable to open video source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0

    os.makedirs(os.path.dirname(save_video), exist_ok=True)
    writer = cv2.VideoWriter(
        save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    frame_logs = []
    frame_idx = 0

    while frame_idx < max_frames:
      ret, frame = cap.read()
      if not ret:
        break

      frame_idx += 1
      temp_path = "engine_fire_smoke/outputs/_tmp_frame.jpg"
      cv2.imwrite(temp_path, frame)

      result = self.detector.predict_image(temp_path)
      has_hazard = result["detection_count"] > 0
      self.history.append(has_hazard)

      # Debounce: trigger confirmed_hazard only if all N recent frames detected fire/smoke
      confirmed = (
          len(self.history) == self.confirm_frames and all(self.history)
      )

      # Draw bounding boxes and status overlay
      for det in result["detections"]:
        x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
        color = (0, 0, 255) if det["class"] == "fire" else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{det['class']} {det['confidence']:.2f}",
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

      status_text = (
          "STATUS: CONFIRMED HAZARD" if confirmed else "STATUS: MONITORING"
      )
      status_color = (0, 0, 255) if confirmed else (0, 200, 0)
      cv2.putText(
          frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2
      )
      writer.write(frame)

      frame_logs.append({
          "frame": frame_idx,
          "timestamp_utc": datetime.now(timezone.utc).isoformat(),
          "raw_detections": result["detection_count"],
          "debounced_hazard": confirmed,
          "inference_ms": result["inference_ms"],
      })

    cap.release()
    writer.release()
    if os.path.exists("engine_fire_smoke/outputs/_tmp_frame.jpg"):
      os.remove("engine_fire_smoke/outputs/_tmp_frame.jpg")

    log_path = "engine_fire_smoke/outputs/day6_stream_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
      json.dump(frame_logs, f, indent=2)

    print(
        f"Processed {frame_idx} frames | Video: {save_video} | Log: {log_path}"
    )


if __name__ == "__main__":
  monitor = StreamFireSmokeMonitor(confirm_frames=3)
  # Uses your laptop webcam (source=0) for 60 frames (~4 seconds).
  # You can also pass a video file path like "data/fire_video.mp4".
  monitor.process_stream(source=0, max_frames=60)