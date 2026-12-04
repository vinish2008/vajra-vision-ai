import cv2
import numpy as np


def load_and_resize(image_path: str, target_size: int = 416):
  """Load an image and resize it to a CPU-friendly resolution (e.g., 320 or 416 px)."""
  img = cv2.imread(image_path)
  if img is None:
    raise FileNotFoundError(f"Could not load image at: {image_path}")

  orig_h, orig_w = img.shape[:2]
  resized = cv2.resize(img, (target_size, target_size))
  print(
      f"Loaded {image_path} | Original: {orig_w}x{orig_h} -> Resized:"
      f" {target_size}x{target_size}"
  )
  return resized


def draw_detection_box(
    image, bbox: list, label: str, confidence: float, color=(0, 69, 255)
):
  """Draw a bounding box and confidence label on the image (BGR color format)."""
  x1, y1, x2, y2 = bbox
  cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)

  text = f"{label}: {confidence:.2f}"
  cv2.putText(
      image,
      text,
      (x1, max(y1 - 10, 20)),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      color,
      2,
  )
  return image


def extract_video_frames(
    video_path: str, output_dir: str, every_n_frames: int = 30
):
  """Extract sample frames from a recorded disaster video for CPU inference."""
  cap = cv2.VideoCapture(video_path)
  frame_idx = 0
  saved_count = 0

  while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
      break
    if frame_idx % every_n_frames == 0:
      out_path = f"{output_dir}/frame_{saved_count:04d}.jpg"
      cv2.imwrite(out_path, frame)
      saved_count += 1
    frame_idx += 1

  cap.release()
  print(f"Extracted {saved_count} frames from {video_path}")


if __name__ == "__main__":
  # Quick self-test using a synthetic 416x416 canvas
  blank_scene = np.zeros((416, 416, 3), dtype=np.uint8)
  annotated = draw_detection_box(
      blank_scene, [80, 100, 260, 310], "fire", 0.92, color=(0, 69, 255)
  )
  annotated = draw_detection_box(
      annotated, [150, 40, 350, 180], "smoke", 0.85, color=(200, 200, 200)
  )

  cv2.imwrite("engine_fire_smoke/day2_test_output.jpg", annotated)
  print("Saved day2_test_output.jpg successfully!")