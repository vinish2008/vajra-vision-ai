# Day 3: Object Detection & YOLOv11n Basics

- **Object Detection vs. Classification:** Classification only says *what* is in the image. Object detection (YOLOv11n) finds *where* the fire/smoke is using a bounding box `[x1, y1, x2, y2]` and gives a confidence score.
- **Why YOLOv11n:** It is a lightweight single-stage detector ("Nano" version) that runs fast on CPU-only laptops using 320x320 or 416x416 images.
- **Pipeline:** Image -> Resize (OpenCV) -> YOLOv11n Model -> Filter low confidence -> Output JSON & Bounding Box.