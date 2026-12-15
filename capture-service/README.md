# Card Image Capture Service (Python + OpenCV)

Independent multi-camera card image capture service designed around the 8-state capture pipeline:

`IDLE → MOVEMENT → VISIBILITY_CHECK → CAPTURING → FRAME_SELECTION → SUBMITTING → COMPLETED → COOLDOWN`

## Responsibilities
- **Stage 1 (Acquisition & Rolling Buffer)**: Thread-safe `FrameBuffer` retaining recent timestamped frames (`frame_id`, `timestamp_ms`, `iso_timestamp`) per camera, so brief card peeks are never lost.
- **Stage 2 (Movement Detection)**: `CardMovementDetector` combining MOG2 background subtraction and frame differencing inside each seat's ROI.
- **Stage 3 (Card Visibility Detection)**: Pluggable `VisibilityDetector` interface returning `{ card_visible, confidence, bounding_box }`.
  - Default: `OpenCvCardVisibilityDetector` (rank + suit corner-pair validation on clean cardstock; rejects face-down backs and hovering hands in ~10–30 ms).
  - Optional ONNX/YOLO slot: `YoloOnnxVisibilityDetector` (`--yolo-onnx path/to/card_vis.onnx` via OpenCV DNN).
- **Stage 4 (Quality Assessment & Best Frame Selection)**: Evaluates Sharpness, Brightness, Visibility, Occlusion, and Perspective independently of detection confidence; rejects blurred/occluded/dark frames instead of sending bad frames upstream.
- **Stage 5 (Cropping & Archive)**: Crops the card region with generous padding (`padding_x_ratio=0.90`, `padding_y_ratio=0.38`) at full original camera resolution and saves both `full.jpg` and `crop.jpg` + `meta.json` per event under `capture-service/captures/<event_id>/`.
- **Stage 6 (External Recognition API)**: Submits `{ event_id, table_id, seat_id, camera_id, timestamp, image }` to `POST http://127.0.0.1:3000/api/recognition/events`.

## Running
```bash
cd capture-service
.venv/bin/python -m app.main
# Dashboard & status API on http://localhost:8001
```

## Testing
```bash
cd capture-service
.venv/bin/pytest
```
