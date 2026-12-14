from pathlib import Path
import cv2

# Load the YuNet face detection model (OpenCV 5 compatible)
model_path = Path(__file__).resolve().parent / "face_detection_yunet_2023mar.onnx"
if not model_path.exists():
    raise FileNotFoundError(f"Face detection model not found: {model_path}")

face_model = cv2.FaceDetectorYN.create(
    model=str(model_path),
    config="",
    input_size=(320, 320),
    score_threshold=0.9,
    nms_threshold=0.3,
    top_k=5000,
)

# Open the webcam
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open webcam (camera index 0)")

while True:
    # Capture video frame
    ret, frame = camera.read()

    if not ret:
        print("Camera not working")
        break

    # Match detector input size to the frame dimensions and detect faces
    height, width = frame.shape[:2]
    face_model.setInputSize((width, height))
    _, faces = face_model.detect(frame)

    # Draw rectangle around each face
    if faces is not None:
        for face in faces:
            x, y, w, h = map(int, face[:4])
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    # Display the video
    cv2.imshow("Face Detection", frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
