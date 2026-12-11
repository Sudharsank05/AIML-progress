
import cv2

# Open the webcam
camera = cv2.VideoCapture(0)

# Run the camera continuously
while True:

    # Read video from camera
    ret, frame = camera.read()

    # Display the video
    cv2.imshow("My Camera", frame)

    # Press Q to close the camera
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera
camera.release()

# Close all windows
cv2.destroyAllWindows()
