from ultralytics import YOLO
import cv2

# Load the trained YOLOv8 model
model = YOLO(r'C:\Users\ASUS\OneDrive\Desktop\image_classification_project\Appro_Project_1(image_classification)\best.pt')

# Start webcam capture
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

CONFIDENCE_THRESHOLD = 0.25

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Run YOLOv8 inference on the frame
    results = model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, save=False, verbose=False)

    # Plot the results on the frame
    annotated_frame = results[0].plot()

    # Display the frame
    cv2.imshow('Real-Time Animal Detection', annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()


