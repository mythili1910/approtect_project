model=YOLO(r'C:\Users\ASUS\OneDrive\Desktop\image_classification_project\Appro_Project_1(image_classification)\best.pt')

cap=cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: could not open webcam.")
    exit()

CONFIDENCE_THRESHOLD=0.25

while True:
    ret,frame=cap.read()
    if not ret:
        break

results=model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, save=false, verbose=false)

annotated_frame=results[0].plot()

cv2.imshow('Real-Time Fruit Detection',annotated_frame)

if cv2.waitKey(1)&0*FF==ord('q'):

 cap.release()
cv2.destroyAllWindows()
