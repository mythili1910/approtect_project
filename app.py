from ultralytics import YOLO
import cv2
import os

model=YOLO(r'C:\Users\ASUS\OneDrive\Desktop\image_classification_project\Appro_Project_1(image_classification)\best.pt')

image_path=r'C:\Users\ASUS\OneDrive\Desktop\image_classification_project\Appro_Project_1(image_classification)\train\images\healthy_139.jpg'

results=model(image_path,save=True,conf=0.25)

output_dir=results[0].save_dir
output_img_path=os.path.join(output_dir,os.path.basename(image_path))

img=cv2.imread(output_img_path)
cv2.imshow('Detection',img)
cv2.waitKey(0)
cv2.destrouAllWindow()
