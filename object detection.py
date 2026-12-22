from ultralytics import YOLO
import cv2
import cvzone

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
model = YOLO("yolo11n.pt")

if not cap.isOpened():
    print("Camera not opening")
    exit()

while True:
    success, img = cap.read()

    if not success or img is None:
        print("Webcam frame not received!")
        break

    print(img.shape)

    results = model.predict(img,  verbose=False)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 =map(int,box.xyxy[0])
            w, h = x2-x1, y2-y1
            conf = int(box.conf[0] * 100)
            cls = int(box.cls[0])
            name = model.names[cls]
            cvzone.cornerRect(img, (x1, y1, w, h))
            cvzone.putTextRect(img, f"{name} {conf}",  (x1 , y1-10), scale=1)

            cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1))
            
    print(img.shape)
    cv2.imshow("object detection", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()    