import cv2
from cvzone.PoseModule import PoseDetector

detector = PoseDetector()
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = detector.findPose(img)
    limlist, bboxes = detector.findPosition(img)
     
    if bboxes:
        center = bboxes["center"]
    cv2.imshow("body Detection" , img)
    if cv2.waitKey(1) & 0xff == ord('q'):
        break
       