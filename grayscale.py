import cv2
import cvzone

img = cv2.imread('shape image.jpg.avif')
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
imgStack = cvzone.stackImages([img, img_gray], 2, 0.5)
cv2.imshow('Stacked Images', imgStack)

cv2.waitKey(0)