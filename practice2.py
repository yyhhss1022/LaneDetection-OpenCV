import cv2
import numpy as np

#이미지 출력
img=cv2.imread('road.png')
cv2.imshow('OriginalImage',img)
cv2.waitKey(0)

#이미지 회색으로
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("GrayScale", img_gray)
cv2.waitKey(0)

#가우시안 필터
img_gb = cv2.GaussianBlur(img_gray, (5,5),0)
cv2.imshow("GaussianBlur", img_gb)
cv2.waitKey(0)

#Canny edge
img_ce = cv2.Canny(img_gb, 100, 100)
cv2.imshow("CannyEdge", img_ce)
cv2.waitKey(0)

#ROI
def getROI(image):
    
    #사다리꼴 생성
    polygons = np.array([
        [(219, 808),
         (598, 479),
         (748, 488),
         (1280, 798)]
    ], dtype=np.int32)

    #이미지 동일 크기 검은색 마스크
    mask = np.zeros_like(image)

    #마스크 내부 흑백
    cv2.fillPoly(mask, polygons,255)

    #비트 연산으로 ROI 추출
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image

img_ROI = getROI(img_ce)
cv2.imshow("ROI", img_ROI)
cv2.waitKey(0)

#Hough line
lines = cv2.HoughLinesP(img_ROI, 1, np.pi/180, 50, np.array([]), minLineLength=50, maxLineGap=20)
line_image = np.zeros_like(img)

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)


cv2.imshow("HoughLines", img)
cv2.waitKey(0)

cv2.destroyAllWindows()