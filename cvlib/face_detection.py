# author: Arun Ponnusamy
# website: https://www.arunponnusamy.com

# import necessary packages
import cv2
import numpy as np
import os

is_initialized = False
prototxt = None
caffemodel = None
net = None

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

def detect_face(image, threshold=0.5, enable_gpu=False):
    
    if image is None:
        return None

    global is_initialized
    global prototxt
    global caffemodel
    global net
    
    if not is_initialized:

        # access resource files inside package
        prototxt = os.path.join(_DATA_DIR, 'deploy.prototxt')
        caffemodel = os.path.join(_DATA_DIR, 'res10_300x300_ssd_iter_140000.caffemodel')
        
        # read pre-trained wieights
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    
        is_initialized = True

    # enable GPU if requested
    if enable_gpu:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    
    (h, w) = image.shape[:2]

    # preprocessing input image
    blob = cv2.dnn.blobFromImage(image, 1.0, (300,300), (104.0,177.0,123.0))
    net.setInput(blob)

    # apply face detection
    detections = net.forward()

    faces = []
    confidences = []

    # loop through detected faces
    for i in range(0, detections.shape[2]):
        conf = detections[0,0,i,2]

        # ignore detections with low confidence
        if conf < threshold:
            continue

        # get corner points of face rectangle
        box = detections[0,0,i,3:7] * np.array([w,h,w,h])
        (startX, startY, endX, endY) = box.astype('int')

        faces.append([startX, startY, endX, endY])
        confidences.append(conf)

    # return all detected faces and
    # corresponding confidences    
    return faces, confidences
