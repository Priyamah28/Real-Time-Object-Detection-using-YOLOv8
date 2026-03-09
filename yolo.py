
import cv2
import numpy as np
from ultralytics import YOLO

# Load a pretrained YOLOv8n model
yolo_model = YOLO('yolov8n.pt')

# Function to get unique colors for each class.
def get_class_colors(cls_num):
    base_colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    color_index = cls_num % len(base_colors)
    increments = [(1, -2, 1), (-2, 1, -1), (1, -1, 2)]
    color = [base_colors[color_index][i] + increments[color_index][i] * (cls_num // len(base_colors)) % 256 for i in range(3)]
    return tuple(color)

def detect_and_annotate(frame):
    """
    Performs object detection on a single video frame and draws
    bounding boxes with class labels and confidence scores.

    Args:
        frame (np.ndarray): A single frame from a video stream.

    Returns:
        np.ndarray: The frame with detected objects annotated.
        list: A list of detected bounding boxes.
    """
    if frame is None:
        return None, None
    
    # YOLO model expects BGR images, which is standard for OpenCV
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Perform object detection
    results = yolo_model(frame_bgr, verbose=False)
    
    # Extract the first result from the list
    r = results[0]
    
    # Draw annotations on a copy of the frame
    annotated_frame = frame_bgr.copy()
    
    # Get class names
    classes_names = r.names
    
    # Iterate over each detected box
    for box in r.boxes:
        if box.conf[0] > 0.4:  # Confidence threshold
            # Get coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Get class index
            cls = int(box.cls[0])
            
            # Get the respective color
            color = get_class_colors(cls)
            
            # Draw the rectangle
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Put the class name and confidence on the image
            label = f'{classes_names[cls]} {box.conf[0]:.2f}'
            cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    # Convert the annotated frame back to RGB for Gradio to display correctly
    annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    
    return annotated_frame_rgb, r.boxes