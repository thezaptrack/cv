#Initial script for drone object detection to GPS coordinates
import cv2
import numpy as np
from geopy.distance import geodesic
from geopy.point import Point
from roboflow import Roboflow
import os

def calculate_object_gps(drone_gps, bounding_box, image_size, fov_horizontal, fov_vertical):
    # Drone parameters
    altitude = 100  # meters
    
    # Image parameters
    img_width, img_height = image_size
    
    # Calculate the center of the bounding box
    x1, y1, x2, y2 = bounding_box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # Calculate the offset from the image center in pixels
    offset_x = center_x - img_width / 2
    offset_y = center_y - img_height / 2
    
    # Calculate the ground distance covered by the image
    ground_width = 2 * altitude * np.tan(np.radians(fov_horizontal / 2))
    ground_height = 2 * altitude * np.tan(np.radians(fov_vertical / 2))
    
    # Calculate the ground distance per pixel
    meters_per_pixel_x = ground_width / img_width
    meters_per_pixel_y = ground_height / img_height
    
    # Calculate the offset in meters
    offset_meters_x = offset_x * meters_per_pixel_x
    offset_meters_y = offset_y * meters_per_pixel_y
    
    # Calculate the distance and bearing
    distance = np.sqrt(offset_meters_x**2 + offset_meters_y**2)
    bearing = np.degrees(np.arctan2(offset_meters_x, -offset_meters_y))
    
    # Calculate the new GPS coordinate
    start = Point(drone_gps[0], drone_gps[1])
    destination = geodesic(meters=distance).destination(start, bearing)
    
    return (destination.latitude, destination.longitude)

def perform_object_detection(image_path, model):
    # Perform inference
    result = model.predict(image_path, confidence=40, overlap=30).json()
    
    # Extract bounding boxes
    bounding_boxes = []
    for prediction in result['predictions']:
        x1 = prediction['x'] - prediction['width'] / 2
        y1 = prediction['y'] - prediction['height'] / 2
        x2 = prediction['x'] + prediction['width'] / 2
        y2 = prediction['y'] + prediction['height'] / 2
        bounding_boxes.append((x1, y1, x2, y2))
    
    return bounding_boxes

# Setup Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace().project("YOUR_PROJECT_NAME")
model = project.version(1).model

# Example usage:
# drone_gps = (37.7749, -122.4194)  # San Francisco coordinates as an example
# image_path = "path/to/your/image.jpg"
# image_size = (1920, 1080)  # Full HD resolution
# fov_horizontal = 83  # DJI Mavic Mini horizontal FOV
# fov_vertical = 66  # DJI Mavic Mini vertical FOV

# # Perform object detection
# bounding_boxes = perform_object_detection(image_path, model)

# # Calculate GPS coordinates for each detected object
# for bbox in bounding_boxes:
#     object_gps = calculate_object_gps(drone_gps, bbox, image_size, fov_horizontal, fov_vertical)
#     print(f"Object GPS coordinates: {object_gps}")

