# pip install opencv-python open3d scikit-learn

import cv2
import numpy as np
import open3d as o3d
from sklearn.preprocessing import normalize

def capture_stereo_images():
    # Initialize stereo cameras (assuming two cameras)
    cap_left = cv2.VideoCapture(0)  # Left camera
    cap_right = cv2.VideoCapture(1)  # Right camera

    while True:
        ret_left, left_frame = cap_left.read()
        ret_right, right_frame = cap_right.read()

        if not ret_left or not ret_right:
            break

        # Display the resulting frames
        cv2.imshow('Left Frame', left_frame)
        cv2.imshow('Right Frame', right_frame)

        # Press 'q' to quit capturing
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()

    return left_frame, right_frame

def create_depth_map(left_image, right_image):
    # StereoSGBM matcher for depth map creation
    stereo = cv2.StereoSGBM_create(minDisparity=0,
                                   numDisparities=16,
                                   blockSize=15)
    gray_left = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
    
    depth_map = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0
    return depth_map

def create_point_cloud_from_depth(depth_map):
    height, width = depth_map.shape
    fx = fy = 500  # Focal length (example value)
    cx, cy = width // 2, height // 2  # Principal point (example value)

    points = []
    for v in range(height):
        for u in range(width):
            z = depth_map[v, u]
            if z > 0:  # Ignore zero-depth points
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                points.append([x, y, z])

    return np.array(points)

def optimize_point_cloud(points):
    clean_points = points[points[:, 2] > 0]  # Remove points with zero depth
    normalized_points = normalize(clean_points)  # Normalize to unit scale
    return normalized_points

def visualize_point_cloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    left_image, right_image = capture_stereo_images()
    depth_map = create_depth_map(left_image, right_image)
    points = create_point_cloud_from_depth(depth_map)
    optimized_points = optimize_point_cloud(points)
    visualize_point_cloud(optimized_points)