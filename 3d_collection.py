import pyrealsense2 as rs
import numpy as np
import cv2

def capture_orbbec_gemini2():
    # Configure depth and color streams
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Enable streams
    config.enable_stream(rs.stream.depth, 1280, 800, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
    config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)
    
    # Start streaming
    pipeline.start(config)
    
    try:
        while True:
            # Wait for a coherent set of frames
            frames = pipeline.wait_for_frames()
            
            # Get individual frames
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            infrared_frame_1 = frames.get_infrared_frame(1)
            infrared_frame_2 = frames.get_infrared_frame(2)
            
            if not depth_frame or not color_frame or not infrared_frame_1 or not infrared_frame_2:
                continue
            
            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            infrared_image_1 = np.asanyarray(infrared_frame_1.get_data())
            infrared_image_2 = np.asanyarray(infrared_frame_2.get_data())
            
            # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            
            # Stack all images horizontally
            images = np.hstack((color_image, depth_colormap, infrared_image_1, infrared_image_2))
            
            # Show images
            cv2.namedWindow('Orbbec Gemini 2 Streams', cv2.WINDOW_AUTOSIZE)
            cv2.imshow('Orbbec Gemini 2 Streams', images)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        # Stop streaming
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_orbbec_gemini2()
