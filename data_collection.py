import cv2
import time
import sys
import shutil

# Set the video capture properties
video_width = 1920
video_height = 1080
video_fps = 20

# Create a VideoCapture object for the Raspberry Pi camera
cap = cv2.VideoCapture(0)
cap.set(3, video_width)
cap.set(4, video_height)
cap.set(5, video_fps)

# Define the video codec and create a VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

output_filename = 'training_data/'+str(time.strftime("%Y%m%d-%H%M%S"))+'.mp4'
out = cv2.VideoWriter(output_filename, fourcc, video_fps, (video_width, video_height))

# Start capturing and recording video

while True:
    ret, frame = cap.read()  # Read a frame from the camera
   
    if not ret:
        break
   
    # Display the captured frame
    cv2.imshow('Video Capture', frame)
   
    # Write the frame to the video file if space is available
    total, used, free = shutil.disk_usage("/")
    if used / total * 100 >= 95:
        break
    else:
        out.write(frame)
   
    # Break the loop if 'q' is pressed
    '''if cv2.waitKey(1) & 0xFF == ord('q'):
        break'''

# Release the resources
cap.release()
out.release()
cv2.destroyAllWindows()
