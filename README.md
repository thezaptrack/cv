# zaptrack computer vision pipelines

## getting started

first install the required dependencies (preferably in a virtual environment)

```bash
$ pip install numpy opencv-python ultralytics
```

## object detection

to run the object detection pipeline, execute the corresponding file

```bash
$ python object_detection.py
```

this will open a graphical window displaying the output of the webcam frames processed in real-time
## 2D data collection on a raspberry pi 4

Initial setup:

```bash
$ 
```
To collect data:
```bash
  $ python3 data_collection.py
```
## 3D data collection on a raspberry pi 4

Initial setup:

```bash
$ sudo apt install cmake libopencv-dev
$ git clone https://github.com/orbbec/OrbbecSDK.git
$ cd OrbbecSDK/misc/scripts
$ sudo chmod +x ./install_udev_rules.sh
$ sudo ./install_udev_rules.sh
$ sudo udevadm control --reload && sudo udevadm trigger
$ sudo usermod -aG video $USER
$ python3 3d_collection.py
```
