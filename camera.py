# start the OAK-D S2 and read aligned color + depth frames
# the depth-to-color alignment and the Sync node follow DepthAI's ImageAlign/depth_align.py example

import datetime

import cv2
import depthai as dai

FPS = 30
# 16:10 like the stereo cameras, so the color image can line up with the depth image at exactly half size
RGB_SIZE = (1280, 800)
# half of the stereo cameras' full 1280x800 (same as depth_align.py), which also lets depth work closer up
DEPTH_SIZE = (640, 400)

# CAM_A = color camera in the middle, CAM_B and CAM_C = the black-and-white left and right stereo cameras
RGB_SOCKET = dai.CameraBoardSocket.CAM_A
LEFT_SOCKET = dai.CameraBoardSocket.CAM_B
RIGHT_SOCKET = dai.CameraBoardSocket.CAM_C


def start_camera(pipeline):
    # keep the calibration stored on the camera, never re-calibrate on the fly
    pipeline.setAutoCalibrationMode(dai.Pipeline.AutoCalibrationMode.OFF)

    color = pipeline.create(dai.node.Camera).build(RGB_SOCKET)
    left = pipeline.create(dai.node.Camera).build(LEFT_SOCKET)
    right = pipeline.create(dai.node.Camera).build(RIGHT_SOCKET)
    # BGR888p is the BGR color order OpenCV uses, and undistortion straightens the lens's curved edges
    rgb = color.requestOutput(RGB_SIZE, dai.ImgFrame.Type.BGR888p, fps=FPS, enableUndistortion=True)
    left_out = left.requestOutput(DEPTH_SIZE, fps=FPS)
    right_out = right.requestOutput(DEPTH_SIZE, fps=FPS)

    # build() links left_out and right_out into the stereo node, which matches them to get depth
    # FAST_ACCURACY leaves a pixel empty when unsure instead of guessing and turns on none of the slow filters
    stereo = pipeline.create(dai.node.StereoDepth).build(left_out, right_out, presetMode=dai.node.StereoDepth.PresetMode.FAST_ACCURACY)
    # a second, half-size color output, only used to tell the stereo node which view and size to align depth to
    rgb_small = color.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888p, fps=FPS, enableUndistortion=True)
    # .link sends one node's output into another node's input
    # after this, color (x, y) = depth (x // 2, y // 2)
    rgb_small.link(stereo.inputAlignTo)
    # depth in 1/16 pixel steps (default is 1/32), the value used in the stereo_depth_from_host.py example
    stereo.setSubpixelFractionalBits(4)
    settings = stereo.initialConfig
    # anything outside 0.4-3.5 m becomes 0
    settings.postProcessing.thresholdFilter.minRange = 400
    settings.postProcessing.thresholdFilter.maxRange = 3500
    # smooths each depth pixel over the last few frames
    # the speckle and spatial filters are left off because they dropped the camera to about 12 FPS
    settings.postProcessing.temporalFilter.enable = True

    # pair each color frame with the depth frame taken within half a frame of it, as in depth_align.py
    sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(datetime.timedelta(seconds=1 / (2 * FPS)))
    rgb.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])
    # holds up to 2 s of frames (default 16) in case the main loop falls behind
    queue = sync.out.createOutputQueue(maxSize=60)
    pipeline.start()
    return queue


# returns color (1280x800), depth in mm (640x400, 0 = none) and the time in seconds
def read_frame(queue):
    # waits for the next color + depth pair from the Sync node
    frames = queue.get()
    # the camera hangs upside down
    rgb = cv2.rotate(frames["rgb"].getCvFrame(), cv2.ROTATE_180)
    depth = cv2.rotate(frames["depth"].getFrame(), cv2.ROTATE_180)
    # getTimestamp is on the computer's clock, the same one the key logger uses (dai.Clock.now())
    return rgb, depth, frames["rgb"].getTimestamp().total_seconds()
