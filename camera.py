"""
camera.py - start the OAK-D S2 and read color + depth frames.

    queue = start_camera(pipeline)
    rgb, depth, t = read_frame(queue)

Based on the official example depthai-core/examples/python/ImageAlign/depth_align.py (Camera ->
StereoDepth, depth aligned to the color camera, Sync pairs the two). What I changed:
  * the depth settings below, measured on this camera,
  * both images are rotated 180 degrees, because the camera hangs upside down.

Every frame: rgb = 1280x800 color image (undistorted); depth = 640x400 depth in mm (0 = no depth),
lined up with the color image (color pixel (x, y) = depth pixel (x // 2, y // 2)); t = timestamp in
seconds on dai.Clock (the key logger uses the same clock).

Depth settings: confidence threshold 55 (in DepthAI v3 a higher number is stricter; 220 threw away
about 90% of the depth); only the temporal filter, because the speckle and spatial filters slowed
the camera to about 12 FPS.
"""
import datetime

import cv2
import depthai as dai

FPS = 30
RGB_SIZE = (1280, 800)
DEPTH_SIZE = (640, 400)


def start_camera(pipeline):
    pipeline.setAutoCalibrationMode(dai.Pipeline.AutoCalibrationMode.OFF)   # never re-calibrate

    color = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B, sensorFps=FPS)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C, sensorFps=FPS)
    rgb = color.requestOutput(RGB_SIZE, dai.ImgFrame.Type.BGR888p, fps=FPS, enableUndistortion=True)

    stereo = pipeline.create(dai.node.StereoDepth).build(
        left.requestOutput(DEPTH_SIZE, fps=FPS), right.requestOutput(DEPTH_SIZE, fps=FPS),
        presetMode=dai.node.StereoDepth.PresetMode.FAST_ACCURACY)
    # Align depth to a small copy of the color image (depth size), so it lines up with the color.
    color.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888p, fps=FPS, enableUndistortion=True).link(stereo.inputAlignTo)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setSubpixelFractionalBits(4)
    settings = stereo.initialConfig
    settings.setConfidenceThreshold(55)
    settings.postProcessing.thresholdFilter.minRange = 400       # depth outside 0.4-3.5 m -> 0
    settings.postProcessing.thresholdFilter.maxRange = 3500
    settings.postProcessing.temporalFilter.enable = True

    sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(datetime.timedelta(milliseconds=15))
    rgb.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])
    queue = sync.out.createOutputQueue(maxSize=60, blocking=False)
    pipeline.start()
    return queue


def read_frame(queue):
    frames = queue.get()
    rgb = cv2.rotate(frames["rgb"].getCvFrame(), cv2.ROTATE_180)
    depth = cv2.rotate(frames["depth"].getFrame(), cv2.ROTATE_180)
    return rgb, depth, frames["rgb"].getTimestamp().total_seconds()
