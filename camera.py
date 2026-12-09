"""Start the OAK-D S2 and read aligned color + depth frames.

Based on depthai-core/examples/python/ImageAlign/depth_align.py.
"""
import datetime

import cv2
import depthai as dai

FPS = 30
RGB_SIZE = (1280, 800)
DEPTH_SIZE = (640, 400)


def start_camera(pipeline):
    # keep the calibration stored on the camera, never re-calibrate on the fly
    pipeline.setAutoCalibrationMode(dai.Pipeline.AutoCalibrationMode.OFF)

    color = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B, sensorFps=FPS)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C, sensorFps=FPS)
    rgb = color.requestOutput(RGB_SIZE, dai.ImgFrame.Type.BGR888p, fps=FPS, enableUndistortion=True)

    stereo = pipeline.create(dai.node.StereoDepth).build(
        left.requestOutput(DEPTH_SIZE, fps=FPS), right.requestOutput(DEPTH_SIZE, fps=FPS),
        presetMode=dai.node.StereoDepth.PresetMode.FAST_ACCURACY)
    # align depth to a half-size color image, so color (x, y) = depth (x // 2, y // 2)
    color.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888p, fps=FPS, enableUndistortion=True).link(stereo.inputAlignTo)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setSubpixelFractionalBits(4)
    settings = stereo.initialConfig
    # higher = stricter in DepthAI v3; 220 threw away ~90% of the depth
    settings.setConfidenceThreshold(55)
    # anything outside 0.4-3.5 m becomes 0
    settings.postProcessing.thresholdFilter.minRange = 400
    settings.postProcessing.thresholdFilter.maxRange = 3500
    # only the temporal filter; speckle + spatial dropped the camera to ~12 FPS
    settings.postProcessing.temporalFilter.enable = True

    # pair each color frame with the depth frame taken within 15 ms of it
    sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(datetime.timedelta(milliseconds=15))
    rgb.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])
    queue = sync.out.createOutputQueue(maxSize=60, blocking=False)
    pipeline.start()
    return queue


def read_frame(queue):
    """Returns color (1280x800), depth in mm (640x400, 0 = none) and the time in seconds."""
    frames = queue.get()
    # the camera hangs upside down
    rgb = cv2.rotate(frames["rgb"].getCvFrame(), cv2.ROTATE_180)
    depth = cv2.rotate(frames["depth"].getFrame(), cv2.ROTATE_180)
    return rgb, depth, frames["rgb"].getTimestamp().total_seconds()
