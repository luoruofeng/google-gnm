"""GNM realtime face-driving demo (webcam -> MediaPipe -> GNM -> three.js).

Pipeline:
  1. Browser captures webcam frames (or the page cycles through example photos
     when the server runs with ``--source``) and sends JPEG frames over a
     WebSocket.
  2. The server runs MediaPipe FaceLandmarker (blendshapes + head pose), maps
     the 52 ARKit blendshape scores onto the 68 semantic expression parameters
     of the GNM V4 OPENXR_HEAD model, and evaluates the mesh with
     ``gnm_numpy.GNM``.
  3. The 17,821 x 3 float32 vertices are sent back as binary and rendered by
     three.js in the browser.

Usage (run from the repository root with the project .venv):
  # webcam mode: open http://127.0.0.1:8765/ and click "开启摄像头"
  .venv\\Scripts\\python.exe gnm\\shape\\demos\\gnm_realtime_demo.py

  # webcam-less demo mode: cycles example photos pushed through the same pipeline
  .venv\\Scripts\\python.exe gnm\\shape\\demos\\gnm_realtime_demo.py ^
      --source gnm\\prediction\\fitter\\sample_data\\single_image
"""

import argparse
import asyncio
import base64
from collections import deque
import pathlib
import threading
import time
import urllib.parse

from aiohttp import WSMsgType, web
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gnm.shape import gnm_numpy
from gnm.shape.visualization import vertex_colors as vertex_colors_module
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

DEMO_DIR = pathlib.Path(__file__).resolve().parent
ASSETS_DIR = DEMO_DIR / "assets"
THREE_DIR = ASSETS_DIR / "three"
MODEL_PATH = ASSETS_DIR / "face_landmarker.task"
HTML_PATH = DEMO_DIR / "gnm_realtime_demo.html"

SAMPLE_DIR = (
    DEMO_DIR.parents[2]
    / "prediction"
    / "fitter"
    / "sample_data"
    / "single_image"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# MediaPipe ARKit blendshape -> OPENXR_HEAD expression parameters (name, gain).
MP_TO_OPENXR = {
    "browDownLeft": (("brow_lowerer_l", 1.0),),
    "browDownRight": (("brow_lowerer_r", 1.0),),
    "browInnerUp": (
        ("inner_brow_raiser_l", 1.0),
        ("inner_brow_raiser_r", 1.0),
    ),
    "browOuterUpLeft": (("outer_brow_raiser_l", 1.0),),
    "browOuterUpRight": (("outer_brow_raiser_r", 1.0),),
    "cheekPuff": (("cheek_puff_l", 1.0), ("cheek_puff_r", 1.0)),
    "cheekSquintLeft": (("cheek_raiser_l", 1.0),),
    "cheekSquintRight": (("cheek_raiser_r", 1.0),),
    "eyeBlinkLeft": (("eyes_closed_l", 1.0),),
    "eyeBlinkRight": (("eyes_closed_r", 1.0),),
    "eyeSquintLeft": (("lid_tightener_l", 1.0),),
    "eyeSquintRight": (("lid_tightener_r", 1.0),),
    "eyeWideLeft": (("upper_lid_raiser_l", 1.0),),
    "eyeWideRight": (("upper_lid_raiser_r", 1.0),),
    "jawForward": (("jaw_thrust", 1.0),),
    "jawLeft": (("jaw_sideways_left", 1.0),),
    "jawRight": (("jaw_sideways_right", 1.0),),
    "jawOpen": (("jaw_drop", 1.0),),
    "mouthClose": (("lips_toward", 0.8),),
    "mouthDimpleLeft": (("dimpler_l", 1.0),),
    "mouthDimpleRight": (("dimpler_r", 1.0),),
    "mouthFrownLeft": (("lip_corner_depressor_l", 1.0),),
    "mouthFrownRight": (("lip_corner_depressor_r", 1.0),),
    "mouthFunnel": (
        ("lip_funneler_lb", 1.0),
        ("lip_funneler_lt", 1.0),
        ("lip_funneler_rb", 1.0),
        ("lip_funneler_rt", 1.0),
    ),
    "mouthLeft": (("mouth_left", 1.0),),
    "mouthRight": (("mouth_right", 1.0),),
    "mouthLowerDownLeft": (("lower_lip_depressor_l", 1.0),),
    "mouthLowerDownRight": (("lower_lip_depressor_r", 1.0),),
    "mouthPressLeft": (("lip_pressor_l", 1.0),),
    "mouthPressRight": (("lip_pressor_r", 1.0),),
    "mouthPucker": (("lip_pucker_l", 1.0), ("lip_pucker_r", 1.0)),
    "mouthRollLower": (("lip_suck_lb", 1.0), ("lip_suck_rb", 1.0)),
    "mouthRollUpper": (("lip_suck_lt", 1.0), ("lip_suck_rt", 1.0)),
    "mouthShrugLower": (("chin_raiser_b", 1.0),),
    "mouthShrugUpper": (("chin_raiser_t", 1.0),),
    "mouthSmileLeft": (("lip_corner_puller_l", 1.0),),
    "mouthSmileRight": (("lip_corner_puller_r", 1.0),),
    "mouthStretchLeft": (("lip_stretcher_l", 1.0),),
    "mouthStretchRight": (("lip_stretcher_r", 1.0),),
    "mouthUpperUpLeft": (("upper_lip_raiser_l", 1.0),),
    "mouthUpperUpRight": (("upper_lip_raiser_r", 1.0),),
    "noseSneerLeft": (("nose_wrinkler_l", 1.0),),
    "noseSneerRight": (("nose_wrinkler_r", 1.0),),
    # eyeLook* blendshapes are ignored: the OPENXR_HEAD model has no gaze
    # expression shape ("eyes_look_*" parameters do not deform the mesh).
}

# Neutral head position reported by MediaPipe (cm, camera space) used as the
# translation reference so that small head motions show up as mesh offsets.
MP_REFERENCE_TRANSLATION_CM = np.array([0.0, -1.6, -26.8], dtype=np.float32)
TRANSLATION_GAIN = 0.5
MAX_TRANSLATION_M = 0.10
MAX_POSE_ANGLE_RAD = np.deg2rad(55.0)


def _b64(arr, dtype):
  return base64.b64encode(
      np.ascontiguousarray(arr, dtype=dtype).tobytes()
  ).decode("ascii")


class FaceDriver:
  """MediaPipe blendshape/pose -> GNM OPENXR_HEAD vertex evaluation."""

  def __init__(self):
    self.gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.OPENXR_HEAD,
    )
    self.expression_names = list(self.gnm.expression_names)
    self.expression_index = {
        name: i for i, name in enumerate(self.expression_names)
    }
    self.joint_names = list(self.gnm.joint_names)
    self.neck_index = self.joint_names.index("neck")
    self.num_vertices = int(self.gnm.template_vertex_positions.shape[0])
    self.faces = np.ascontiguousarray(
        self.gnm.triangles_group("~eye_exteriors"), dtype="<u4"
    )
    self.colors = np.ascontiguousarray(
        vertex_colors_module.get_vertex_colors(gnm_np=self.gnm), dtype="<f4"
    )
    if "pupils" in self.gnm.vertex_group_names:
      self.colors[self.gnm.vertex_group_indices("pupils")] = 0.0
    self.neutral_vertices = np.ascontiguousarray(
        self.evaluate(
            np.zeros(len(self.expression_names), dtype=np.float32),
            np.zeros((len(self.joint_names), 3), dtype=np.float32),
            np.zeros(3, dtype=np.float32),
        ),
        dtype="<f4",
    )
    self.bbox_min = self.neutral_vertices.min(axis=0).astype(float)
    self.bbox_max = self.neutral_vertices.max(axis=0).astype(float)
    self.eye_indices = {}
    for label, joint in (("left", "left_eye"), ("right", "right_eye")):
      if joint in self.gnm.vertex_group_names:
        self.eye_indices[label] = (
            self.gnm.vertex_group_indices(joint),
            self.joint_names.index(joint),
        )

    self._landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
    )

    self.last_vertices_bytes = self.neutral_vertices.tobytes()
    self.last_meta = {"face": False, "top": [], "ms": 0.0}
    self.reset()

  def reset(self):
    self._expr = np.zeros(len(self.expression_names), dtype=np.float32)
    self._rot = np.zeros((len(self.joint_names), 3), dtype=np.float32)
    self._trans = np.zeros(3, dtype=np.float32)
    self._gaze_rot = {}
    self._last_face_ms = 0.0

  def evaluate(self, expression, rotations, translation):
    return self.gnm(
        expression=expression, rotations=rotations, translation=translation
    )

  def _targets_from_result(self, result):
    scores = {}
    for category in result.face_blendshapes[0]:
      scores[category.category_name] = float(category.score)

    expression = np.zeros(len(self.expression_names), dtype=np.float32)
    top = []
    for blendshape, targets in MP_TO_OPENXR.items():
      score = scores.get(blendshape, 0.0)
      if score <= 1e-4:
        continue
      for name, gain in targets:
        expression[self.expression_index[name]] += gain * score
      top.append((blendshape, score))
    expression = np.clip(expression, 0.0, 1.5)

    matrix = np.asarray(
        result.facial_transformation_matrixes[0], dtype=np.float64
    )
    rotvec = Rotation.from_matrix(matrix[:3, :3]).as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    if angle > MAX_POSE_ANGLE_RAD:
      rotvec *= MAX_POSE_ANGLE_RAD / angle
    rotations = np.zeros((len(self.joint_names), 3), dtype=np.float32)
    rotations[self.neck_index] = rotvec

    delta = (matrix[:3, 3] - MP_REFERENCE_TRANSLATION_CM) / 100.0
    translation = np.clip(
        delta * TRANSLATION_GAIN, -MAX_TRANSLATION_M, MAX_TRANSLATION_M
    ).astype(np.float32)

    # Optional gaze from eyeLook* blendshapes, applied as eyeball rotations.
    gaze = {}
    for label, joint in (("left", "left_eye"), ("right", "right_eye")):
      look_down = scores.get(f"eyeLookDown{label.title()}", 0.0)
      look_up = scores.get(f"eyeLookUp{label.title()}", 0.0)
      look_in = scores.get(f"eyeLookIn{label.title()}", 0.0)
      look_out = scores.get(f"eyeLookOut{label.title()}", 0.0)
      # world-aligned eyeball rotation axes: +x = pitch nose-down, +y = look
      # toward character's left, +z = roll; keep it small and smooth.
      gaze[label] = np.array(
          [
              (look_down - look_up) * 0.35,
              (look_out - look_in) * 0.35 * (1.0 if label == "left" else -1.0),
              0.0,
          ],
          dtype=np.float32,
      )
    top.sort(key=lambda item: -item[1])
    return expression, rotations, translation, gaze, top

  def process_frame(self, bgr, smooth=True):
    """Run detection + GNM evaluation on one BGR image.

    Args:
      bgr: (H, W, 3) uint8 BGR image.
      smooth: whether to apply EMA smoothing towards the new targets.

    Returns:
      (vertices float32 (N, 3), meta dict) or (None, meta) when no face.
    """
    start = time.perf_counter()
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    result = self._landmarker.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )
    if not result.face_blendshapes or not result.face_blendshapes[0]:
      return None, {"face": False, "top": [], "ms": self.last_meta["ms"]}
    expression, rotations, translation, gaze, top = (
        self._targets_from_result(result)
    )
    if smooth:
      alpha_expr, alpha_pose, alpha_trans = 0.55, 0.5, 0.35
      self._expr = alpha_expr * expression + (1 - alpha_expr) * self._expr
      self._rot = alpha_pose * rotations + (1 - alpha_pose) * self._rot
      self._trans = (
          alpha_trans * translation + (1 - alpha_trans) * self._trans
      )
      for joint, target in gaze.items():
        prev = self._gaze_rot.get(joint, np.zeros(3, dtype=np.float32))
        self._gaze_rot[joint] = 0.4 * target + 0.6 * prev
    else:
      self._expr = expression
      self._rot = rotations
      self._trans = translation
      self._gaze_rot = dict(gaze)

    joint_rot = self._rot.copy()
    for label, joint in (("left", "left_eye"), ("right", "right_eye")):
      if joint in self.joint_names and label in self._gaze_rot:
        joint_rot[self.joint_names.index(joint)] = self._gaze_rot[label]
    vertices = np.ascontiguousarray(
        self.evaluate(self._expr, joint_rot, self._trans), dtype=np.float32
    )
    meta = {
        "face": True,
        "ms": round((time.perf_counter() - start) * 1000.0, 2),
        "top": [[name, round(score, 3)] for name, score in top[:6]],
        "rotvec_deg": np.round(np.degrees(self._rot[self.neck_index]), 1).tolist(),
        "translation": np.round(self._trans, 3).tolist(),
        "displacement_m": round(
            float(np.abs(vertices - self.neutral_vertices).max()), 4
        ),
    }
    self.last_meta = meta
    self.last_vertices_bytes = vertices.astype("<f4").tobytes()
    return vertices, meta

  def process_jpeg(self, jpeg_bytes):
    bgr = cv2.imdecode(
        np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if bgr is None:
      return self.last_vertices_bytes, self.last_meta
    vertices, meta = self.process_frame(bgr)
    if vertices is None:
      # Keep the last pose briefly instead of popping back to neutral.
      return self.last_vertices_bytes, meta
    return self.last_vertices_bytes, meta


class DemoServer:
  """Holds the driver plus the optional example-image cycling state."""

  def __init__(self, source_path=None, source_interval=1.5):
    self.driver = FaceDriver()
    self._lock = threading.Lock()
    self.source_interval = float(source_interval)
    self.source_images = []
    self.source_index = 0
    if source_path:
      path = pathlib.Path(source_path)
      if path.is_dir():
        self.source_images = sorted(
            p
            for p in path.iterdir()
            if p.suffix.lower() in IMAGE_SUFFIXES
        )
      elif path.is_file():
        self.source_images = [path]
      else:
        # Try resolving relative to the repository root's parent chain.
        raise FileNotFoundError(f"--source not found: {source_path}")
    self.mode = "source" if self.source_images else "camera"
    self.info = self._build_info()

  def _build_info(self):
    driver = self.driver
    height, width = 640, 480
    fov = 22.0
    bbox_min, bbox_max = driver.bbox_min, driver.bbox_max
    center = 0.5 * (bbox_min + bbox_max)
    extent = bbox_max - bbox_min
    vfov = np.deg2rad(fov)
    hfov = 2.0 * np.arctan(np.tan(vfov / 2.0) * width / height)
    distance = max(
        extent[1] / (2.0 * np.tan(vfov / 2.0)),
        extent[0] / (2.0 * np.tan(hfov / 2.0)),
    ) * 1.12 + 0.5 * extent[2]
    camera = {
        "target": [float(center[0]), float(center[1]), float(center[2])],
        "distance": float(distance),
        "fov": fov,
        "width": width,
        "height": height,
    }
    return {
        "mode": self.mode,
        "sourceIntervalMs": int(self.source_interval * 1000),
        "sourceNames": [p.name for p in self.source_images],
        "numVertices": driver.num_vertices,
        "numFaces": int(driver.faces.size // 3),
        "expressionCount": len(driver.expression_names),
        "vertices": _b64(driver.neutral_vertices, "<f4"),
        "faces": _b64(driver.faces, "<u4"),
        "colors": _b64(driver.colors, "<f4"),
        "camera": camera,
      }

  def process_jpeg_locked(self, jpeg_bytes):
    with self._lock:
      return self.driver.process_jpeg(jpeg_bytes)

  def next_source(self):
    path = self.source_images[self.source_index % len(self.source_images)]
    self.source_index += 1
    return path.name, path.read_bytes()


def create_app(server):
  async def index(_request):
    return web.FileResponse(
        HTML_PATH, headers={"Cache-Control": "no-store"}
    )

  async def app_js(_request):
    return web.FileResponse(
        DEMO_DIR / "gnm_realtime_demo.js", headers={"Cache-Control": "no-store"}
    )

  async def api_info(_request):
    info = dict(server.info)
    info["sourceIndex"] = server.source_index
    return web.json_response(info, headers={"Cache-Control": "no-store"})

  async def api_next_source(_request):
    if not server.source_images:
      raise web.HTTPNotFound(text="source mode is not enabled")
    name, data = server.next_source()
    return web.Response(
        body=data,
        content_type="image/jpeg",
        headers={
            "X-Source-Name": urllib.parse.quote(name),
            "X-Interval-Ms": str(server.info["sourceIntervalMs"]),
            "Cache-Control": "no-store",
        },
    )

  async def api_last(_request):
    return web.json_response(
        server.driver.last_meta, headers={"Cache-Control": "no-store"}
    )

  async def ws_handler(request):
    ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024)
    await ws.prepare(request)
    server.driver.reset()
    loop = asyncio.get_running_loop()
    async for message in ws:
      if message.type == WSMsgType.BINARY:
        payload, meta = await loop.run_in_executor(
            None, server.process_jpeg_locked, message.data
        )
        await ws.send_bytes(payload)
        await ws.send_json({"type": "meta", "meta": meta})
      elif message.type == WSMsgType.TEXT:
        if message.data == "reset":
          server.driver.reset()
        await ws.send_json({"type": "pong", "meta": server.driver.last_meta})
      elif message.type == WSMsgType.ERROR:
        break
    return ws

  app = web.Application(client_max_size=16 * 1024 * 1024)
  app.router.add_get("/", index)
  app.router.add_get("/app.js", app_js)
  app.router.add_get("/api/info", api_info)
  app.router.add_get("/api/next_source", api_next_source)
  app.router.add_get("/api/last", api_last)
  app.router.add_get("/ws", ws_handler)
  if THREE_DIR.is_dir():
    app.router.add_static("/static/three", str(THREE_DIR), show_index=False)
  return app


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8765)
  parser.add_argument(
      "--source",
      default=None,
      help=(
          "Image file or directory used instead of the webcam (cycles through"
          " the images through the exact same pipeline)."
      ),
  )
  parser.add_argument(
      "--source-interval",
      type=float,
      default=1.5,
      help="Seconds between two example images in --source mode.",
  )
  args = parser.parse_args()

  server = DemoServer(
      source_path=args.source, source_interval=args.source_interval
  )
  source_path = args.source
  app = create_app(server)
  print(f"GNM realtime demo: http://{args.host}:{args.port}/  (mode={server.mode})")
  if source_path is not None:
    print("Source images:", [p.name for p in server.source_images])
  else:
    print("Open the page in a browser and click '开启摄像头' to use the webcam.")
  web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
  main()
