
import ast
import json
import time
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort

from app.config import VIOLATION_CLASS_MAP, get_settings
from app.models import Detection


class PPEViolationDetector:
    """ONNX Runtime CPU-based PPE detector."""

    def __init__(self) -> None:
        self.session = None
        self.names = {}
        self.input_name = None
        self.output_name = None
        self.metadata = {}
        self._lock = Lock()

    def load(self, model_path: Path, metadata_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {model_path}"
            )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata not found: {metadata_path}"
            )

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        expected = {
            int(k): str(v)
            for k, v in metadata.get("classes", {}).items()
        }

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        input_info = session.get_inputs()[0]

        self.input_name = input_info.name
        self.output_name = session.get_outputs()[0].name

        actual = session.get_modelmeta().custom_metadata_map
        names = (
            ast.literal_eval(actual["names"])
            if "names" in actual
            else {}
        )

        if not names:
            raise ValueError(
                "ONNX model does not contain class names."
            )

        actual_names = {
            int(k): str(v)
            for k, v in names.items()
        }

        if expected != actual_names:
            raise ValueError(
                f"Model classes do not match metadata. "
                f"Expected={expected}; actual={actual_names}"
            )

        self.names = actual_names
        self.metadata = metadata
        self.session = session

    @staticmethod
    def _letterbox(image, new_size=416):
        """Resize image while preserving aspect ratio."""

        height, width = image.shape[:2]

        scale = min(
            new_size / width,
            new_size / height,
        )

        new_width = int(round(width * scale))
        new_height = int(round(height * scale))

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR,
        )

        pad_width = new_size - new_width
        pad_height = new_size - new_height

        left = pad_width // 2
        right = pad_width - left
        top = pad_height // 2
        bottom = pad_height - top

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        return padded, scale, left, top

    def predict(
        self,
        image_bytes: bytes,
    ) -> tuple[list[Detection], np.ndarray, tuple[int, int], float]:

        if self.session is None:
            raise RuntimeError("ONNX model is not loaded.")

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8,
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise ValueError(
                "The uploaded file is not a valid image."
            )

        settings = get_settings()

        if image.shape[1] > settings.max_frame_width:
            scale = settings.max_frame_width / image.shape[1]

            image = cv2.resize(
                image,
                (
                    settings.max_frame_width,
                    max(1, round(image.shape[0] * scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )

        height, width = image.shape[:2]

        input_size = 416

        resized, scale, pad_x, pad_y = self._letterbox(
            image,
            input_size,
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB,
        )

        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        tensor = np.ascontiguousarray(tensor)

        started = time.perf_counter()

        with self._lock:
            output = self.session.run(
                [self.output_name],
                {
                    self.input_name: tensor,
                },
            )[0]

        inference_ms = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        predictions = output[0].T

        boxes = predictions[:, :4]
        class_scores = predictions[:, 4:]

        class_ids = np.argmax(
            class_scores,
            axis=1,
        )

        confidences = class_scores[
            np.arange(len(class_scores)),
            class_ids,
        ]

        valid = confidences >= settings.base_conf

        boxes = boxes[valid]
        confidences = confidences[valid]
        class_ids = class_ids[valid]

        if len(boxes) == 0:
            return (
                [],
                image.copy(),
                (width, height),
                inference_ms,
            )

        # Convert xywh to xyxy.
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        # Remove letterbox padding and restore image coordinates.
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale

        x1 = np.clip(x1, 0, width)
        y1 = np.clip(y1, 0, height)
        x2 = np.clip(x2, 0, width)
        y2 = np.clip(y2, 0, height)

        xyxy = np.column_stack(
            (x1, y1, x2, y2)
        )

        # Apply NMS separately for each class.
        kept_indices = []

        for class_id in np.unique(class_ids):
            class_indices = np.where(
                class_ids == class_id
            )[0]

            class_boxes = xyxy[class_indices]

            # OpenCV expects x, y, width, height.
            class_boxes_xywh = np.column_stack((
                class_boxes[:, 0],
                class_boxes[:, 1],
                class_boxes[:, 2] - class_boxes[:, 0],
                class_boxes[:, 3] - class_boxes[:, 1],
            ))

            class_kept = cv2.dnn.NMSBoxes(
                class_boxes_xywh.tolist(),
                confidences[class_indices].astype(float).tolist(),
                settings.base_conf,
                0.45,
            )

            if len(class_kept) > 0:
                kept_indices.extend(
                    class_indices[
                        np.array(class_kept).flatten()
                    ].tolist()
                )

        indices = np.array(
            kept_indices,
            dtype=int,
        )

        detections = []
        annotated = image.copy()

        if len(indices) == 0:
            return (
                detections,
                annotated,
                (width, height),
                inference_ms,
            )

        for index in indices:
            class_id = int(class_ids[index])
            class_name = self.names[class_id]

            confidence = round(
                float(confidences[index]),
                4,
            )

            bx1, by1, bx2, by2 = xyxy[index].tolist()

            config = VIOLATION_CLASS_MAP.get(class_name)

            is_violation = bool(
                config
                and config["enabled"]
                and confidence >= config["min_conf"]
            )

            detections.append(
                Detection(
                    class_name=class_name,
                    confidence_score=confidence,
                    bbox=[
                        float(bx1),
                        float(by1),
                        float(bx2),
                        float(by2),
                    ],
                    is_violation=is_violation,
                    color=(
                        "red" if is_violation else "green"
                    ),
                )
            )

            draw_color = (
                (0, 0, 255)
                if is_violation
                else (0, 180, 0)
            )

            cv2.rectangle(
                annotated,
                (int(bx1), int(by1)),
                (int(bx2), int(by2)),
                draw_color,
                2,
            )

            cv2.putText(
                annotated,
                f"{class_name} {confidence:.2f}",
                (int(bx1), max(18, int(by1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                draw_color,
                2,
            )

        return (
            detections,
            annotated,
            (width, height),
            inference_ms,
        )


detector = PPEViolationDetector()
