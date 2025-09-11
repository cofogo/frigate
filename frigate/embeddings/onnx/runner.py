"""Convenience runner for onnx models."""

import logging
import os.path
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import onnxruntime as ort

from frigate.const import MODEL_CACHE_DIR
from frigate.util.model import get_ort_providers
from frigate.util.rknn_converter import auto_convert_model, is_rknn_compatible

try:
    import openvino as ov
except ImportError:
    # openvino is not included
    pass

logger = logging.getLogger(__name__)


class BaseModelRunner(ABC):
    """Abstract base class for model runners."""

    def __init__(self, model_path: str, device: str, **kwargs):
        self.model_path = model_path
        self.device = device

    @abstractmethod
    def get_input_names(self) -> list[str]:
        """Get input names for the model."""
        pass

    @abstractmethod
    def get_input_width(self) -> int:
        """Get the input width of the model."""
        pass

    @abstractmethod
    def run(self, input: dict[str, Any]) -> Any | None:
        """Run inference with the model."""
        pass


class CudaGraphRunner(BaseModelRunner):
    """Encapsulates CUDA Graph capture and replay using ONNX Runtime IOBinding.

    This runner assumes a single tensor input and binds all model outputs.
    """

    def __init__(self, session: ort.InferenceSession, cuda_device_id: int, model_path: str = "", device: str = "CUDA"):
        super().__init__(model_path, device)
        self._session = session
        self._cuda_device_id = cuda_device_id
        self._captured = False
        self._io_binding: ort.IOBinding | None = None
        self._input_name: str | None = None
        self._output_names: list[str] | None = None
        self._input_ortvalue: ort.OrtValue | None = None
        self._output_ortvalues: ort.OrtValue | None = None

    def get_input_names(self) -> list[str]:
        """Get input names for the model."""
        return [input.name for input in self._session.get_inputs()]

    def get_input_width(self) -> int:
        """Get the input width of the model."""
        return self._session.get_inputs()[0].shape[3]

    def run(self, input: dict[str, Any]) -> Any | None:
        """Run inference with CUDA graphs."""
        # Extract the single tensor input (assuming one input)
        input_name = list(input.keys())[0]
        tensor_input = input[input_name]
        tensor_input = np.ascontiguousarray(tensor_input)

        if not self._captured:
            # Prepare IOBinding with CUDA buffers and let ORT allocate outputs on device
            self._io_binding = self._session.io_binding()
            self._input_name = input_name
            self._output_names = [o.name for o in self._session.get_outputs()]

            self._input_ortvalue = ort.OrtValue.ortvalue_from_numpy(
                tensor_input, "cuda", self._cuda_device_id
            )
            self._io_binding.bind_ortvalue_input(self._input_name, self._input_ortvalue)

            for name in self._output_names:
                # Bind outputs to CUDA and allow ORT to allocate appropriately
                self._io_binding.bind_output(name, "cuda", self._cuda_device_id)

            # First IOBinding run to allocate, execute, and capture CUDA Graph
            ro = ort.RunOptions()
            self._session.run_with_iobinding(self._io_binding, ro)
            self._captured = True
            return self._io_binding.copy_outputs_to_cpu()

        # Replay using updated input, copy results to CPU
        self._input_ortvalue.update_inplace(tensor_input)
        ro = ort.RunOptions()
        self._session.run_with_iobinding(self._io_binding, ro)
        return self._io_binding.copy_outputs_to_cpu()

class ONNXModelRunner(BaseModelRunner):
    """Run ONNX models using ONNX Runtime."""

    def __init__(self, model_path: str, device: str, requires_fp16: bool = False):
        super().__init__(model_path, device)
        self.requires_fp16 = requires_fp16
        self.ort: ort.InferenceSession = None
        self._load_model()

    def _load_model(self):
        """Load the ONNX model."""
        providers, options = get_ort_providers(
            self.device == "CPU",
            self.device,
            self.requires_fp16,
        )

        self.ort = ort.InferenceSession(
            self.model_path,
            providers=providers,
            provider_options=options,
        )

    def get_input_names(self) -> list[str]:
        return [input.name for input in self.ort.get_inputs()]

    def get_input_width(self) -> int:
        """Get the input width of the model."""
        return self.ort.get_inputs()[0].shape[3]

    def run(self, input: dict[str, Any]) -> Any | None:
        return self.ort.run(None, input)


class OpenVINOModelRunner(BaseModelRunner):
    """Run models using OpenVINO."""

    def __init__(self, model_path: str, device: str, **kwargs):
        super().__init__(model_path, device)
        self.ov: ov.Core = None
        self.interpreter = None
        self._load_model()

    def _load_model(self):
        """Load the OpenVINO model."""
        try:
            self.ov = ov.Core()
            self.interpreter = self.ov.compile_model(
                model=self.model_path, device_name=self.device
            )
        except Exception as e:
            logger.warning(
                f"OpenVINO failed to build model, using CPU instead: {e}"
            )
            raise

    def get_input_names(self) -> list[str]:
        input_names = []
        for input in self.interpreter.inputs:
            input_names.extend(input.names)
        return input_names

    def get_input_width(self) -> int:
        """Get the input width of the model."""
        input_info = self.interpreter.inputs
        first_input = input_info[0]

        try:
            partial_shape = first_input.get_partial_shape()
            # width dimension
            if len(partial_shape) >= 4 and partial_shape[3].is_static:
                return partial_shape[3].get_length()

            # If width is dynamic or we can't determine it
            return -1
        except Exception:
            try:
                # gemini says some ov versions might still allow this
                input_shape = first_input.shape
                return input_shape[3] if len(input_shape) >= 4 else -1
            except Exception:
                return -1

    def run(self, input: dict[str, Any]) -> Any | None:
        infer_request = self.interpreter.create_infer_request()

        try:
            # This ensures the model starts with a clean state for each sequence
            # Important for RNN models like PaddleOCR recognition
            infer_request.reset_state()
        except Exception:
            # this will raise an exception for models with AUTO set as the device
            pass

        outputs = infer_request.infer(input)
        return outputs


class RKNNModelRunner(BaseModelRunner):
    """Run RKNN models for embeddings."""

    def __init__(self, model_path: str, device: str = "AUTO", model_type: str = None):
        super().__init__(model_path, device)
        self.model_type = model_type
        self.rknn = None
        self._load_model()

    def _load_model(self):
        """Load the RKNN model."""
        try:
            from rknnlite.api import RKNNLite

            self.rknn = RKNNLite(verbose=False)

            if self.rknn.load_rknn(self.model_path) != 0:
                logger.error(f"Failed to load RKNN model: {self.model_path}")
                raise RuntimeError("Failed to load RKNN model")

            if self.rknn.init_runtime() != 0:
                logger.error("Failed to initialize RKNN runtime")
                raise RuntimeError("Failed to initialize RKNN runtime")

            logger.info(f"Successfully loaded RKNN model: {self.model_path}")

        except ImportError:
            logger.error("RKNN Lite not available")
            raise ImportError("RKNN Lite not available")
        except Exception as e:
            logger.error(f"Error loading RKNN model: {e}")
            raise

    def get_input_names(self) -> list[str]:
        """Get input names for the model."""
        # For CLIP models, we need to determine the model type from the path
        model_name = os.path.basename(self.model_path).lower()

        if "vision" in model_name:
            return ["pixel_values"]
        elif "arcface" in model_name:
            return ["data"]
        else:
            # Default fallback - try to infer from model type
            if self.model_type and "jina-clip" in self.model_type:
                if "vision" in self.model_type:
                    return ["pixel_values"]

            # Generic fallback
            return ["input"]

    def get_input_width(self) -> int:
        """Get the input width of the model."""
        # For CLIP vision models, this is typically 224
        model_name = os.path.basename(self.model_path).lower()
        if "vision" in model_name:
            return 224  # CLIP V1 uses 224x224
        elif "arcface" in model_name:
            return 112
        return -1

    def run(self, inputs: dict[str, Any]) -> Any:
        """Run inference with the RKNN model."""
        if not self.rknn:
            raise RuntimeError("RKNN model not loaded")

        try:
            input_names = self.get_input_names()
            rknn_inputs = []

            for name in input_names:
                if name in inputs:
                    if name == "pixel_values":
                        # RKNN expects NHWC format, but ONNX typically provides NCHW
                        # Transpose from [batch, channels, height, width] to [batch, height, width, channels]
                        pixel_data = inputs[name]
                        if len(pixel_data.shape) == 4 and pixel_data.shape[1] == 3:
                            # Transpose from NCHW to NHWC
                            pixel_data = np.transpose(pixel_data, (0, 2, 3, 1))
                        rknn_inputs.append(pixel_data)
                    else:
                        rknn_inputs.append(inputs[name])

            outputs = self.rknn.inference(inputs=rknn_inputs)
            return outputs

        except Exception as e:
            logger.error(f"Error during RKNN inference: {e}")
            raise

    def __del__(self):
        """Cleanup when the runner is destroyed."""
        if self.rknn:
            try:
                self.rknn.release()
            except Exception:
                pass


def get_model_runner(model_path: str, device: str, requires_fp16: bool = False, **kwargs) -> BaseModelRunner:
    """Factory function to create the appropriate model runner based on hardware capabilities.
    
    Args:
        model_path: Path to the model file
        device: Device to run on (CPU, CUDA, AUTO, etc.)
        requires_fp16: Whether the model requires FP16 precision
        **kwargs: Additional arguments passed to the runner
        
    Returns:
        BaseModelRunner: The appropriate model runner instance
    """
    # Try RKNN first if not CPU and compatible
    try:
        if device != "CPU" and is_rknn_compatible(model_path):
            rknn_path = auto_convert_model(model_path)
            if rknn_path:
                try:
                    return RKNNModelRunner(rknn_path, device, **kwargs)
                except Exception as e:
                    logger.debug(
                        f"Failed to load RKNN model, falling back to ONNX: {e}"
                    )
    except ImportError:
        pass

    # Get ONNX providers to check what's available
    providers, options = get_ort_providers(
        device == "CPU",
        device,
        requires_fp16,
    )

    # Try OpenVINO if available and preferred
    if "OpenVINOExecutionProvider" in providers:
        try:
            return OpenVINOModelRunner(model_path, device, **kwargs)
        except Exception as e:
            logger.warning(
                f"OpenVINO failed to build model, falling back to ONNX: {e}"
            )

    # Fall back to ONNX Runtime
    return ONNXModelRunner(model_path, device, requires_fp16, **kwargs)
