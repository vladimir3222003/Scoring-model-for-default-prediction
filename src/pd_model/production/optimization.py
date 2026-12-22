from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def quantize_onnx_model(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".quant_", dir=output_path.parent) as temp_dir:
        preprocessed_path = Path(temp_dir) / "preprocessed.onnx"
        quant_pre_process(str(input_path), str(preprocessed_path))
        quantize_dynamic(
            model_input=str(preprocessed_path),
            model_output=str(output_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
    onnx.checker.check_model(str(output_path))
