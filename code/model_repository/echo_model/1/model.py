import json
import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            # Lấy input tensor
            input_tensor = pb_utils.get_input_tensor_by_name(request, "ECHO_INPUT")
            # Lấy chuỗi text đầu tiên trong batch
            input_string = input_tensor.as_numpy()[0].decode('utf-8')
            
            # Tính độ dài chuỗi
            string_length = len(input_string)
            
            # Tạo output tensor là một số nguyên 32-bit
            output_tensor = pb_utils.Tensor(
                "ECHO_OUTPUT",
                np.array([string_length], dtype=np.int32)
            )
            
            # Gửi response
            inference_response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
            responses.append(inference_response)
        return responses