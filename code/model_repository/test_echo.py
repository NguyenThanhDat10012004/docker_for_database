import tritonclient.http as httpclient
import numpy as np

TRITON_SERVER_URL = "localhost:8003"
MODEL_NAME = "echo_model"
text_to_test = "Hello Triton!"

try:
    triton_client = httpclient.InferenceServerClient(url=TRITON_SERVER_URL)
    print("--- TESTING ECHO MODEL ---")
    
    input_data = np.array([text_to_test], dtype=np.object_)
    
    input_tensor = httpclient.InferInput("ECHO_INPUT", input_data.shape, "BYTES")
    input_tensor.set_data_from_numpy(input_data)
    
    output_req = httpclient.InferRequestedOutput("ECHO_OUTPUT")

    results = triton_client.infer(
        model_name=MODEL_NAME,
        inputs=[input_tensor],
        outputs=[output_req]
    )
    
    string_length = results.as_numpy("ECHO_OUTPUT")[0]
    
    print(f"Input: '{text_to_test}'")
    print(f"✅ SUCCESS: Model returned length: {string_length}")
    assert string_length == len(text_to_test)

except Exception as e:
    print(f"❌ FAILED: Still getting an error.")
    print(e)