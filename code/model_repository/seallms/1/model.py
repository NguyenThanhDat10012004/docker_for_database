import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import triton_python_backend_utils as pb_utils
from langchain.llms import HuggingFacePipeline
import numpy as np

class TritonPythonModel:
    def initialize(self, args):
        self.model_pipeline = None
        self.llm = None
        self.tokenizer = None
        
        print("Loading model...")

        # Cấu hình lượng tử hóa 8-bit
        model_name = "SeaLLMs/SeaLLMs-v3-7B-Chat"
        
        # Sử dụng BitsAndBytesConfig cho 8-bit
        eight_bit_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=eight_bit_config, # Dùng cấu hình 8-bit
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            # Nếu muốn, bạn có thể thêm lại attn_implementation="flash_attention_2"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=True)

        self.model_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            max_new_tokens=2048,
            pad_token_id=self.tokenizer.eos_token_id,
            device_map="auto"
        )

        self.llm = HuggingFacePipeline(pipeline=self.model_pipeline)
        print("Model loaded successfully.")
    # def initialize(self, args):
    #     self.model_pipeline = None
    #     self.llm = None
    #     self.tokenizer = None
        
    #     # Load model and tokenizer
    #     print("Loading model...")
    #     nf4_config = BitsAndBytesConfig(
    #         load_in_4bit=True,
    #         bnb_4bit_quant_type="nf4",
    #         bnb_4bit_use_double_quant=True,
    #         bnb_4bit_compute_dtype=torch.bfloat16
    #     )

    #     MODEL_NAME = "SeaLLMs/SeaLLMs-v3-7B-Chat"

    #     model = AutoModelForCausalLM.from_pretrained(
    #         MODEL_NAME,
    #         quantization_config=nf4_config,
    #         trust_remote_code=True,
    #         low_cpu_mem_usage=True
    #     )
    #     self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False, trust_remote_code=True)

    #     self.model_pipeline = pipeline(
    #         "text-generation",
    #         model=model,
    #         tokenizer=self.tokenizer,
    #         max_new_tokens=2048,
    #         pad_token_id=self.tokenizer.eos_token_id,
    #         device_map="auto"
    #     )

    #     self.llm = HuggingFacePipeline(pipeline=self.model_pipeline)
    #     print("Model loaded successfully.")

    def execute(self, requests):
        responses = []
        
        for request in requests:
            # Lấy input từ request (prompt đã được xử lý)
            input_tensor = pb_utils.get_input_tensor_by_name(request, "PROMPT")
            prompt = input_tensor.as_numpy()[0][0].decode("utf-8")
            
            print(f"Received prompt: {prompt[:100]}...")

            # Sinh văn bản bằng mô hình
            try:
                generated_text = self.llm(prompt)
                print(f"Generated text: {generated_text[:100]}...")
            except Exception as e:
                generated_text = f"Error during generation: {e}"
                print(generated_text)

            # Tạo output tensor
            output_tensor = pb_utils.Tensor(
                "GENERATED_TEXT",
                np.array([generated_text.encode("utf-8")], dtype=np.object_)
            )
            
            # Tạo response
            response = pb_utils.InferenceResponse(
                output_tensors=[output_tensor]
            )
            responses.append(response)

        return responses