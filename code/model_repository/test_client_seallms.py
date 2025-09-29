import tritonclient.http as httpclient
import numpy as np
from langchain.prompts import PromptTemplate
import time # Import thư viện time

# Khởi tạo client
try:
    client = httpclient.InferenceServerClient(url="localhost:8003", network_timeout=300.0)
    print("Triton client connected successfully.")
except Exception as e:
    print(f"Error connecting to Triton server: {e}")
    exit()

# Định nghĩa prompt template của bạn
extract_prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template=""" 
    Bạn là một trợ lý AI chuyên phân tích và trích xuất thông tin quan trọng từ tài liệu. 
    Hãy đọc nội dung tài liệu để tìm kiếm thông tin theo câu hỏi của người dùng.
    
    ### Nội dung tài liệu:
    {context}

    ### Câu hỏi:
    {question}
    
    ### Yêu cầu trích xuất:
    - Xác định và trích xuất chính xác các thông tin liên quan đến câu hỏi.
    - Nếu câu hỏi yêu cầu thông tin chi tiết, hãy trích xuất đoạn văn có nội dung phù hợp, nhưng đảm bảo không trích xuất quá dài.
    - Chỉ trích xuất những thông tin thật sự liên quan đến câu hỏi, không thêm thắt thông tin không cần thiết.
    - Trả lời ngắn gọn, dễ hiểu, và chính xác.
    - Nếu không có thông tin trích xuất phù hợp với câu hỏi thì hãy trả lời: "Tôi không biết"
    
    ### Yêu cầu câu trả lời:
    - Ngắn gọn, chính xác, đầy đủ, dễ hiểu

    Câu trả lời của bạn Answer:
    """
)

# Dữ liệu của người dùng
context = "Nội dung tài liệu về công ty A. Công ty A được thành lập năm 2000 tại Hà Nội, chuyên về phần mềm. Doanh thu năm 2023 là 10 triệu USD."
question = "Công ty A được thành lập khi nào và ở đâu?"

# Xử lý prompt template để tạo ra prompt hoàn chỉnh
final_prompt = extract_prompt_template.format(context=context, question=question)

print("Final Prompt prepared:")
print("="*50)
print(final_prompt)
print("="*50)

# Tạo input tensor để gửi đến Triton
input_tensor = httpclient.InferInput('PROMPT', [1, 1], 'BYTES')
input_tensor.set_data_from_numpy(
    np.array([[final_prompt.encode('utf-8')]], dtype=np.object_)
)

# Tạo output
output = httpclient.InferRequestedOutput('GENERATED_TEXT', binary_data=True)

# Gửi request và nhận response
try:
    # Ghi lại thời điểm bắt đầu
    start_time = time.time() 

    response = client.infer(
        model_name='seallms',
        inputs=[input_tensor],
        outputs=[output]
    )
    
    # Ghi lại thời điểm kết thúc
    end_time = time.time()
    
    # Tính toán thời gian xử lý
    inference_time = end_time - start_time
    
    # Lấy kết quả
    result = response.as_numpy('GENERATED_TEXT')
    generated_text = result[0].decode('utf-8')

    print("\nGenerated Text from LLM:")
    print("="*50)
    print(generated_text)
    print("="*50)
    
    # In thời gian xử lý
    print(f"Inference Time: {inference_time:.4f} seconds")

except Exception as e:
    print(f"Error during inference: {e}")