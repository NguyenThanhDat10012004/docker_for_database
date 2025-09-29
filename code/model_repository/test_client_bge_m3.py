import tritonclient.http as httpclient
import numpy as np
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Cấu hình server Triton
TRITON_SERVER_URL = "localhost:8003" # Đảm bảo cổng này khớp với docker-compose hoặc cách bạn chạy Triton
MODEL_NAME = "bge-m3"

# Một đoạn văn bản dài để kiểm tra (có thể lặp lại nhiều lần để tạo các văn bản khác nhau)
base_long_text = (
    "Trí tuệ nhân tạo (AI) là một lĩnh vực của khoa học máy tính tập trung vào việc tạo ra các máy móc thông minh "
    "có khả năng thực hiện các nhiệm vụ thường đòi hỏi trí thông minh của con người. Các ứng dụng của AI rất đa dạng, "
    "từ xe tự lái, trợ lý ảo, đến chẩn đoán y khoa. Mô hình ngôn ngữ lớn như GPT-3 đã cho thấy khả năng đáng kinh ngạc "
    "trong việc hiểu và tạo ra văn bản tự nhiên. BGE-M3 là một mô hình embedding mạnh mẽ, có khả năng biểu diễn "
    "cả thông tin dày đặc và thưa thớt từ văn bản. Điều này làm cho nó trở nên hữu ích cho các tác vụ tìm kiếm và truy xuất thông tin."
)

def send_inference_request(text_input, request_id):
    """Gửi một yêu cầu suy luận đến Triton Server."""
    try:
        triton_client = httpclient.InferenceServerClient(url=TRITON_SERVER_URL, verbose=False)
        
        input_data = np.array([[text_input]], dtype=np.object_)
        input_tensor = httpclient.InferInput("TEXT_INPUT", input_data.shape, "BYTES")
        input_tensor.set_data_from_numpy(input_data)

        output_json = httpclient.InferRequestedOutput("JSON_OUTPUT", binary_data=True)

        start_time = time.time()
        results = triton_client.infer(
            model_name=MODEL_NAME,
            inputs=[input_tensor],
            outputs=[output_json],
            request_id=str(request_id) # Gán ID cho request để dễ theo dõi
        )
        end_time = time.time()

        json_output_bytes = results.as_numpy("JSON_OUTPUT")[0]
        entities = json.loads(json_output_bytes.decode('utf-8'))
        
        print(f"Request ID {request_id}: ✅ Thành công! Nhận được {len(entities)} chunks trong {end_time - start_time:.4f} giây.")
        
        # In chi tiết chunk đầu tiên để kiểm tra
        if entities:
            print(f"  Chunk 0 (ID: {entities[0]['id']}): '{entities[0]['text'][:50]}...'")
        
        return True, request_id, len(entities), (end_time - start_time)

    except Exception as e:
        print(f"Request ID {request_id}: ❌ Lỗi khi gọi server: {e}")
        return False, request_id, 0, 0


if __name__ == "__main__":
    num_concurrent_requests = 10  # Số lượng yêu cầu sẽ được gửi đồng thời (hoặc gần đồng thời)
    num_total_requests = 20     # Tổng số yêu cầu muốn gửi

    print(f"Đang chuẩn bị gửi {num_total_requests} yêu cầu, với {num_concurrent_requests} yêu cầu đồng thời.")
    print("Quan sát log của Triton Server để thấy các batch được hình thành.")
    print("-" * 50)

    all_requests_data = []
    for i in range(num_total_requests):
        # Tạo một văn bản hơi khác nhau cho mỗi request để tránh trùng lặp hash ID trong model.py
        text_for_request = f"Request {i+1}. " + base_long_text
        all_requests_data.append((text_for_request, i + 1))

    results_summary = []
    
    # Sử dụng ThreadPoolExecutor để gửi các yêu cầu đồng thời
    with ThreadPoolExecutor(max_workers=num_concurrent_requests) as executor:
        # Gửi các task và lưu trữ các Future objects
        future_to_request = {executor.submit(send_inference_request, text, req_id): req_id for text, req_id in all_requests_data}

        # Chờ đợi và xử lý kết quả khi chúng hoàn thành
        for future in as_completed(future_to_request):
            success, req_id, num_chunks, duration = future.result()
            results_summary.append({
                "id": req_id,
                "success": success,
                "chunks": num_chunks,
                "duration": duration
            })

    print("-" * 50)
    print("\n--- TỔNG KẾT ---")
    
    total_successful = sum(1 for r in results_summary if r["success"])
    total_duration = sum(r["duration"] for r in results_summary if r["success"])
    
    print(f"Tổng số yêu cầu đã gửi: {num_total_requests}")
    print(f"Tổng số yêu cầu thành công: {total_successful}")
    
    if total_successful > 0:
        avg_duration = total_duration / total_successful
        print(f"Thời gian trung bình mỗi yêu cầu thành công: {avg_duration:.4f} giây")
    else:
        print("Không có yêu cầu nào thành công.")
    
    print("\nKiểm tra log của Triton Server để xác nhận rằng các batch đã được tạo.")