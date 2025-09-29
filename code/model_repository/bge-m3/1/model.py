# model.py
import json
import numpy as np
import triton_python_backend_utils as pb_utils
from FlagEmbedding import BGEM3FlagModel
from transformers import AutoTokenizer
import torch

class TritonPythonModel:
    def initialize(self, args):
        """
        Khởi tạo model và tokenizer một lần duy nhất khi được load.
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Initializing BGE-M3 model on {self.device}...")
        
        model_name = "BAAI/bge-m3"
        
        # 1. Load model
        self.model = BGEM3FlagModel(
            model_name, 
            use_fp16=torch.cuda.is_available()
        )
        
        # 2. Load tokenizer (cần cho việc chia chunk)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 3. Đặt max_token_length (ví dụ: 8192 cho bge-m3)
        self.max_token_length = self.model.model.config.max_position_embeddings
        
        print("BGE-M3 model and tokenizer initialized.")
        print(f"Max token length set to: {self.max_token_length}")

    def _split_document_into_chunks(self, text):
        """
        Chia tài liệu thành các chunk dựa trên dấu chấm, đảm bảo mỗi chunk không quá số token cho phép
        và cố gắng giữ toàn vẹn câu. Sử dụng tokenizer của mô hình để tính toán token chính xác.
        """
        sentences = text.split('.')
        chunks = []
        current_chunk_sentences = []
        current_chunk_tokens = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if not sentence.endswith('.'):
                sentence += '.'
            
            sentence_tokens = len(self.tokenizer.encode(sentence, add_special_tokens=False))

            if sentence_tokens > self.max_token_length:
                print(f"Warning: A single sentence with {sentence_tokens} tokens exceeds max_token_length ({self.max_token_length}). Skipping.")
                continue

            if current_chunk_tokens + sentence_tokens <= self.max_token_length:
                current_chunk_sentences.append(sentence)
                current_chunk_tokens += sentence_tokens
            else:
                if current_chunk_sentences:
                    chunks.append(" ".join(current_chunk_sentences))
                current_chunk_sentences = [sentence]
                current_chunk_tokens = sentence_tokens

        if current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))

        return [chunk for chunk in chunks if chunk.strip()]


    def execute(self, requests):
        """
        Hàm này xử lý một batch các request.
        """
        all_original_texts = []
        per_request_chunks = [] 
        
        # Lặp qua tất cả các request trong batch
        for request in requests:
            # 1. Lấy dữ liệu text từ input của từng request
            input_tensor = pb_utils.get_input_tensor_by_name(request, "TEXT_INPUT")
            
            # Sửa đổi quan trọng ở đây: Truy cập phần tử [0][0] để lấy chuỗi byte
            # input_tensor.as_numpy() sẽ trả về mảng NumPy có shape (1, 1) cho mỗi request riêng lẻ
            # Ví dụ: array([[b'your text']], dtype=object)
            original_text = input_tensor.as_numpy()[0][0].decode('utf-8') # <--- Dòng đã sửa
            
            all_original_texts.append(original_text)
            
            # 2. Chia text lớn thành các chunks cho request hiện tại
            chunks_for_this_request = self._split_document_into_chunks(original_text)
            per_request_chunks.append(chunks_for_this_request)

        # 3. Gom tất cả các chunks từ tất cả các request vào một list lớn để embedding hiệu quả
        all_chunks_to_embed = [chunk for sublist in per_request_chunks for chunk in sublist]

        all_embeddings = {}
        if all_chunks_to_embed:
            # 4. **TỐI ƯU**: Encode tất cả các chunk từ TẤT CẢ request cùng một lúc
            all_embeddings = self.model.encode(
                all_chunks_to_embed, # Đưa cả list lớn vào
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )
        
        # Khởi tạo danh sách các phản hồi cho từng request trong batch
        responses = []
        
        # Index để theo dõi vị trí của embedding trong batch lớn
        embedding_idx_counter = 0

        # 5. Lặp lại từng request ban đầu để tạo response riêng cho nó
        for i, original_text in enumerate(all_original_texts):
            chunks_for_this_request = per_request_chunks[i]
            entities_for_this_request = []

            # Lặp qua các chunk của request hiện tại và lấy embedding tương ứng
            for chunk_j, chunk in enumerate(chunks_for_this_request):
                if not all_embeddings: # Xử lý trường hợp không có chunk nào được tạo
                    break

                # Lấy embedding từ batch lớn bằng cách sử dụng counter
                dense_embedding = all_embeddings['dense_vecs'][embedding_idx_counter].tolist()
                sparse_embedding_bge_m3 = all_embeddings['lexical_weights'][embedding_idx_counter]
                
                # Chuyển sparse vector sang định dạng Milvus
                sparse_vector_milvus_format = [
                    (int(idx), float(val)) for idx, val in sparse_embedding_bge_m3.items()
                ]
                
                # Tạo ID duy nhất cho chunk này
                unique_chunk_string_id = f"doc_hash_{hash(original_text)}_{chunk_j}"
                chunk_id = abs(hash(unique_chunk_string_id)) % (2**63 - 1)

                entities_for_this_request.append({
                    "id": chunk_id,
                    "text": chunk,
                    "dense_vector": dense_embedding,
                    "sparse_vector": sparse_vector_milvus_format
                })
                
                embedding_idx_counter += 1 # Tăng counter cho embedding tiếp theo

            # 6. Chuyển list các entities của request hiện tại thành một chuỗi JSON
            json_output_string = json.dumps(entities_for_this_request, ensure_ascii=False)
            
            # 7. Tạo output tensor cho request hiện tại
            output_tensor = pb_utils.Tensor(
                "JSON_OUTPUT",
                np.array([json_output_string], dtype=np.object_)
            )
            
            # 8. Gửi response cho request hiện tại
            inference_response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
            responses.append(inference_response)

        return responses

    def finalize(self):
        print("Finalizing BGE-M3 model.")
        self.model = None
        self.tokenizer = None
        torch.cuda.empty_cache()