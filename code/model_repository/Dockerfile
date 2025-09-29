FROM nvcr.io/nvidia/tritonserver:24.01-py3

RUN pip install --no-cache-dir \
    numpy \
    FlagEmbedding \
    transformers \
    torch \
    bitsandbytes \
    langchain-community \
    langchain 

# Đã bỏ dòng COPY models/ /models để tránh xung đột với volumes

# Start Triton server when container launches
CMD ["tritonserver", "--model-repository=/models"]