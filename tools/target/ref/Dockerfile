# Reference executor for the Qwen4 checkpoint: the vLLM image the service runs, with a
# newer Transformers in front of the installed one. torch and triton stay as the image
# ships them. The service's own image and container are not touched.
FROM vllm/vllm-openai:qwen4

ARG TRANSFORMERS_SPEC=transformers==5.27.1
ARG KERNELS_SPEC=kernels==0.19.1

# --no-deps keeps pip from placing second copies of torch, numpy or huggingface_hub in
# front of the image's own.
RUN pip install --no-cache-dir --no-deps --target /ref/site "${TRANSFORMERS_SPEC}" "${KERNELS_SPEC}"

ENV PYTHONPATH=/ref/site \
    PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
CMD ["bash"]
