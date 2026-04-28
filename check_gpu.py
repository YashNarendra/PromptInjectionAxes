import torch
print("torch:", torch.__version__, "cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    i = torch.cuda.current_device()
    print("device name:", torch.cuda.get_device_name(i))
    free, total = torch.cuda.mem_get_info(i)
    print(f"free / total memory: {free/1024**3:.2f} GiB / {total/1024**3:.2f} GiB")
