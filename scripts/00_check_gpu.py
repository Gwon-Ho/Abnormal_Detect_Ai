import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")

    # 간단한 텐서 연산으로 실제 동작 확인
    x = torch.rand(1000, 1000, device="cuda")
    y = torch.rand(1000, 1000, device="cuda")
    z = x @ y
    torch.cuda.synchronize()
    print(f"GPU matmul test OK, result shape: {tuple(z.shape)}")
else:
    print("GPU를 사용할 수 없습니다. CUDA 드라이버 및 conda 환경을 확인하세요.")
