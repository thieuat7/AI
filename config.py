# config.py
import torch
import random

# Mô hình
MODEL_NAME = "vinai/bartpho-syllable"

# Đường dẫn
DATA_FILE = "data.jsonl"
STRUCTURED_DATA_FILE = "structured_data.jsonl"
OUTPUT_DIR = "./qg_bartpho_model"
FINAL_MODEL_DIR = "./qg_bartpho_model_final"

# Huấn luyện
LEARNING_RATE = 1e-5
TRAIN_BATCH_SIZE = 4
NUM_TRAIN_EPOCHS = 5
WEIGHT_DECAY = 0.01
SAVE_TOTAL_LIMIT = 3
GRADIENT_ACCUMULATION_STEPS = 2

# # Thiết bị

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # Precision
# # RTX 3050 không hỗ trợ BF16 → tắt BF16, bật FP16 nếu GPU
# USE_FP16 = True      # bật FP16
# BF16 = False         # tắt BF16

# # Ngẫu nhiên
# SEED = 42
# torch.manual_seed(SEED)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed_all(SEED)

# print(f"✅ Using device: {DEVICE}")
# if DEVICE.type == "cuda":
#     print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
#     print(f"🔢 Số lượng GPU: {torch.cuda.device_count()}")
#     print(f"📍 GPU hiện tại: {torch.cuda.current_device()}")
