# utils_upgraded.py

import json
import jsonlines
from datasets import load_dataset
from transformers import PreTrainedTokenizer
import logging
import traceback


# Thiết lập logging để thông báo lỗi một cách sạch sẽ
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_structured_data(input_file: str, output_file: str):
    """
    Đọc dữ liệu từ tệp nguồn, cấu trúc lại và lưu vào tệp mới theo phương pháp streaming.
    Cách này hiệu quả về bộ nhớ, phù hợp cho các tệp dữ liệu lớn.

    Args:
        input_file (str): Đường dẫn đến tệp JSONL đầu vào.
        output_file (str): Đường dẫn để lưu tệp JSONL đầu ra.
    """
    logging.info(f"Bắt đầu tạo dữ liệu có cấu trúc từ '{input_file}'...")
    
    # Mở cả hai tệp cùng lúc để đọc và ghi theo dòng
    try:
        with jsonlines.open(input_file) as reader, jsonlines.open(output_file, mode='w') as writer:
            count = 0
            for item in reader:
                try:
                    # Trích xuất dữ liệu từ item
                    instruction = item["instruction"]
                    context = item["input"]
                    output = item["output"]

                    # Ghép thành 1 chuỗi hướng dẫn rõ ràng
                    input_text = (
                        f"Hãy sinh một câu hỏi trắc nghiệm dưới dạng JSON hợp lệ.\n\n"
                        f"Chỉ dẫn: {instruction}\n"
                        f"Đoạn văn: {context}"
                    )
                    
                    # Chuyển output sang dạng chuỗi JSON
                    target_text = json.dumps(output, ensure_ascii=False)

                    # Ghi trực tiếp vào tệp đầu ra
                    writer.write({
                        "input_text": input_text,
                        "target_text": target_text
                    })
                    count += 1
                except KeyError as e:
                    logging.warning(f"Bỏ qua một dòng do thiếu key: {e} trong item: {item}")
                except Exception as e:
                    logging.error(f"Gặp lỗi không xác định ở một dòng: {e}")

        logging.info(f"✅ Đã xử lý {count} dòng và lưu dữ liệu có cấu trúc vào '{output_file}'")
    
    except FileNotFoundError:
        logging.error(f"Lỗi: Không tìm thấy tệp đầu vào '{input_file}'")

def get_tokenized_dataset(
    file_path: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512
):
    """
    Tải và tokenize toàn bộ dữ liệu, tương thích Windows, không recursion.
    """
    logging.info("Bắt đầu tải dữ liệu từ tệp...")
    dataset = load_dataset("json", data_files=file_path, split="train")

    def preprocess_function(examples):
        inputs = examples["input_text"]
        targets = examples["target_text"]

        model_inputs = tokenizer(
            inputs,
            max_length=max_length,
            padding="max_length",
            truncation=True
        )

        # Tokenize riêng phần target (text_target trên một số tokenizer gây lỗi)
        labels = tokenizer(
            targets,
            max_length=max_length,
            padding="max_length",
            truncation=True
        )["input_ids"]

        model_inputs["labels"] = labels
        return model_inputs

    logging.info(f"🔄 Đang tokenize dữ liệu với max_length = {max_length}...")

    # ⚠️ Không dùng num_proc trên Windows để tránh recursion
    tokenized_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=1
    )

    logging.info("✅ Tokenize hoàn tất!")
    return tokenized_dataset
