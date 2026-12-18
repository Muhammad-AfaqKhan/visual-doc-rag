# Step 5 of the three-system eval - Qwen2.5-VL reader, extracted from Block 4
# Same model, 4-bit load, processor limits, page labels and message layout.
# Differences from Block 4 (all disclosed in the step plan):
#   - do_sample=False made explicit (Block 4 left sampling unset)
#   - the prompt comes from prompt.txt instead of an inline f-string
#   - pages arrive as PNG images loaded with PIL, not rendered from PDFs
#   - no answer storage here; run_reader.py persists each row

import hashlib
from pathlib import Path

from PIL import Image

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.txt"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_NEW_TOKENS = 300


def prompt_sha256():
    # hash of the prompt file bytes - the same for every row
    return hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest()


def load_model():
    from transformers import (AutoProcessor, BitsAndBytesConfig,
                              Qwen2_5_VLForConditionalGeneration)

    bnb = BitsAndBytesConfig(load_in_4bit=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28
    )
    return model, processor


def load_page(image_path):
    # pages arrive as rendered PNGs; Block 4 rendered them from PDFs instead
    return Image.open(image_path).convert("RGB")


def answer_question(model, processor, question, pages):
    # pages: list of (file, page, image_path), already in rank order
    from qwen_vl_utils import process_vision_info

    # rstrip the file's trailing newline: Block 4's prompt had none
    prompt = PROMPT_FILE.read_text().rstrip("\n").format(question=question)
    labels = [f"{f} page {p}" for f, p, _ in pages]
    content = []
    for (f, p, path), label in zip(pages, labels):
        content.append({"type": "text", "text": f"Page image - {label}:"})
        content.append({"type": "image", "image": load_page(path)})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
