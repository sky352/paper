"""
Batched caption feature generation for BiMoRS.

Produces the same output format as gen_caption.py:
  <output_folder>/<class>/<image_name_stem>.pt  containing a (1, 768) tensor
  (BERT last_hidden_state mean over tokens).

Improvements over the original script:
  - device is cuda:0 (control the physical GPU via CUDA_VISIBLE_DEVICES)
  - BLIP2 runs in float16 for speed
  - images are processed in batches
  - resumable: existing non-empty .pt files are skipped
"""

import os
import argparse

import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BertTokenizer, BertModel
from torchvision import transforms
from PIL import Image

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

BLIP2_ID = "/data3/qianxiyu/models/blip2-flan-t5-xl"
BERT_ID = "/data3/qianxiyu/models/bert-base-uncased"

processor = Blip2Processor.from_pretrained(BLIP2_ID)
blip2 = Blip2ForConditionalGeneration.from_pretrained(BLIP2_ID, torch_dtype=torch.float32).to(device)
bert_tokenizer = BertTokenizer.from_pretrained(BERT_ID)
bert = BertModel.from_pretrained(BERT_ID).to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


@torch.no_grad()
def generate_captions(images_pil):
    inputs = processor(images=images_pil, return_tensors="pt").to(device, torch.float32)
    output_ids = blip2.generate(**inputs, max_length=16, num_beams=4, early_stopping=True)
    return processor.batch_decode(output_ids, skip_special_tokens=True)


@torch.no_grad()
def encode_captions(captions):
    inputs = bert_tokenizer(captions, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
    outputs = bert(**inputs)
    mask = inputs["attention_mask"].unsqueeze(-1).to(outputs.last_hidden_state.dtype)
    return (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)  # (B, 768)


def process_class(class_input_path, class_output_path, batch_size):
    if not os.path.isdir(class_input_path):
        return 0, 0

    os.makedirs(class_output_path, exist_ok=True)
    todo = []
    for img_name in sorted(os.listdir(class_input_path)):
        if not img_name.lower().endswith(".jpg"):
            continue
        out_path = os.path.join(class_output_path, img_name[:-4] + ".pt")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            continue
        todo.append((os.path.join(class_input_path, img_name), out_path))

    n_done = 0
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        images_pil = [Image.open(p).convert("RGB") for p, _ in chunk]
        resized = [transform(im) for im in images_pil]
        images_pil = [transforms.ToPILImage()((im-im.min())/(im.max()-im.min()).clamp_min(1e-8)) for im in resized]
        captions = generate_captions(images_pil)
        feats = encode_captions(captions)
        for (img_path, out_path), feat in zip(chunk, feats):
            torch.save(feat.unsqueeze(0).cpu(), out_path)  # (1, 768)
            n_done += 1
        print(f"[{os.path.basename(class_output_path)}] {i + len(chunk)}/{len(todo)} done", flush=True)

    return n_done, len(todo)


def main():
    parser = argparse.ArgumentParser(description="Batched caption feature generation")
    parser.add_argument("input_folder", type=str)
    parser.add_argument("output_folder", type=str)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    total_done, total_all = 0, 0
    for class_name in sorted(os.listdir(args.input_folder)):
        cd, ca = process_class(
            os.path.join(args.input_folder, class_name),
            os.path.join(args.output_folder, class_name),
            args.batch_size,
        )
        total_done += cd
        total_all += ca

    print(f"FINISHED: {total_done} newly generated, {total_all} were pending in total")


if __name__ == "__main__":
    main()
