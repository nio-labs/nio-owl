#!/usr/bin/env python3
"""Complete Owl XS (135M) on Kaggle T4:
1. Retrain owl-xs-135m.folio-novel (r=32, alpha=64 LoRA) with repetition-filtered
   WritingPrompts + label smoothing + SmolLM2-360M-Instruct fp16 distillation.
2. Benchmark Owl XS (135M) on TriviaQA (200 val zero-shot + passage-grounded).
"""

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

OUT_DIR = Path("/kaggle/working/owl_xs_out")
NOVEL_DIR = OUT_DIR / "owl-xs-135m.folio-novel"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NOVEL_DIR.mkdir(parents=True, exist_ok=True)

BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
TEACHER_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
SYS_NOVEL = "You are Owl (Novel Folio), created by Nio Labs. Write vivid, emotionally grounded fiction strictly in English, consistent with any provided Story Bible."

MAX_LEN = 512
BATCH_SIZE = 4
GRAD_ACCUM = 4
MAX_STEPS = 500
LR = 1e-4


def rep_rate_4gram(text: str) -> float:
    words = text.lower().split()
    if len(words) < 8:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - (len(set(grams)) / max(1, len(grams)))


class PromptDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            l = len(ids)
            input_ids[i, :l] = ids
            labels[i, :l] = lbl
            attn_mask[i, :l] = 1
        return input_ids, labels, attn_mask
    return collate


def encode_pair(tokenizer, prompt_txt, story_txt):
    msgs = [
        {"role": "system", "content": SYS_NOVEL},
        {"role": "user", "content": f"Write a vivid scene for this prompt:\n{prompt_txt}"},
        {"role": "assistant", "content": story_txt},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")["input_ids"][0]
    labels = ids.clone()
    marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    id_list = ids.tolist()
    m_len = len(marker)
    for idx in range(len(id_list) - m_len + 1):
        if id_list[idx : idx + m_len] == marker:
            labels[: idx + m_len] = -100
            break
    return ids, labels


@torch.no_grad()
def eval_novel(model, tokenizer, val_loader, val_prompts, device):
    model.eval()
    total_loss, total_tok = 0.0, 0
    for input_ids, labels, attn_mask in val_loader:
        input_ids, labels, attn_mask = input_ids.to(device), labels.to(device), attn_mask.to(device)
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        shift_l = logits[:, :-1, :].contiguous()
        shift_y = labels[:, 1:].contiguous()
        loss = F.cross_entropy(shift_l.view(-1, shift_l.size(-1)), shift_y.view(-1), ignore_index=-100, reduction="sum")
        total_loss += loss.item()
        total_tok += (shift_y != -100).sum().item()
    ppl = math.exp(min(20.0, total_loss / max(1, total_tok)))

    reps = []
    for p in val_prompts[:25]:
        msgs = [{"role": "system", "content": SYS_NOVEL}, {"role": "user", "content": f"Write a vivid scene for this prompt:\n{p}"}]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(txt, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        gen = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        reps.append(rep_rate_4gram(gen))
    model.train()
    return ppl, sum(reps) / max(1, len(reps)) * 100.0


def train_novel_folio(tokenizer, device):
    print("Loading WritingPrompts for folio-novel...")
    ds = load_dataset("euclaise/writingprompts", split="train[:8000]")
    clean_pairs = []
    for row in ds:
        p = re.sub(r"^\[\s*WP\s*\]\s*", "", row.get("prompt", "")).strip()
        s = row.get("story", "").strip()
        if len(p) < 15 or len(s) < 350 or len(s) > 2200:
            continue
        if rep_rate_4gram(s[:1200]) > 0.05:
            continue
        clean_pairs.append((p, s))
        if len(clean_pairs) >= 4200:
            break

    val_pairs = clean_pairs[:200]
    train_pairs = clean_pairs[200:4200]
    train_samples = [encode_pair(tokenizer, p, s) for p, s in train_pairs]
    val_samples = [encode_pair(tokenizer, p, s) for p, s in val_pairs]
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(PromptDataset(train_samples), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(PromptDataset(val_samples), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    base = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(device)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["down_proj", "gate_proj", "o_proj", "q_proj", "up_proj", "k_proj", "v_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, torch_dtype=torch.float16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=50, num_training_steps=MAX_STEPS)

    step, accum = 0, 0
    model.train()
    opt.zero_grad()
    t0 = time.time()
    while step < MAX_STEPS:
        for input_ids, labels, attn_mask in train_loader:
            input_ids, labels, attn_mask = input_ids.to(device), labels.to(device), attn_mask.to(device)
            with torch.no_grad():
                t_logits = teacher(input_ids=input_ids, attention_mask=attn_mask).logits
            s_logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            shift_s = s_logits[:, :-1, :].contiguous()
            shift_t = t_logits[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            mask = shift_y != -100
            s_flat = shift_s[mask]
            t_flat = shift_t[mask]
            y_flat = shift_y[mask]
            del s_logits, t_logits, shift_s, shift_t, shift_y

            ce = F.cross_entropy(s_flat, y_flat, label_smoothing=0.05)
            n_tok = s_flat.size(0)
            kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            for st in range(0, n_tok, 512):
                en = min(st + 512, n_tok)
                kl_sum = kl_sum + F.kl_div(
                    F.log_softmax(s_flat[st:en] / 2.0, dim=-1),
                    F.log_softmax(t_flat[st:en].float() / 2.0, dim=-1),
                    reduction="sum",
                    log_target=True,
                )
            kl = (kl_sum / max(1, n_tok)) * 4.0
            loss = (0.5 * ce + 0.5 * kl) / GRAD_ACCUM
            loss.backward()
            accum += 1
            if accum == GRAD_ACCUM:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                accum = 0
                if step % 100 == 0 or step == MAX_STEPS:
                    print(f"[folio-novel] step {step}/{MAX_STEPS} | elapsed={time.time()-t0:.1f}s")
                if step >= MAX_STEPS:
                    break

    ppl, rep_pct = eval_novel(model, tokenizer, val_loader, [p for p, _ in val_pairs], device)
    print(f"[folio-novel] Final Val PPL={ppl:.3f}, Greedy 4-gram Rep={rep_pct:.1f}%")
    model.save_pretrained(NOVEL_DIR)
    del model, base, teacher
    torch.cuda.empty_cache()
    return {"val_ppl": round(ppl, 3), "greedy_rep_pct": round(rep_pct, 1)}


@torch.no_grad()
def eval_triviaqa(tokenizer, device):
    print("Benchmarking Owl XS (135M) on TriviaQA...")
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float16).to(device)
    model.eval()
    ds = load_dataset("mandarjoshi/trivia_qa", "rc", split="validation[:200]")

    zs_ok, zs_tot = 0, 0
    ctx_ok, ctx_tot = 0, 0
    for row in ds:
        q = row["question"]
        aliases = [a.lower().strip() for a in row["answer"]["aliases"] if a.strip()]
        # Zero-shot
        msgs = [{"role": "user", "content": f"Answer concisely in a few words: {q}"}]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(txt, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        ans = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).lower()
        if any(a in ans for a in aliases):
            zs_ok += 1
        zs_tot += 1

        # Passage-grounded if search context available
        ctxs = row.get("search_results", {}).get("search_context", [])
        if ctxs and ctx_tot < 158:
            passage = ctxs[0][:1200]
            msgs_c = [{"role": "user", "content": f"Passage:\n{passage}\n\nQuestion: {q}\nAnswer concisely:"}]
            txt_c = tokenizer.apply_chat_template(msgs_c, tokenize=False, add_generation_prompt=True)
            inp_c = tokenizer(txt_c, truncation=True, max_length=512, return_tensors="pt").to(device)
            out_c = model.generate(**inp_c, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            ans_c = tokenizer.decode(out_c[0][inp_c["input_ids"].shape[1]:], skip_special_tokens=True).lower()
            if any(a in ans_c for a in aliases):
                ctx_ok += 1
            ctx_tot += 1

    res = {
        "triviaqa_zeroshot": f"{zs_ok}/{zs_tot} ({100*zs_ok/max(1,zs_tot):.2f}%)",
        "triviaqa_grounded": f"{ctx_ok}/{ctx_tot} ({100*ctx_ok/max(1,ctx_tot):.2f}%)",
    }
    print("TriviaQA results:", res)
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    novel_res = train_novel_folio(tokenizer, device)
    tqa_res = eval_triviaqa(tokenizer, device)
    report = {"folio_novel": novel_res, "triviaqa": tqa_res}
    (OUT_DIR / "owl_xs_report.json").write_text(json.dumps(report, indent=2))
    print("OWL XS COMPLETE:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
