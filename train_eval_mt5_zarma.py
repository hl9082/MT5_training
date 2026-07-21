"""

File: train_eval_mt5_zarma.py

Author : Huy Le (hl9082)

Description:

------------

Fine-tune google/mt5-small on French→Zarma with evaluation metrics:

- BLEU

- ChrF++

- COMET



Dataset: 27Group/InstructLR_Generate_Datasets (ZarmaInstruct-50k)

"""



# =========================

# Imports and Environment

# =========================

import os

import random

import json

import torch

import pandas as pd

import nltk



from torch.utils.data import Dataset

from datasets import load_dataset

from tqdm.auto import tqdm



from transformers import (

    AutoTokenizer,

    AutoModelForSeq2SeqLM,

    DataCollatorForSeq2Seq,

    Seq2SeqTrainer,

    Seq2SeqTrainingArguments,

)



# metrics from nltk

from nltk.translate.bleu_score import corpus_bleu

from nltk.translate.chrf_score import corpus_chrf



# Hugging Face login if dataset is gated

from huggingface_hub import login, HfApi

import getpass

# Secure HF token prompt

HF_TOKEN = getpass.getpass("Enter your Hugging Face token: ")

login(HF_TOKEN)


# Prevent TF-keras noise with Transformers

# os.environ["TRANSFORMERS_NO_TF"] = "1"

# os.environ["USE_TF"] = "0"



nltk.download("punkt")



# =========================

# Configuration

# =========================

SEED = 42

random.seed(SEED)

torch.manual_seed(SEED)



MODEL_NAME = "google/mt5-small"



# Hyperparameters

LEARNING_RATE = 2e-5    #slightly higher for instability

BATCH_SIZE = 4 # keep batch size small in case of instability

EPOCHS = 3   # keep small for dev; increase if needed



# Dataset sizes

TRAIN_SIZE = 15_000

EVAL_SIZE = 500

TEST_SIZE = 500



# Sequence lengths

MAX_SOURCE_LENGTH = 256

MAX_TARGET_LENGTH = 256



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



# =========================

# Load dataset and frame

# =========================

ds = load_dataset("27Group/InstructLR_Generate_Datasets", "ZarmaInstruct-50k", split="train", streaming=False)

print(ds)



df = pd.DataFrame(ds[: TRAIN_SIZE + EVAL_SIZE + TEST_SIZE])



# =========================

# Column mapping

# =========================

src_col, ref_col = "instr_fr", "resp_lrl"



# Validate schema

missing = [c for c in (src_col, ref_col) if c not in df.columns]

if missing:

    raise ValueError(f"Missing expected column(s): {missing}. Available: {list(df.columns)}")



df[src_col] = df[src_col].astype(str)

df[ref_col] = df[ref_col].astype(str)



# =========================

# Split into train / eval / test

# =========================

train_df = df.iloc[:TRAIN_SIZE]

intrain_eval_df = df.iloc[TRAIN_SIZE : TRAIN_SIZE + EVAL_SIZE]

final_eval_df  = df.iloc[TRAIN_SIZE + EVAL_SIZE : TRAIN_SIZE + EVAL_SIZE + TEST_SIZE]



# =========================

# Dataset wrapper

# =========================

class TranslationDataset(Dataset):

    """Wraps a DataFrame into a PyTorch Dataset for seq2seq training."""

    def __init__(self, df, tokenizer, src_col, tgt_col, max_src_len, max_tgt_len):

        self.df = df.reset_index(drop=True)

        self.tokenizer = tokenizer

        self.src_col = src_col

        self.tgt_col = tgt_col

        self.max_src_len = max_src_len

        self.max_tgt_len = max_tgt_len



    def __len__(self):

        return len(self.df)



    def __getitem__(self, idx):

        src = str(self.df.loc[idx, self.src_col])

        tgt = str(self.df.loc[idx, self.tgt_col])

        model_inputs = self.tokenizer(src, max_length=self.max_src_len, truncation=True)

        labels = self.tokenizer(text_target=tgt, max_length=self.max_tgt_len, truncation=True)

        model_inputs["labels"] = labels["input_ids"]

        return model_inputs



# =========================

# Tokenizer and model

# =========================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)



data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)



# =========================

# Build datasets

# =========================

train_dataset = TranslationDataset(train_df, tokenizer, src_col, ref_col, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH)

intrain_eval_dataset = TranslationDataset(intrain_eval_df, tokenizer, src_col, ref_col, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH)

final_eval_dataset   = TranslationDataset(final_eval_df, tokenizer, src_col, ref_col, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH)



# =========================

# Training arguments and trainer

# =========================

training_args = Seq2SeqTrainingArguments(

    output_dir="./mt5_fr_zar_ft",

    per_device_train_batch_size=BATCH_SIZE,

    per_device_eval_batch_size=BATCH_SIZE,

    num_train_epochs=EPOCHS,

    learning_rate=LEARNING_RATE,

    save_strategy="no",

    predict_with_generate=True,

    generation_max_length=MAX_TARGET_LENGTH,
    
    warmup_steps=500, 

    logging_steps=100,

    report_to=["none"],

   # fp16=torch.cuda.is_available(),
    fp16=False, #disable mixed prediction
    bf16=False, # unless we have ampere GPU
    max_grad_norm=1.0, # gradient clipping

    dataloader_pin_memory=False,  # avoid warning if CPU only

)



trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=intrain_eval_dataset,

    processing_class=tokenizer,   # future-proof

    data_collator=data_collator,

)



# =========================

# Train and evaluate

# =========================

print("\n=== Training on 15,000 and evaluating on next 500 ===")

trainer.train()



print("\n=== Final Evaluation on last 500 samples ===")

final_results = trainer.evaluate(final_eval_dataset)

print("Final evaluation metrics:\n", final_results)



# =========================

# Generation and metrics

# =========================

def generate_predictions(dataset, tokenizer, model, batch_size=16, max_len=256):

    """Generate translations for a dataset and return predictions and references."""

    preds, refs, srcs = [], [], []

    model.eval()

    for i in tqdm(range(0, len(dataset), batch_size), desc="Generating"):

        batch = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]

        src_ids = [tokenizer.decode(x["input_ids"], skip_special_tokens=True) for x in batch]

        ref_ids = [tokenizer.decode(x["labels"], skip_special_tokens=True) for x in batch]

        enc = tokenizer(src_ids, return_tensors="pt", padding=True, truncation=True).to(DEVICE)

        with torch.no_grad():

            outs = model.generate(**enc, max_length=max_len, num_beams=1, do_sample=False)

        dec = tokenizer.batch_decode(outs, skip_special_tokens=True)

        preds.extend(dec)

        refs.extend(ref_ids)

        srcs.extend(src_ids)

    return srcs, preds, refs



def compute_bleu_chrf(refs, preds):

    """Compute BLEU and ChrF++ scores."""

    bleu = corpus_bleu([[r.split()] for r in refs], [p.split() for p in preds]) * 100

    chrf = corpus_chrf(refs, preds) * 100

    return bleu, chrf




def compute_comet(srcs, preds, refs):



    """Compute COMET score using google/mt5-small."""



    try:



        from comet import download_model, load_from_checkpoint



        # Download model (requires huggingface-cli login if gated)



        model_path = download_model("Unbabel/wmt22-comet-da")



        model = load_from_checkpoint(model_path).to("cuda" if torch.cuda.is_available() else "cpu")



        model.eval()


        # Prepare inputs



        data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(srcs, preds, refs)]


        # Run prediction

        output = model.predict(data, batch_size=32, gpus=1 if torch.cuda.is_available() else 0)


        # Handle return type



        if isinstance(output, dict):



            if "system_score" in output:



                return output["system_score"] * 100



            elif "scores" in output:



                return sum(output["scores"]) / len(output["scores"]) * 100



        elif hasattr(output, "system_score"):



            return output.system_score * 100


        return None



    except Exception as e:



        print("COMET error:", e)



        return None






# =========================

# Compute scores on final 500 and save

# =========================

srcs, preds, refs = generate_predictions(final_eval_dataset, tokenizer, model)

bleu, chrf = compute_bleu_chrf(refs, preds)

comet_score = compute_comet(srcs, preds, refs)

# =========================

# Push to Hugging Face Hub

# =========================

# Make sure you are logged in with `huggingface-cli login`

# Ask user for repo owner + repo name
hf_username = input("Enter your Hugging Face username or organization: ").strip()
hf_repo_name = input("Enter the name of the model repository: ").strip()

repo_name = f"{hf_username}/{hf_repo_name}"


results = {

    "Zarma": {

        "ChrF++": round(chrf, 4),

        "Comet": round(comet_score, 4) if comet_score is not None else None,

        "BLEU": round(bleu, 4),

    }

}

if comet_score is None:

    results["Zarma"]["Comet_error"] = "COMET scoring unavailable or failed."



with open("mt5_zarma_scores.json", "w", encoding="utf-8") as f:

    json.dump(results, f, indent=2, ensure_ascii=False)



print("Saved mt5_zarma_scores.json")

print(json.dumps(results, indent=2, ensure_ascii=False))

# Push model + tokenizer

print(f"\nPushing model to Hugging Face Hub at: {repo_name}")
trainer.push_to_hub(repo_name)

# Push results JSON
api = HfApi()
api.upload_file(
    path_or_fileobj="mt5_zarma_scores.json",
    path_in_repo="mt5_zarma_scores.json",
    repo_id=repo_name,
    repo_type="model",
    create_pr=True  # create a pull request
)
