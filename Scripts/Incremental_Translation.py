import pandas as pd
from datasets import load_dataset, load_from_disk
from comet import download_model, load_from_checkpoint
from sacrebleu.metrics import CHRF
from tqdm.auto import tqdm
from vllm import LLM, SamplingParams
import gc
import os
import sys
import torch
from huggingface_hub import login
from pathlib import Path
from transformers import AutoTokenizer

login(token="")

src_lang = "eng"
full_src_lang = "English"
full_tgt_lang = "Hindi"

chrf = CHRF(word_order=2)

# ================= 1. PREPARE DATA =================
# Replace this with your actual 31 sentences and their reference translations
# Format: (English Source, Hindi Reference)


d = load_dataset('json', data_files='./bucket_data.json')

buckets = ['0-10',  '10-30', '30-50', '50_plus']
selected_bucket = buckets[0]

source_sentences = d['train'][selected_bucket]['src'][0]
references = d['train'][selected_bucket]['ref'][0]

data = [(i,j) for i,j in zip(source_sentences, references)]

def prepare_incremental_batch(data_pairs, model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    all_prompts = []
    metadata = [] # To keep track of which prompt belongs to what length

    print(f"Preparing prompts for {len(data_pairs)} sentences...")

    for idx, (full_src, full_ref) in enumerate(data_pairs):
        words = full_src.split()
        
        # Create incremental steps for this specific sentence
        for i in range(1, len(words) + 1):
            partial_src = " ".join(words[:i])
            
            # Construct the prompt
            messages = [
                {"role": "system", "content": "You are a helpful translator. Translate the given English text to Hindi. Output only the Hindi translation."},
                {"role": "user", "content": f"Translate following English sentence to Hindi: '{partial_src}'"}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            all_prompts.append(prompt)
            
            # Store metadata for grouping later
            metadata.append({
                "sent_id": idx,
                "input_len": i,             # This is the "1-word", "2-word" key
                "partial_src": partial_src,
                "full_ref": full_ref        # We compare against the full reference
            })
            
    return all_prompts, metadata

# ================= 2. BATCH INFERENCE =================
# Initialize vLLM
model_name = "unsloth/Llama-3.2-3B-Instruct"
max_model_len = 1024
num_gpus = torch.cuda.device_count()

llm = LLM(model=model_name,
              dtype="auto",
              tensor_parallel_size=num_gpus,
              max_model_len=max_model_len,
              trust_remote_code=True,
              enforce_eager=True
              # download_dir=cache_dir,
              )

sampling_params = SamplingParams(
                                temperature=0.0,  # Greedy decoding
                                max_tokens=2048,
                                stop_token_ids=[llm.get_tokenizer().eos_token_id],
                                )

prompts, meta_data = prepare_incremental_batch(data, model_name)

# Run Inference (One giant batch)
print(f"Running inference on {len(prompts)} partial segments...")
outputs = llm.generate(prompts, sampling_params)

# ================= 3. PROCESS & SCORE =================
results = []

for i, output in enumerate(outputs):
    generated_text = output.outputs[0].text.strip()
    
    # Retrieve metadata for this specific prediction
    meta = meta_data[i]
    
    # Calculate individual score (Optional, but good for debugging)
    # Note: Comparing partial output to FULL reference is standard 
    # to check "how much of the final meaning is captured so far"
    score = chrf.sentence_score(generated_text, [meta['full_ref']]).score
    
    results.append({
        "Input Length": meta['input_len'],
        "Partial Input": meta['partial_src'],
        "Generated Hindi": generated_text,
        "Reference Hindi": meta['full_ref'],
        "ChrF Score": score
    })

# Convert to Pandas DataFrame for easy analysis
df = pd.DataFrame(results)

# ================= 4. AGGREGATE SCORES BY LENGTH =================
print("\n" + "="*50)
print("AVERAGE SCORES BY INPUT LENGTH")
print("="*50)

# Group by 'Input Length' and calculate mean score
grouped_scores = df.groupby("Input Length")["ChrF Score"].mean()

print(grouped_scores)

# Optional: Save detailed report
df.to_csv(f"incremental_translation_results_{selected_bucket}.csv", index=False)
print("\nDetailed results saved to 'incremental_translation_results.csv'")