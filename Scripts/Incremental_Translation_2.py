import pandas as pd
from datasets import load_dataset
from comet import download_model, load_from_checkpoint
from sacrebleu.metrics import CHRF, BLEU
from vllm import LLM, SamplingParams
import gc
import os
import torch
from huggingface_hub import login
from transformers import AutoTokenizer
from tqdm.auto import tqdm

# ---------------------------------------------------------
# 0. CONFIGURATION & SETUP
# ---------------------------------------------------------
login(token="")

model_name = "unsloth/Llama-3.2-3B-Instruct"
comet_model_name = "Unbabel/wmt22-comet-da"

# Initialize CPU-based metrics here
chrf = CHRF(word_order=2)
bleu = BLEU(effective_order=True) # effective_order is better for sentence-level

# ================= 1. PREPARE DATA =================
# Load your dataset
try:
    d = load_dataset('json', data_files='./bucket_data.json')
    buckets = ['0-10',  '10-30', '30-50', '50_plus']
    selected_bucket = buckets[3] # Changing this requires running the script again

    source_sentences = d['train'][selected_bucket]['src'][0]
    references = d['train'][selected_bucket]['ref'][0]
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Creating dummy data for demonstration...")
    source_sentences = ["I am going to the market", "Hello world"]
    references = ["Main bazaar ja raha hoon", "Namaste duniya"]

data = [(i,j) for i,j in zip(source_sentences, references)]

def prepare_incremental_batch(data_pairs, model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    all_prompts = []
    metadata = [] 

    print(f"Preparing prompts for {len(data_pairs)} sentences...")

    for idx, (full_src, full_ref) in enumerate(data_pairs):
        words = full_src.split()
        
        # Create incremental steps
        for i in range(1, len(words) + 1):
            partial_src = " ".join(words[:i])
            
            messages = [
                {"role": "system", "content": "You are a helpful translator. Translate the given English text to Hindi. Output only the Hindi translation."},
                {"role": "user", "content": f"Translate following English sentence to Hindi: '{partial_src}'"}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            all_prompts.append(prompt)
            
            metadata.append({
                "sent_id": idx,
                "input_len": i,
                "partial_src": partial_src,
                "full_ref": full_ref
            })
            
    return all_prompts, metadata

# ================= 2. BATCH INFERENCE (vLLM) =================

# Prepare prompts
prompts, meta_data = prepare_incremental_batch(data, model_name)

print(f"Running inference on {len(prompts)} segments using vLLM...")

# Initialize vLLM
num_gpus = torch.cuda.device_count()
llm = LLM(model=model_name,
          dtype="auto",
          tensor_parallel_size=num_gpus,
          max_model_len=1024,
          trust_remote_code=True,
          enforce_eager=True,
          gpu_memory_utilization=0.85 # Leave some room just in case
          )

sampling_params = SamplingParams(
    temperature=0.0, 
    max_tokens=256, # Short translations usually don't need 2048
    stop_token_ids=[llm.get_tokenizer().eos_token_id]
)

# GENERATE
outputs = llm.generate(prompts, sampling_params)

# Extract text immediately
generated_texts = [output.outputs[0].text.strip() for output in outputs]

# ================= 3. MEMORY CLEANUP =================
# CRITICAL: We must kill vLLM to free GPU memory for COMET
print("\nCleaning up vLLM to free memory for COMET...")
del llm
gc.collect()
with torch.no_grad():
    torch.cuda.empty_cache()
torch.cuda.synchronize()
print("Memory cleared.")

# ================= 4. SCORING (BLEU, CHRF, COMET) =================

print(f"\nLoading COMET model ({comet_model_name})...")
try:
    comet_path = download_model(comet_model_name)
    comet_model = load_from_checkpoint(comet_path)
    comet_available = True
except Exception as e:
    print(f"Failed to load COMET: {e}")
    comet_available = False

results = []
comet_input_data = []

print("Calculating scores...")

for i, gen_text in enumerate(tqdm(generated_texts, desc="Scoring")):
    meta = meta_data[i]
    
    # 1. CHRF++
    chrf_score = chrf.sentence_score(gen_text, [meta['full_ref']]).score
    
    # 2. BLEU
    bleu_score = bleu.sentence_score(gen_text, [meta['full_ref']]).score
    
    # Prepare entry
    entry = {
        "Input Length": meta['input_len'],
        "Partial Input": meta['partial_src'],
        "Generated Hindi": gen_text,
        "Reference Hindi": meta['full_ref'],
        "ChrF Score": chrf_score,
        "BLEU Score": bleu_score,
        "COMET Score": 0.0 # Placeholder
    }
    results.append(entry)
    
    # Prepare data for COMET batch processing
    if comet_available:
        comet_input_data.append({
            "src": meta['partial_src'],
            "mt": gen_text,
            "ref": meta['full_ref']
        })

# 3. COMET (Batch Process)
if comet_available and comet_input_data:
    print("Running COMET prediction...")
    # Adjust batch_size based on remaining VRAM (32 or 64 is usually safe for inference)
    comet_scores = comet_model.predict(comet_input_data, batch_size=32, gpus=1).scores
    
    # Assign scores back to results
    for idx, score in enumerate(comet_scores):
        results[idx]["COMET Score"] = score

# ================= 5. AGGREGATION & SAVING =================

df = pd.DataFrame(results)

print("\n" + "="*50)
print("AVERAGE SCORES BY INPUT LENGTH")
print("="*50)

# Group by 'Input Length' and calculate means
metrics_to_avg = ["ChrF Score", "BLEU Score", "COMET Score"]
grouped_scores = df.groupby("Input Length")[metrics_to_avg].mean()

print(grouped_scores)

# Save
filename = f"incremental_results_full_{selected_bucket if 'selected_bucket' in locals() else 'demo'}.csv"
df.to_csv(filename, index=False)
print(f"\nDetailed results saved to '{filename}'")
