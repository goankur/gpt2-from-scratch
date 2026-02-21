from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import tiktoken
import numpy as np
import time
import inspect
import os 
from hellaswag import render_example, iterate_examples

"""
Lecture NOTES: 
There are 4 models in GPT2 series. 
124M  | 12 layers (transformer blocks) | 768 channels (a.k.a embedding dimension)
345M  | 24 layers (transformer blocks) | 1024 channels (a.k.a embedding dimension) 
762M  | 36 layers (transformer blocks) | 1280 channels (a.k.a embeddings dimension)
1542M | 48 layers (transformer blocks) | 1600 channels (a.k.a embeddings dimension)

- GPT-3 paper is lot more clear about training hyperparamaters.
- Not a huge departure in the architecture from GPT-2 to GPT-3
- GPT-2 has maximum sequence length (T dimension) of 1024
- GPT-2 is decoder only architecture and there is no cross attention.
- Two main differences from Attention is all you need
    1. All the layer norms are BEFORE attention
    2. One additional layer norm is added right before the classifier.
- Attention is communication operation. 
    - Its a Pooling function, weighted aggregation, it's a reduce operation.
- Clean residual pathways are desirable from an optimization perspective
- GELU is just like RELU without exactly flat tail near zero <- This is important
- At initialization all tokens in vocabulary should have ~ (1/vocab_size) probability
    - Why? so that the model is not confidently wrong at initialization

- Tensor core is just an instruction in the A100 architecture. Does a 4x4 matrix multiply

### EFFICIENCY 
Tested on GPU: NVIDIA-SMI 1xA100-SXM4-40GB 

1. Max out the 'Batch-size' that fits on your GPU memory. B = 16; T = 1024
   - Per-Batch | Time Taken: 1040.61ms | 15744.62 tok/sec

2. Use Lower precision for training: TF-32 | BFloat16 
    - TF32 only available  on A100 and newer GPUs
    - TF32 | 1-sign bit | 8-exponent bits | 10-mantissa bits (vs 23 in FP32); Last 13-bits get truncated
    - BFloat16 | 1-sign bit | 8-exponent bits | 7-mantissa bits (vs 23 in FP32); Last 16-bits get truncated
    - Internal to Tensor Core on A100 GPU
    - Per-Batch | Time Taken: 381.44ms | 42953.38 tok/sec (3X improvement)
    - Switching to TF32, we see 3X gains (less than 8X promised by A100 documentation) 
    - Mat-Mul still requires Float32 being shipped across the memory subsystem

3. Use PyTorch autocast to bfloat16 which changes precision to bfloat16 for matmul
    -  Time Taken: 334.40ms | 48995.85 tok/sec

Heavy weapons in PyTorch aresenal now :-)

4. Torch.compile(): NOTE: Had to run pip3.10 to install numpy version 1.21.5
    - Does Kernel fusion - Perform multiple elementwise operations on data chunks in GPU memory 
    instead of launching separate GPU kernels that do a lot of roundtrips to and from memory
    - Time Taken: 201.33ms | 81378.08 tok/sec 

5. Use FlashAttention - Fewer reads and writes to the HBM memory
    - Never materializes the N x N attention matrix
    - Never gets read or written to HBM
    - Based on online normalizer calculation for softmax
    - Be aware of memory hierarchy
    - Time Taken: 155.77ms | 105177.77 tok/sec

6. Next optimization is power of 2
    - Scan your code look for numbers not power of 2
    - Increase vocab size from 50257 -> 50304 (power of 2)
    - Time Taken: 122.38ms | 133880.15 tok/sec 

More Algorithic changes to fllow after the above optimizations.
Roughly speaking GPT-2 and GPT-3 architectures are very similar.
Changes are 
1. Context length expanded from 1024 -> 2048 
2. Hyperparameters of optimization changed
3. Bigger embedding dimension - 12288

#### Algorithmic optimizations
- Apply weight decay of 0.1 to the embeddings and paramaters that participate in matrix multiplication
- Adaptive learning rate, new bias values per GPT-3 paper
- Micro-batches stepping up to the target batch size of 0.5M

#### Distributed Data Parallel - Distributed training

## On remote GPU box
1. pip3.10 install tiktoken
2. pip3.10 install transformers
3. python hellaswag.py
4. Setup 
    - fs/shakespeare/train_shakespeare.txt
    - fs/shakespeare/val_shakespeare.txt
5. Downgrade numpy
    - pip3.10 install 'numpy<1.22.0'
6. pip3.10 install datasets
"""
#------------------------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # query, key, value projections for all heads but in a batch
        self.c_attn = nn.Linear(config.n_embd, config.n_embd * 3) # Q, K, V matrics concatenated columns-wise
        # output projection going back to residual pathway
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        # Copy of number of attention heads and embedding dimensions
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        # not really a bias, more of a mask, but following openAI/HF naming though
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))
        
    def forward(self, x):
        B, T, C = x.size() # (Batch-size, Sequence-length, embedding dimensionality)
        # (B, T, C) @ (C, C*3)
        # (B, T, C) @ (1, C, C*3) # PyTorch Broadcast rules
        # (B, T, C) @ (B, C, C*3) # PyTorch broadcast rules; (C, C*3) matrix is copied B times
        # (B, T, C) @ (B, C, C*3) -> (B, T, C*3) for Q,K,V 
        qkv = self.c_attn(x) # (B, T, C*3)
        Q, K, V = qkv.split(self.n_embd, dim = 2)
        head_size =  C // self.n_head
         # Convert number of heads into a 'batch' dimension
         # Except for the last 2-dimensions, all other dimensions are treated as batches
         # and PyTorch applies all the operations in parallel to those batches
        Q = Q.view(B, T, self.n_head, head_size).transpose(1, 2) # (B, n_head, T, head_size)
        K = K.view(B, T, self.n_head, head_size).transpose(1, 2) # (B, n_head, T, head_size)
        V = V.view(B, T, self.n_head, head_size).transpose(1, 2) # (B, n_head, T, head_size)
        
        # Attention (materilizes large (T, T) matrix for all the queries and keys)
        # att = (Q @ K.transpose(-2, -1)) * (1.0 / math.sqrt(head_size)) # (B, n_head, T, T)
        # att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        # att = F.softmax(att, dim=-1) #  (B, n_head, T, T)
        # out = att @ V #  # (B, n_head, T, T) @ (B, n_head, T, head_size) -> (B, n_head, T, head_size)
        
        # Optimization 5: Use flash attention, uses online softmax trick besides others
        # Refer to FlashAttention paper for details
        out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        # Reassemble all output heads side-by-side
        out = out.transpose(1, 2) # (B, T, n_head, head_size)
        # contiguous() performs the concatenation operation
        out = out.contiguous().view(B, T, C)
        # output projection
        out = self.c_proj(out)
        return out

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Fully connected layer
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd) 
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    """ Every single block contributes to the residual stream """
    def __init__(self, config):
        super().__init__()
        # Clean residual pathways are desirable from an optimization perspective
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x)) # communicate
        x = x + self.mlp(self.ln_2(x))  # Think individually
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024 # (T) Context length or time dimension
    vocab_size: int = 50257 # Number of tokens in vocabulary: 50,000 BPE merges + 256 bytes tokens + 1 <|endoftokens|>
    n_layer: int = 12 # Number of layers (Transformer blocks)
    n_head: int = 12  # Number of attention heads per transformer block
    n_embd: int = 768 # Dimensions in a token embedding

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        # allows indexing into sub-module using string keys
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd), # token embeddings
            wpe = nn.Embedding(config.block_size, config.n_embd), # positional embeddings
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]), # Transformer Blocks
            ln_f = nn.LayerNorm(config.n_embd) # Final layer norm
        ))
        # Final classifier
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight sharing scheme
        self.transformer.wte.weight = self.lm_head.weight
        # Iterate through all the sub-modules and apply the _init_weights function
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            # Fight the growth of variance in residual stream by scaling weight initialization by 2/sqrt(n_layers).  
            # The 2 because every layer of transformer has two components (attention, mlp) that contribute to the residual pathway
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5 
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
 
    def forward(self, idx, targets=None):
        # idx is of shape (B, T)
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is {self.config.block_size}"
        # forward the token and position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.transformer.wpe(pos) # (T, n_embd)
        tok_emb = self.transformer.wte(idx) # (B, T, n_embd)
        x = tok_emb + pos_emb # (B, T, n_embd)
        # Forward the blocks of transformer
        for block in self.transformer.h:
            x = block(x)
        # Forward through final layer norm
        x = self.transformer.ln_f(x) # (B, T, n_embd)
        logits = self.lm_head(x) # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
        
    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("Loading weights from pre-trained GPT: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':           dict(n_layer=12, n_head=12, n_embd=768),   # 124M  params
            'gpt2-medium':    dict(n_layer=24, n_head=16, n_embd=1024),  # 350M  params
            'gpt2-large':     dict(n_layer=36, n_head=20, n_embd=1280),  # 774M  params
            'gpt2-xl':        dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M params
        }[model_type]

        config_args['vocab_size'] = 50257 # always 50257 for GPT-2 model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT-2 model checkpoints

        # create from scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict() # Load model state dictionary
        sd_keys = sd.keys()
        # Discard the mask / buffer
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] 

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # Copy while ensuring all the parameters are aligned and match in names and shape
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] 
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')]
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, device):
        """ Weight decay is a regularization technique typically applied to reduce the contribution
            of any single weight to the gradient. It is applied to weights that participate in
            matrix multiplication and embeddings.
            Parameters that we don't want to weight decay are 1-dimensional tensors 
            like layernorms, scales & biases.
        """

        # Start with all candidate parameters that require gradient
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        # Create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        decay_params = [p for pn, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for pn, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_no_decay_params = sum(p.numel() for p in nodecay_params)
        print(f"Num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"Num non-decayed parameter tensors: {len(nodecay_params)}, with {num_no_decay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device

        # Kernel fusion for AdamW update
        print(f'Using Fused AdamW: {use_fused}')
        optimizer = torch.optim.AdamW(optim_groups, 
                                      lr=learning_rate, 
                                      betas=(0.9, 0.95), 
                                      eps=1e-8, 
                                      fused=use_fused)
        return optimizer

#-----------------------------------------------------------------------------------------------------------

def load_tokens(filename, data_root):
    if data_root in "shakespeare":
        print(f'Loading tokens from local files: {filename}')
        return load_tokens_local(filename)
    else:
        print(f'Loading tokens from: {filename}')
        npt = np.load(filename)
        npt = npt.astype(np.int32) # added after video
        ptt = torch.tensor(npt, dtype=torch.long)
        return ptt

def load_tokens_local(filename):
    with open(filename) as f:
        text = f.read()
    enc = tiktoken.get_encoding('gpt2')
    tokens = enc.encode(text)
    tokens = torch.tensor(tokens, dtype=torch.long)
    return tokens

class DataLoaderLite:
    def __init__(self, B, T, data_root, process_rank=0, num_processes=1, split=None):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.data_root = data_root
        
        assert data_root in {"edu_fineweb10B", "shakespeare"} 
        assert split in {'train', 'val'}

        # Get the shard filenames for edu_fineweb10B data if runing on remote GPU
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shards found for split {split}"
        if master_process:
            print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        # state, init at shard zero
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard], self.data_root)
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B*T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        # advance the position in the tensor
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, reset
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):  
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard], self.data_root)
            self.current_position = self.process_rank * B * T
        return x, y
# -----------------------------------------------------------------------------
# helper function for HellaSwag eval
# takes tokens, mask, and logits, returns the index of the completion with the lowest loss

def get_most_likely_row(tokens, mask, logits):
    # evaluate the autoregressive loss at all positions
    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    # now get the average loss just for the completion region (where mask == 1), in each row
    shift_mask = (mask[..., 1:]).contiguous() # we must shift mask, so we start at the last prompt token
    masked_shift_losses = shift_losses * shift_mask
    # sum and divide by the number of 1s in the mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    # now we have a loss for each of the 4 completions
    # the one with the lowest loss should be the most likely
    pred_norm = avg_loss.argmin().item()
    return pred_norm

# -----------------------------------------------------------------------------
# simple launch:
# python train_gpt2.py
# DDP launch for e.g. 8 GPUs:
# torchrun --standalone --nproc_per_node=8 train_gpt2.py
     
#-----------------------------------------------------------------------------------------------------------

from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import os

# set up DDP (Distributed Data Parallel)
# torchrun command ssets the env variable RANK, LOCAL_RANK and WORLD_SIZE
ddp = int(os.environ.get('RANK', -1)) != -1 # Is this a DDP run
if ddp:
    # Use the DDP ATM demands CUDA, we set the device appropriately according to rank
    assert torch.cuda.is_available(), "We need CUDA"
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK']) # Each process will have different DDP rank
    ddp_local_rank = int(os.environ['LOCAL_RANK']) # Rank of a GPU on a single node (0-7 in our run)
    ddp_world_size = int(os.environ['WORLD_SIZE']) # Total number of processes running, 8 for 8XA100 GPU
    device = f'cuda:{ddp_local_rank}' # : indicate which GPU to use if there are more than 1 GPUs
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will be logging, checkpointing in addition to computation work
else:
    # Vanilla, non-DDP run
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    # attempt to autodetect the device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"Using device: {device}")

# added after video, pytorch can be serious about it's device vs. device_type distinction
device_type = "cuda" if device.startswith("cuda") else "cpu"

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

enc = tiktoken.get_encoding("gpt2")

#data_root="shakespeare"
data_root="edu_fineweb10B"
B = 16 if device_type == "cuda" else 1 # Micro batch size; No gradient accumulation with B = 64
T = 1024 # Sequence length
total_batch_size = 524288  if device_type == "cuda" else (B * T) # 2 ** 19 ~ (0.5M)

assert total_batch_size % (B * T * ddp_world_size) == 0, "Make sure total batch size is divisible by B * T * ddp_world_size"
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)

if master_process:
    print(f"Total desired batch size: {total_batch_size}")
    print(f"=> Calculated gradient accumulation steps: {grad_accum_steps}")

# Optimization 1: Max out batch size that fits on GPU memory
train_loader = DataLoaderLite(B=B, T=T, data_root=data_root, process_rank=ddp_rank, num_processes=ddp_world_size, split="train")
val_loader = DataLoaderLite(B=B, T=T, data_root=data_root, process_rank=ddp_rank, num_processes=ddp_world_size, split="val")

# Optimization 2: Lower precision (TF32) for matmul on GPUs
if device_type == "cuda": # Default is highest - FP32
    torch.set_float32_matmul_precision('high')

# Optimization 6: Power of two for vocabulary size as this will dominate matrix multiplication
model = GPT(GPTConfig(vocab_size=50304))
model.to(device) 
use_compile = False # torch.compile interferes with HellaSwag eval and Generation. TODO fix


# Optimization 4: Torch.compile() does Kernel Fusion
if device_type == "cuda" and use_compile:
    print("Using Torch.compile() to optimize the model")
    model = torch.compile(model)

if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

raw_model = model.module if ddp else model # Always contains the "raw" unwrapped model
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 715 # ~ (375M / 524288) according to GPT-3 paper
max_steps = 19073 # ~ 1 epoch = (10B tokens in fineweb-edu dataset / 524288 batch size) 
def get_lr(step):
    # 1/ Linear warmup for warmup_iters steps
    if step < warmup_steps:
        return max_lr * (step+1) / warmup_steps
    # 2/ If step > max_steps, return min learning rate 
    if step > max_steps:
        return min_lr
    
    # 3/ Use cosine decay down to min learning rate
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    # coeff starts at 1 and goes to 0
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) 
    return min_lr + coeff * (max_lr - min_lr)

# Optimize!
# Tune learning rate parameters to mirror ones used in GPT-3 training
# optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device=device)

# create the log directory we will write checkpoints to and log to
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"log.txt")
with open(log_file, "w") as f: # open for writing to clear the file
    pass

for step in range(max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    # once in a while evaluate our validation loss
    if step % 250 == 0 or last_step:
        model.eval()
        val_loader.reset()
        with torch.no_grad():
            val_loss_accum = 0.0
            val_loss_steps = 20
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(x, y)
                loss = loss / val_loss_steps
                val_loss_accum += loss.detach()
        if ddp:
            dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
        if master_process:
            print(f"validation loss: {val_loss_accum.item():.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} val {val_loss_accum.item():.4f}\n")
            if step > 0 and (step % 5000 == 0 or last_step):
                # optionally write model checkpoints
                checkpoint_path = os.path.join(log_dir, f"model_{step:05d}.pt")
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'config': raw_model.config,
                    'step': step,
                    'val_loss': val_loss_accum.item()
                }
                # you might also want to add optimizer.state_dict() and
                # rng seeds etc., if you wanted to more exactly resume training
                torch.save(checkpoint, checkpoint_path)
    
    # once in a while evaluate hellaswag
    if (step % 250 == 0 or last_step) and (not use_compile):
        num_correct_norm = 0
        num_total = 0
        for i, example in enumerate(iterate_examples("val")):
            # only process examples where i % ddp_world_size == ddp_rank
            if i % ddp_world_size != ddp_rank:
                continue
            # render the example into tokens and labels
            _, tokens, mask, label = render_example(example)
            tokens = tokens.to(device)
            mask = mask.to(device)
            # get the logits
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(tokens)
                pred_norm = get_most_likely_row(tokens, mask, logits)
            num_total += 1
            num_correct_norm += int(pred_norm == label)
        # reduce the stats across all processes
        if ddp:
            num_total = torch.tensor(num_total, dtype=torch.long, device=device)
            num_correct_norm = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
            dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_correct_norm, op=dist.ReduceOp.SUM)
            num_total = num_total.item()
            num_correct_norm = num_correct_norm.item()
        acc_norm = num_correct_norm / num_total
        if master_process:
            print(f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} hella {acc_norm:.4f}\n")

    # once in a while generate from the model (except step 0, which is noise)
    if ((step > 0 and step % 250 == 0) or last_step) and (not use_compile):
        model.eval()
        num_return_sequences = 4
        max_length = 32
        tokens = enc.encode("Hello, I'm a language model,")
        tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
        xgen = tokens.to(device)
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42 + ddp_rank)
        while xgen.size(1) < max_length:
            # forward the model to get the logits
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(xgen) # (B, T, vocab_size)
                # take the logits at the last position
                logits = logits[:, -1, :] # (B, vocab_size)
                # get the probabilities
                probs = F.softmax(logits, dim=-1)
                # do top-k sampling of 50 (huggingface pipeline default)
                # topk_probs here becomes (5, 50), topk_indices is (5, 50)
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                # select a token from the top-k probabilities
                # note: multinomial does not demand the input to sum to 1
                ix = torch.multinomial(topk_probs, 1, generator=sample_rng) # (B, 1)
                # gather the corresponding indices
                xcol = torch.gather(topk_indices, -1, ix) # (B, 1)
                # append to the sequence
                xgen = torch.cat((xgen, xcol), dim=1)
        # print the generated text
        for i in range(num_return_sequences):
            tokens = xgen[i, :max_length].tolist()
            decoded = enc.decode(tokens)
            print(f"rank {ddp_rank} sample {i}: {decoded}") 

    # do one step of the optimization
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        if ddp:  # Enable gradient synchronization across all GPUs on the last step
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
        # Optimization 3: BFloat16 precision for mat-mul, only possible in Ampere
        if device_type == "cuda":
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, loss = model(x, y)
        else:
            logits, loss = model(x, y)   
        # we have to scale the loss to account for gradient accumulation,
        # because the gradients just add on each successive backward().
        # addition of gradients corresponds to a SUM in the objective, but
        # instead of a SUM we want MEAN. Scale the loss here so it comes out right
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        loss.backward() # accumulate the gradients
    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG) 
    # Calculate the global norm of the paramaters; every single gradient on all paramaters
    # is squared and added up and take sqrt. This is norm of parameter vector
    # Why use it ? Avoid model shock due to unusually high loss from a particular batch
    # Its basically a hack on top of bigger issues ut people do it anyways
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # Determine the learning rate for this iterattion
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    optimizer.step() # Update the paramaters and decrease the loss
    if device_type == "cuda":
        torch.cuda.synchronize() # Wait for  GPU to finish work
    elif device_type == "mps":
        torch.mps.synchronize()
    else:
        torch.cpu.synchronize()
    t1 = time.time()
    dt = (t1 - t0) # time difference in seconds
    tokens_processed = (train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size)
    tokens_per_sec =  tokens_processed / dt
    if master_process:
        print(f"step {step} |  loss: {loss_accum.item():.6f} | lr: {lr:.4e} | norm: {norm:.4f} | Time Taken: {dt*1000:.2f}ms | {tokens_per_sec:.2f} tok/sec")
        with open(log_file, "a") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")
if ddp:
    destroy_process_group()


# Script end - Does distributed data parallel training on a single machine
#-----------------------------------------------------------------------------------------------------------------------------
"""
num_return_sequences = 5
max_length = 30

#model = GPT.from_pretrained('gpt2')
print("Didn't crash yay!")
model.eval()

# prefix tokens
enc = tiktoken.get_encoding('gpt2')
tokens = enc.encode("Hello! I'm a language model,")
tokens = torch.tensor(tokens, dtype=torch.long) # (8,)
tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1) # (5, 8)
x = tokens.to(device) 

# Generate! right now x is (B=5, T=8) 
torch.manual_seed(42)
# torch.cuda.manual_seed(42) <-- Re-enable for inference on GPU
while x.size(1) < max_length:
    # forward the model to get the logits
    with torch.no_grad():
        logits = model(x) # (B, T, vocab_size)
        # take logits at the last position
        logits = logits[:, -1, :] # (B, vocab_size)
        # get the probabilities
        probs = F.softmax(logits , dim=-1) # (B, vocab_size)
        # Do top-K sampling of 50 (huggingFace pipeline default)
        # topk_probs (B, 50) | topk_indices (B, 50)
        topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
        # select a token from top-k probabilities
        ix = torch.multinomial(topk_probs, 1) # (B, 1)
        # gather corresponding indices
        xcol = torch.gather(topk_indices, -1, ix) # (B, 1)
        # append to the sequence
        x = torch.cat((x, xcol), dim=1)

# print the generated text
for i in range(num_return_sequences):
    tokens = x[i, :max_length].tolist()
    decoded = enc.decode(tokens)
    print(">", decoded)
"""
