import torch 
import torch.nn as nn
from torch.nn import functional as F

input_dataset = 'shakespeare_text.txt'

with open(input_dataset, 'r', encoding='utf-8') as f:
  text = f.read()

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200

torch.manual_seed(1337)

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(''.join(chars))
print(f'vocab_size: {vocab_size}')

stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)

#print(encode("hii there"))
#print((decode(encode("hii there"))))

data = torch.tensor(encode(text), dtype=torch.long)
#print(f'data.shape {data.shape}; data.dtype: {data.dtype}')
#print(f'data sample: {data[:1000]}')

n = int(0.9*len(data))

train_data = data[:n]
val_data = data[n:]


# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

xb, yb = get_batch('train')

for b in range(batch_size): #batch dimension
  for t in range(block_size):
    context = xb[b,:t+1]
    target = yb[b,t]
    print(f'when input is {context.tolist()} the target is: {target}')

class BigramLanguageModel(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.token_embedding_table=nn.Embedding(vocab_size, vocab_size)

  def forward(self, idx, targets=None):
    logits = self.token_embedding_table(idx)
    if targets is None:
      loss = None
    else:
      B, T, C = logits.shape
      logits = logits.view(B*T, C)
      targets = targets.view(B*T)
      loss = F.cross_entropy(logits, targets)

    return logits, loss

  def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
      #get the predictions
      logits, loss = self(idx)
      #focus only on last time step
      logits = logits[:,-1,:] #becomes [B, C]
      #apply softmax to get probabilities
      probs = F.softmax(logits, dim=-1) 
      #sample from the distribution
      idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
      #append sampled index to the running sequence 
      idx = torch.cat((idx, idx_next), dim=-1)
    return idx

model = BigramLanguageModel(vocab_size=vocab_size)
model = model.to(device)
logits, loss = model(xb, yb)
print(logits.shape)
print(loss)

context = torch.zeros((1, 1), dtype=torch.long, device=device)
text_gen = decode(model.generate(context, max_new_tokens=100)[0].tolist())
print(f'generation before training: {text_gen}')

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
text_gen = decode(model.generate(context, max_new_tokens=100)[0].tolist())
print(f'generation after training: {text_gen}')