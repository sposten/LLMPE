# The "Pro Enough" Guide to Building LLMs

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! If you're a student or a young engineer, you've used large language models every day for a while now. You've asked them to explain a stack trace, draft an email, or write a regex you didn't want to write. And at some point you probably wondered: *how does this thing actually work, and could I build one?*

Short answer: yes. Not a frontier model (that takes a data center, a nine-figure budget and a few hundred specialists), but a real, working language model that learns from text, generates new text, and is built from exactly the same parts as the big ones. The core ideas behind every LLM you've heard of fit in a few hundred lines of Python. The rest is scale, data and a lot of careful engineering, and you can understand all of that too.

That's what **Pro Enough** means here. You don't need a PhD or a stack of papers. You need to understand the pieces well enough to build a small model from scratch, fine-tune a real open-weight model, run it on your own laptop, and read an ML paper or a training log without panicking. Once you're pro enough, the rest is practice.

The guide has five parts. **Part 1** covers why LLMs exist, a quick history, your setup, and the small amount of math you actually need. **Part 2** builds the mental models: PyTorch, tokenizers, embeddings and the transformer, one piece at a time. **Part 3** is the hands-on project: you'll build a tiny GPT on public-domain Shakespeare, then fine-tune a small open-weight model with LoRA, quantize it and chat with it locally. **Part 4** zooms out to how the big labs do it: data, scaling laws, compute and evaluation. **Part 5** covers post-training, inference, model variants, responsible release, and a troubleshooting playbook for when your loss curve does something weird. Appendices give you a cheat sheet, a glossary and a reading list.

*Last updated: December 2026. This field moves faster than almost any other: model names, library APIs, benchmark leaders and hardware change every few months, so double-check versions and anything that sounds like "the current best".*

---

## Part 1: The Foundations

### 1. Why Build an LLM? (And What One Actually Is)

#### The One-Sentence Definition
A **large language model (LLM)** is a neural network trained to predict the next piece of text given everything before it. That's it. Feed it "The capital of France is" and it produces a probability for every possible next token: " Paris" gets a big number, " banana" a tiny one. Pick a token, append it, repeat. Do that a few hundred times and you get an essay, a function or a poem.

The surprising part, and the reason this whole field exploded, is how much a model has to learn to get *good* at that one task. To predict the next word in a physics textbook, it helps to know physics. To predict the next line of a Python file, it helps to know Python. To predict what a helpful assistant says next, it helps to model what the user wants. Next-token prediction turns out to be a sneaky way of teaching a model nearly everything that's written down.

#### Why Build One Yourself?
You will almost certainly never train a frontier model from scratch. So why bother?

- **You'll use them better.** Once you know what a token is, why context windows have limits, what temperature does and why models make things up, you stop treating the model as magic and start treating it as an engineering component with known failure modes.
- **Fine-tuning is a real job skill.** Teams adapt open-weight models to their own data all the time: a support bot that knows your product, a classifier that speaks your domain's jargon, a code model that follows your house style. That's LoRA and a single GPU, not a data center.
- **Running models locally is everywhere.** Privacy, cost and offline use push people to run quantized models on laptops and edge devices. Knowing what "Q4_K_M" means and why a 7B model fits in 5 GB is practical knowledge.
- **It's genuinely fun.** Watching a model go from random gibberish to vaguely Shakespearean dialogue in twenty minutes on your own laptop is one of the best "oh, *that's* how it works" moments in computing.

#### What You'll Build in This Guide
By the end of Part 3 you'll have:

1. A **byte-level BPE tokenizer** trained on the complete works of Shakespeare.
2. A **~12-million-parameter GPT** you wrote yourself (RMSNorm, rotary position embeddings, causal attention, the lot), trained on a laptop or a single GPU.
3. A **LoRA fine-tune** of a small open-weight instruction model on your own examples.
4. That fine-tuned model **merged, converted to GGUF, quantized to 4 bits** and running in llama.cpp and Ollama.

Think of it like learning to cook. You won't run a restaurant chain after this guide, but you'll know how to make the dish from raw ingredients, how to adapt someone else's recipe, and why the restaurant does what it does.

> [!NOTE]
> **"Open source" vs. "open weight."** Most downloadable models are *open weight*: you get the trained parameters, often under a license with conditions, but not the training data or the full recipe. A few projects (AI2's OLMo and Hugging Face's SmolLM family, for example) also publish their data and training code. Section 38 covers what licenses mean for you.

---

### 2. The 90-Second History: From N-grams to Open Weights

Every idea in a modern LLM has a backstory, and knowing it makes the pieces feel less arbitrary.

```mermaid
flowchart LR
    A["1990s-2000s: n-gram models"] --> B["2013: word2vec embeddings"]
    B --> C["2014-2016: RNN/LSTM + attention"]
    C --> D["2017: Attention Is All You Need"]
    D --> E["2018-2020: GPT, BERT, GPT-3"]
    E --> F["2020-2022: scaling laws"]
    F --> G["Nov 2022: ChatGPT"]
    G --> H["2023+: open-weight models"]
    H --> I["2024+: reasoning models"]
```

1. **N-gram models (decades of them):** Count how often word sequences appear. If "peanut butter and" is usually followed by "jelly," predict "jelly." Simple, fast and surprisingly useful (your old phone keyboard ran on ideas like this), but it can't generalize: it has no idea "almond butter and" should behave similarly, and the tables explode as the window grows.
2. **2013, word2vec:** Researchers at Google trained small networks that turned each word into a vector of a few hundred numbers, where similar words land near each other. The famous party trick: `king - man + woman` lands close to `queen`. Words became *geometry*, and that idea (embeddings) lives inside every LLM today.
3. **RNNs and LSTMs (1990s idea, 2010s boom):** Recurrent networks read text one token at a time, carrying a "memory" vector along. LSTMs (from 1997) fixed some of the memory problems, and by the mid-2010s they powered machine translation. Their weaknesses: they're sequential (hard to parallelize on GPUs) and they forget things from far back. In 2014–2015, **attention** was bolted on so a translation model could "look back" at the relevant source words.
4. **2017, "Attention Is All You Need":** A Google team threw out the recurrence entirely and built the **transformer**: attention layers plus simple feed-forward layers, all processing every position in parallel. It trained faster and worked better. Nearly every model in this guide is a descendant.
5. **2018–2020, GPT and BERT:** OpenAI's **GPT** (2018) showed that pretraining a transformer to predict the next token on lots of books, then fine-tuning, beat task-specific models. Google's **BERT** (2018) used a fill-in-the-blank objective and dominated search and classification. **GPT-2** (2019) generated eerily fluent text; **GPT-3** (2020, 175 billion parameters) showed you could get new tasks done just by describing them in the prompt.
6. **2020–2022, the scaling era:** Papers from OpenAI (Kaplan et al., 2020) and DeepMind (the "Chinchilla" paper, 2022) showed that loss falls predictably as you add parameters, data and compute. That turned model building from art into (expensive) engineering: if you know the budget, you can forecast the result. Section 27 explains this.
7. **November 2022, ChatGPT:** The base model wasn't new. What was new was **post-training**: instruction tuning plus reinforcement learning from human feedback, wrapped in a chat interface. It became one of the fastest-growing consumer products ever and kicked off the current boom.
8. **2023 onward, open weights:** Meta's LLaMA (February 2023) leaked and then was followed by openly downloadable Llama 2 and Llama 3 releases. Mistral, Qwen, Gemma, DeepSeek, OLMo, Phi and many others followed. Suddenly anyone could download a strong model, fine-tune it and run it locally. Tools like llama.cpp, Ollama and LoRA made that practical on consumer hardware.
9. **2024 onward, reasoning models:** Models trained with reinforcement learning to "think" at length before answering (OpenAI's o1 in 2024, DeepSeek-R1 in January 2025 with openly published weights and methods) got much better at math and code. Section 34 covers how.

The punchline: the architecture has changed surprisingly little since 2017. What changed is data, scale, training tricks and post-training. That's good news for you, because the tiny model you build in Part 3 is a genuine member of the same family.

> **Try It Yourself (5 mins):** Build a two-line "n-gram model" and feel its limits. Save as `bigram.py` and run `python3 bigram.py`:
> ```python
> import random, collections
> text = "the cat sat on the mat . the dog sat on the log . the cat ate the fish ."
> words = text.split()
> nxt = collections.defaultdict(list)
> for a, b in zip(words, words[1:]):
>     nxt[a].append(b)
> w = "the"
> out = [w]
> for _ in range(12):
>     w = random.choice(nxt[w])
>     out.append(w)
> print(" ".join(out))
> ```
> Run it a few times. It produces locally plausible, globally meaningless text, because it only ever looks one word back. Hold that thought: attention is how a transformer looks back at *everything*.

---

### 3. Your Setup: Python, PyTorch and a Device Check

#### What Hardware You Need
Less than you'd think, for this guide:

| Machine | Tiny GPT (Part 3) | LoRA on a ~360M model | Notes |
| :--- | :--- | :--- | :--- |
| Apple Silicon Mac (M1 or later, 16 GB+) | Yes, tens of minutes | Yes, slowly but fine | PyTorch uses the `mps` (Metal) backend |
| PC/Linux with an NVIDIA GPU (8 GB+ VRAM) | Yes, a few minutes | Yes | The best-supported path; `cuda` backend |
| Laptop with no GPU | Yes, if you shrink the model | Painful | Use a free cloud notebook instead |
| Free cloud notebook (Google Colab, Kaggle) | Yes | Yes | Usually a T4-class GPU; sessions time out |

*(AMD GPUs work through PyTorch's ROCm builds on Linux, and Intel GPUs have their own backend. The code in this guide just asks PyTorch which device exists.)*

#### Install the Tools
We'll use **uv**, a fast Python package and project manager that has become the default choice for many Python developers. It creates a virtual environment for the project so nothing pollutes your system Python.

```bash
# macOS / Linux: install uv (Windows: see docs.astral.sh/uv)
curl -LsSf https://astral.sh/uv/install.sh | sh

mkdir tinygpt && cd tinygpt
uv venv --python 3.12          # creates .venv/ with Python 3.12
source .venv/bin/activate      # Windows: .venv\Scripts\activate
uv pip install torch numpy tokenizers
```

On Linux with an NVIDIA GPU, the default `torch` wheel from PyPI includes CUDA support. On **Windows with an NVIDIA GPU**, PyPI's default `torch` wheel is **CPU-only**—use the selector at **pytorch.org/get-started** to get the CUDA wheel index URL (for example, `uv pip install torch --index-url https://download.pytorch.org/whl/cu126`, then `uv pip install numpy tokenizers`), and do the same on Linux if you need a specific CUDA version. On a Mac, the default wheel includes Metal (`mps`) support.

*(Prefer plain `pip`? `python3 -m venv .venv && source .venv/bin/activate && pip install torch numpy tokenizers` does the same thing, just slower.)*

#### Check Your Device
Save this as `device_check.py`:

```python
import torch

if torch.cuda.is_available():
    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))
elif torch.backends.mps.is_available():
    device = "mps"
    print("Apple Silicon GPU (Metal) available")
else:
    device = "cpu"
    print("No GPU found; using CPU")

print("PyTorch", torch.__version__, "| device:", device)
x = torch.randn(2048, 2048, device=device)
y = x @ x                        # one big matrix multiply on that device
print("matmul OK, result shape:", tuple(y.shape))
```

```bash
python device_check.py
```
```text
Apple Silicon GPU (Metal) available
PyTorch 2.x.x | device: mps
matmul OK, result shape: (2048, 2048)
```

That three-way `cuda` / `mps` / `cpu` check appears in every script in this guide.

> [!TIP]
> **Use an editor that runs notebooks.** VS Code (or Cursor, or JupyterLab) with the Python extension lets you run code cell by cell, which is perfect for poking at tensors. For the training scripts, though, use plain `.py` files and a terminal: long runs survive editor restarts, and `tmux` keeps them alive over SSH (*The "Pro Enough" New User's Guide to Linux* covers `tmux`).

> **Try It Yourself (3 mins):** Time CPU against your accelerator. Add this to `device_check.py`, then compare the two numbers:
> ```python
> import time
> for d in ["cpu", device]:
>     a = torch.randn(4096, 4096, device=d)
>     t = time.time()
>     for _ in range(10):
>         b = a @ a
>     if d == "cuda": torch.cuda.synchronize()
>     if d == "mps": torch.mps.synchronize()
>     print(d, f"{time.time() - t:.2f}s")
> ```
> The `synchronize` calls matter: GPU work is asynchronous, so without them you'd time how fast Python *queued* the work, not how fast it ran.

---

### 4. The Minimum Math, Part 1: Vectors and Matrix Multiply

You don't need a math degree to build an LLM. You need about four ideas, and you need to feel them rather than memorize them. This section and the next two cover all of them.

#### Vectors: Lists of Numbers With Meaning
A **vector** is just a list of numbers: `[0.2, -1.3, 0.7]`. In an LLM, every token becomes a vector (often hundreds or thousands of numbers long). You can picture a 2-number vector as an arrow on a page and a 3-number vector as an arrow in a room. Beyond three, you can't picture it, but the math works exactly the same, and "nearby arrows mean similar things" still holds.

#### The Dot Product: "How Much Do These Agree?"
Multiply two vectors element by element and add up the results:

```text
a = [1, 2, 3]
b = [4, 0, -1]
a · b = 1*4 + 2*0 + 3*(-1) = 1
```

The dot product is big and positive when two vectors point the same way, near zero when they're unrelated (perpendicular), and negative when they point in opposite directions. **This single operation is the heart of attention:** a transformer decides which earlier words matter by taking dot products between vectors. Keep that in your pocket for Section 12.

#### Matrix Multiply: Many Dot Products at Once
A **matrix** is a grid of numbers: rows and columns. Multiplying a matrix by a vector does one dot product per row:

```text
W = [[1, 0, 2],      x = [1, 2, 3]
     [0, 1, -1]]

W @ x = [1*1 + 0*2 + 2*3,  0*1 + 1*2 + (-1)*3] = [7, -1]
```

So a `2 × 3` matrix turns a 3-number vector into a 2-number vector. That's what a neural network **layer** is: a learned matrix that transforms one vector into another. Stack a bunch of them, with some simple non-linear squishing in between, and you have a deep network.

The rule for shapes: `(m × n) @ (n × p) → (m × p)`. The inner numbers must match and they "cancel." Most bugs in ML code are shape bugs, so you'll read shapes constantly. A batch of 32 sequences, each 256 tokens long, each token a 384-number vector, is a **tensor** of shape `(32, 256, 384)`. In PyTorch:

```python
import torch
x = torch.randn(32, 256, 384)      # (batch, time, channels)
W = torch.randn(384, 1536)         # a layer that expands 384 -> 1536
y = x @ W                          # matmul broadcasts over batch and time
print(y.shape)                     # torch.Size([32, 256, 1536])
```

#### Why GPUs Matter
A matrix multiply is millions of independent multiply-adds. CPUs have a handful of fast cores; GPUs have thousands of simpler ones built to do exactly this in parallel. Training an LLM is, to a first approximation, *doing an enormous number of matrix multiplies*, which is why GPU supply shapes the whole industry.

> **Try It Yourself (3 mins):** Check the "dot product measures agreement" claim with real numbers:
> ```python
> import torch
> a = torch.tensor([1.0, 2.0, 3.0])
> print(a @ a)                                 # same direction: big
> print(a @ torch.tensor([3.0, 0.0, -1.0]))    # perpendicular: 0
> print(a @ -a)                                # opposite: big negative
> print(torch.nn.functional.cosine_similarity(a, 2 * a, dim=0))  # 1.0: same direction, any length
> ```

---

### 5. The Minimum Math, Part 2: Probability, Softmax and Cross-Entropy

#### Probability Distributions
A model's output at each step is a **probability distribution** over its vocabulary: a list of non-negative numbers, one per possible token, that add up to 1. "There's a 62% chance the next token is ' Paris', 3% ' Lyon', and tiny chances for everything else."

#### Softmax: Turning Scores Into Probabilities
The network's last layer doesn't produce probabilities directly. It produces raw scores called **logits**, which can be any real numbers: `[2.0, 1.0, -1.0]`. **Softmax** turns them into a distribution:

1. Exponentiate each score (`e^x`), which makes everything positive and exaggerates differences.
2. Divide each by the total so they sum to 1.

```python
import torch
logits = torch.tensor([2.0, 1.0, -1.0])
probs = torch.softmax(logits, dim=-1)
print(probs)            # tensor([0.7054, 0.2595, 0.0351])
print(probs.sum())      # tensor(1.)
```

Two things to notice. First, the order is preserved: the biggest logit gets the biggest probability. Second, softmax cares about *differences* between scores, not their absolute values: adding 100 to every logit gives the same probabilities. Dividing all the logits by a number before softmax (that number is the **temperature**) flattens or sharpens the distribution. You'll use that when sampling in Section 21.

#### Cross-Entropy: How Wrong Were We?
During training we know the correct next token. **Cross-entropy loss** asks: what probability did the model give the right answer? Then it takes the negative log of it:

```text
loss = -log(probability assigned to the correct token)
```

| Probability on the right answer | Loss |
| :--- | :--- |
| 1.0 (certain and correct) | 0.0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |
| 1 / 4096 (random guess over 4,096 tokens) | 8.32 |

That table is worth remembering. It means you can sanity-check a fresh model: an untrained model guessing uniformly over a vocabulary of size `V` should have a loss near `ln(V)`. For our 4,096-token tokenizer that's about 8.3. If your first training step prints 8.3-ish, your setup is probably right. If it prints 40, something is broken (Section 39).

The training loss you'll watch is just this number averaged over every token in a batch. Lower is better, and it can never go below zero.

#### Perplexity
**Perplexity** is `e^loss`. It's the same information in friendlier units: "the model is as confused as if it were choosing uniformly among N options." A loss of 2.3 is a perplexity of about 10. You'll see perplexity in papers and in the training script's output.

> **Try It Yourself (3 mins):** Confirm the table and the `ln(V)` rule with PyTorch's own cross-entropy:
> ```python
> import math, torch, torch.nn.functional as F
> V = 4096
> logits = torch.zeros(1, V)                   # all-equal scores = uniform guess
> target = torch.tensor([123])
> print(F.cross_entropy(logits, target).item(), math.log(V))   # both about 8.318
> logits[0, 123] = 10.0                        # now confident in the right answer
> print(F.cross_entropy(logits, target).item())                # much smaller
> ```

---

### 6. The Minimum Math, Part 3: Gradients and Backprop (the Intuition)

#### The Problem
Our model has millions of numbers (its **parameters** or **weights**). We have a loss that says how wrong it is. We want to nudge every parameter in the direction that makes the loss smaller. How do we know which direction that is for each of millions of knobs?

#### Gradients: "Which Way Is Downhill?"
Imagine standing on a foggy hillside, trying to reach the valley floor. You can't see the valley, but you can feel the slope under your feet. Take a small step downhill, feel again, repeat. That's **gradient descent**.

The **gradient** of the loss with respect to a parameter is the slope: "if I increase this parameter a tiny bit, how much does the loss change?" Positive gradient means increasing the parameter makes things worse, so decrease it. The update rule is almost embarrassingly simple:

```text
parameter = parameter - learning_rate * gradient
```

The **learning rate** is your step size. Too small and you'll take forever. Too large and you'll leap across the valley and land higher up the other side, or bounce right off the hill (that's where NaN losses come from).

#### Backpropagation: The Chain Rule, Automated
A neural network is a long chain of simple operations: multiply, add, softmax, log. Calculus gives us the **chain rule**: if A affects B and B affects C, then how A affects C is (how A affects B) times (how B affects C). **Backpropagation** applies that rule backward through the chain, from the loss to every parameter, reusing intermediate results so it's cheap: computing all the gradients costs roughly twice as much as computing the loss in the first place.

```mermaid
flowchart LR
    X["input x"] --> M["multiply by weight w"]
    M --> B["add bias b"]
    B --> L["loss"]
    L -. "gradient flows back" .-> B
    B -. "dL/db" .-> M
    M -. "dL/dw" .-> X
```

You'll never write backprop by hand. PyTorch's **autograd** records every operation you do on tensors that need gradients, then `loss.backward()` walks that record in reverse and fills in `.grad` for every parameter. Here's the whole idea on one parameter:

```python
import torch
w = torch.tensor(3.0, requires_grad=True)   # one "parameter"
x, target = torch.tensor(2.0), torch.tensor(10.0)

for step in range(5):
    pred = w * x                    # forward pass
    loss = (pred - target) ** 2     # squared error
    loss.backward()                 # backprop: fills w.grad
    with torch.no_grad():
        w -= 0.05 * w.grad          # gradient descent step
    w.grad.zero_()                  # reset for the next step
    print(f"step {step}: w={w.item():.3f} loss={loss.item():.3f}")
```
```text
step 0: w=3.800 loss=16.000
step 1: w=4.280 loss=5.760
step 2: w=4.568 loss=2.074
step 3: w=4.741 loss=0.746
step 4: w=4.844 loss=0.269
```

The right answer is `w = 5` (because `5 * 2 = 10`), and the loop walks toward it. Training an LLM is this exact loop with a few billion more parameters, a smarter optimizer, and a loss that's cross-entropy instead of squared error.

#### Two More Words You'll Hear

- **Stochastic gradient descent (SGD):** computing the gradient on a small random **batch** of data instead of the whole dataset. Noisier, but vastly cheaper, and the noise even helps.
- **Epoch:** one full pass over the training data. LLM pretraining often runs for about one epoch (or less) over enormous datasets; small projects like ours loop over the data many times, which brings its own problem (overfitting, Section 22).

> [!TIP]
> **If the math still feels slippery, that's fine.** The 3Blue1Brown YouTube series on neural networks animates gradient descent and backprop beautifully, and it's the best 90 minutes you can spend before Part 2 (Appendix C has more).

> **Try It Yourself (3 mins):** In the snippet above, change the learning rate from `0.05` to `0.3`, then to `0.01`. With `0.3` the loss explodes; with `0.01` it crawls. You've just experienced the most important hyperparameter in deep learning.

---

## Part 2: The Core Mental Models

Part 1 gave you the math. Part 2 turns it into machinery: first the PyTorch tools you'll use every day, then the transformer itself, one part at a time. By the end of Section 16 you'll have seen every component of the model you build in Part 3, each in isolation, small enough to poke at.

### 7. PyTorch in One Sitting: Tensors, Shapes and Autograd

**Why it matters:** PyTorch is the default framework for LLM research and most production training. JAX is the other serious option (popular at Google and with some research labs), but if you learn one, learn PyTorch. Nearly every open model, paper reproduction and fine-tuning library assumes it.

#### Tensors Are N-Dimensional Arrays With Superpowers
A **tensor** is NumPy's array plus two extras: it can live on a GPU, and it can track gradients. Everything in an LLM (weights, activations, token IDs, losses) is a tensor.

```python
import torch

t = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(t.shape, t.dtype)          # torch.Size([2, 3]) torch.int64

x = torch.randn(4, 8)            # random normal values, float32 by default
print(x.mean(), x.std())         # roughly 0 and 1

# Shape surgery you'll do constantly
y = x.view(2, 2, 8)              # same data, new shape (must be contiguous)
z = x.transpose(0, 1)            # swap two dims: (8, 4)
w = z.contiguous().view(-1)      # flatten; -1 means "figure it out"
print(y.shape, z.shape, w.shape)

# Broadcasting: smaller tensors stretch to match
bias = torch.ones(8)
print((x + bias).shape)          # (4, 8): bias added to every row

# Moving to an accelerator
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
x = x.to(device)
```

Three habits save hours:

1. **Print shapes.** When something breaks, `print(t.shape)` first, think second.
2. **Keep everything on one device.** "Expected all tensors to be on the same device" is the most common PyTorch error. Model and data must both be `.to(device)`.
3. **Know your dtypes.** Token IDs are integers (`int64`, called `long`); weights and activations are floats (`float32`, or `bfloat16` for speed, Section 29).

#### Modules: Bundles of Parameters
`torch.nn` gives you building blocks. An `nn.Linear(384, 1536)` is a learned weight matrix plus a bias, i.e. exactly the "layer" from Section 4. You build models by subclassing `nn.Module`:

```python
import torch.nn as nn

class TinyMLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

net = TinyMLP(8, 32, 2)
print(sum(p.numel() for p in net.parameters()))   # 8*32+32 + 32*2+2 = 354
print(net(torch.randn(5, 8)).shape)               # torch.Size([5, 2])
```

Any `nn.Module` you assign as an attribute is registered automatically, so `net.parameters()` finds every weight, `net.to(device)` moves them all, and `net.state_dict()` gives you a dictionary you can save to disk.

#### Autograd in Practice
You met autograd in Section 6. In real code you rarely touch `.grad` directly: an **optimizer** does the update. But a few rules matter:

- Gradients **accumulate**. Call `optimizer.zero_grad()` each step, or old gradients pile up. (Sometimes you want them to pile up on purpose: that's gradient accumulation, Section 29.)
- Wrap evaluation and generation in `with torch.no_grad():` (or decorate with `@torch.no_grad()`). It skips recording the graph, which saves memory and time.
- `model.train()` and `model.eval()` flip layers like dropout on and off. Forgetting `model.eval()` before sampling gives slightly random-er, worse output.

> **Try It Yourself (3 mins):** Find the shapes without running the code, then check:
> ```python
> import torch
> a = torch.randn(32, 256, 384)
> b = a.view(32, 256, 6, 64).transpose(1, 2)
> print(b.shape)           # your guess?
> print(b.is_contiguous()) # and this?
> ```
> (You just split 384 channels into 6 "heads" of 64. That's exactly what multi-head attention does in Section 13.)

---

### 8. Your First Training Loop: Optimizers and Learning-Rate Schedules

**Why it matters:** Every model you'll ever train, from a 1,000-parameter toy to a frontier LLM, uses the same five-line loop. Learn it once, recognize it everywhere.

#### The Loop
```text
for each step:
    1. get a batch of (inputs, targets)
    2. forward:   predictions = model(inputs); loss = loss_fn(predictions, targets)
    3. backward:  loss.backward()           -> gradients for every parameter
    4. update:    optimizer.step()          -> nudge parameters downhill
    5. reset:     optimizer.zero_grad()
```

#### Optimizers: Smarter Than Plain Gradient Descent
Plain SGD uses the same step size for every parameter. **Adam** keeps two running averages per parameter: the average gradient (**momentum**, so it keeps rolling in a consistent direction) and the average *squared* gradient (so parameters with noisy, large gradients take smaller steps). **AdamW** is Adam with **weight decay** done properly: every step it shrinks weights slightly toward zero, which discourages the model from relying on huge weights and helps generalization. AdamW is the default optimizer for training transformers, and it's what we'll use. (Newer optimizers such as Muon are getting attention in research and speedrun circles; AdamW is still the safe default.)

The cost: AdamW stores two extra numbers per parameter. That matters a lot when you do the memory math in Section 28.

#### Learning-Rate Schedules
Using one fixed learning rate for the whole run works poorly for transformers. The standard recipe:

1. **Warmup:** start near zero and ramp up linearly over the first few hundred (or thousand) steps. Early on, the model is random and AdamW's running averages are unreliable, so big steps can blow things up.
2. **Decay:** after warmup, lower the learning rate gradually, usually following a **cosine** curve down to about 10% of the peak. Big steps early to make fast progress, small steps late to settle into a good spot.

Variations exist (some recent runs hold the rate constant and decay sharply at the end, called warmup-stable-decay), but warmup plus cosine is the one to know.

#### A Complete, Tiny Language Model
Here's the whole loop on a real (if minuscule) language model: a **character-level bigram model** that learns which character tends to follow which. Save it as `train_bigram.py`:

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

text = ("It is a truth universally acknowledged, that a single man in possession "
        "of a good fortune, must be in want of a wife. ") * 50     # Austen, public domain
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
V = len(chars)

class Bigram(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.table = nn.Embedding(V, V)   # row i = logits for "what follows char i"
    def forward(self, x):
        return self.table(x)

model = Bigram(V)
opt = torch.optim.AdamW(model.parameters(), lr=0.1)
steps = 500
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

for step in range(steps):
    ix = torch.randint(len(data) - 1, (64,))      # 64 random positions
    x, y = data[ix], data[ix + 1]                 # input char, next char
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.3f}  (random guess: {math.log(V):.3f})")

idx, out = torch.tensor([stoi["I"]]), "I"
for _ in range(80):
    probs = F.softmax(model(idx)[-1], dim=-1)
    idx = torch.multinomial(probs, 1)
    out += itos[idx.item()]
print(out)
```

Run it with `python train_bigram.py`. The loss starts near the random-guess number and falls quickly; the sample looks like Austen-flavored word salad. A bigram model can only see one character back, so it can't do better. Every improvement from here on (embeddings, attention, depth) is about letting the model see more context and combine it more cleverly.

> **Try It Yourself (5 mins):** Break it on purpose. Set `lr=10.0` and watch the loss bounce instead of falling. Then comment out `opt.zero_grad()` and see what accumulating stale gradients does. Put both back when you're done.

---

### 9. Tokenization: Turning Text Into Numbers

**Why it matters:** Models don't see letters or words; they see integers. How you chop text into pieces affects model size, speed, cost per request, multilingual quality and some famous failure modes (like miscounting the letters in a word).

#### Three Ways to Chop Text

| Approach | Example: `"unbelievable"` | Vocabulary size | Problem |
| :--- | :--- | :--- | :--- |
| **Characters** | `u n b e l i e v a b l e` (12 tokens) | Tiny (~100 for English) | Sequences get very long; the model wastes capacity spelling |
| **Words** | `unbelievable` (1 token) | Huge (hundreds of thousands) | Unknown words, typos and new names have no token |
| **Subwords (BPE)** | `un believ able` (3 tokens, for example) | Chosen by you (32k–256k is common) | A good compromise, which is why everyone uses it |

#### Byte-Pair Encoding, the Idea
**Byte-Pair Encoding (BPE)** builds a vocabulary bottom-up:

1. Start with the 256 possible bytes. Any text in any language (and emoji, and code) can be written as bytes, so there's never an unknown token.
2. Count every adjacent pair of tokens in your training text.
3. Merge the most frequent pair into a new token. Record the merge.
4. Repeat until the vocabulary reaches the size you want.

To encode new text later, you apply the recorded merges in the same order. Here's a working toy version in plain Python (no libraries), saved as `toy_bpe.py`:

```python
from collections import Counter

def get_pair_counts(ids):
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

text = "low lower lowest slow slower slowest " * 20
ids = list(text.encode("utf-8"))          # start from raw bytes: 256 possible tokens
vocab = {i: bytes([i]) for i in range(256)}
print("start:", len(ids), "tokens")

for new_id in range(256, 266):            # learn 10 merges
    pair = get_pair_counts(ids).most_common(1)[0][0]
    ids = merge(ids, pair, new_id)
    vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    print(f"merge {pair} -> {new_id} {vocab[new_id]!r}  now {len(ids)} tokens")
```
```text
start: 740 tokens
merge (108, 111) -> 256 b'lo'  now 620 tokens
merge (256, 119) -> 257 b'low'  now 500 tokens
merge (257, 101) -> 258 b'lowe'  now 420 tokens
merge (32, 115) -> 259 b' s'  now 360 tokens
...
merge (264, 260) -> 265 b'low lower lowe'  now 180 tokens
```

Watch the last few merges: the toy happily glues tokens *across* spaces (`'low lower lowe'`) because our text repeats so much. Real tokenizers prevent that with a **pre-tokenization** step that first splits text on spaces, punctuation and digits using a regular expression, then runs BPE inside each chunk. That's why real tokens look like `" lower"` (with a leading space) rather than whole phrases.

```mermaid
flowchart LR
    T["raw text"] --> N["normalize (optional)"]
    N --> P["pre-tokenize (split on spaces, punctuation)"]
    P --> M["apply BPE merges"]
    M --> I["token IDs"]
    I --> E["model"]
    E --> D["decode IDs back to text"]
```

#### Vocabulary Size Trade-Offs

- **Bigger vocabulary:** text becomes fewer tokens, so you fit more into the context window and generate faster per word. But the embedding table and output layer grow (vocab × model width parameters each), and rare tokens get little training signal.
- **Smaller vocabulary:** smaller model and better-trained tokens, but longer sequences.

Big modern models commonly use vocabularies from roughly 32,000 to over 200,000 tokens; larger ones help with many languages and with code. For our tiny Shakespeare model, 4,096 is plenty.

#### Tokenizer Quirks You'll Actually Hit

- **Letter counting:** the model sees `" strawberry"` as one or a few tokens, not ten letters, so "how many r's" is genuinely hard for it.
- **Numbers:** digits may be chunked inconsistently (`"2026"` vs. `"20" "26"`), which hurts arithmetic. Many modern tokenizers split numbers into single digits for that reason.
- **Leading spaces matter:** `"Paris"` and `" Paris"` are different tokens. Prompts that end with a trailing space can confuse a model.
- **Non-English costs more:** a tokenizer trained mostly on English text needs more tokens for the same sentence in other languages, which means higher cost and shorter effective context.

> **Try It Yourself (5 mins):** Run `toy_bpe.py`, then change the loop to learn 30 merges and replace the text with a paragraph of your own. Print `[vocab[i] for i in ids[:20]]` at the end to see your text as learned tokens.

---

### 10. Training a Real Tokenizer

**Why it matters:** Pure-Python BPE is fine for understanding but far too slow for real corpora. In practice you use a library written in a fast language and spend your energy choosing settings.

#### The Libraries

- **Hugging Face `tokenizers`:** written in Rust with Python bindings. Trains BPE (and other algorithms) on gigabytes in minutes. Used by most models on the Hugging Face Hub. We'll use it.
- **SentencePiece (Google):** treats the input as a raw stream (spaces become a visible `▁` character), supports BPE and the related **Unigram** algorithm, and has been used by the Llama 1/2, T5 and Gemma families, among others.
- **tiktoken (OpenAI):** a fast BPE *encoder* for OpenAI's published vocabularies. Useful for counting tokens; not for training your own.

#### Train One
Install with `uv pip install tokenizers` (already done if you followed Section 3), then save as `train_tok.py`:

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

lines = [
    "To be, or not to be, that is the question:",
    "Whether 'tis nobler in the mind to suffer",
    "The slings and arrows of outrageous fortune,",
] * 200    # stand-in corpus; Part 3 uses all of Shakespeare

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=500,
    special_tokens=["<|endoftext|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),   # all 256 bytes
)
tok.train_from_iterator(lines, trainer)

enc = tok.encode("To be, or not to be")
print(enc.tokens)              # e.g. ['To', 'Ġbe', ',', 'Ġor', 'Ġnot', 'Ġto', 'Ġbe']
print(enc.ids)
print(tok.decode(enc.ids))     # round-trips to the original text
tok.save("tokenizer.json")
```

The odd `Ġ` character is how byte-level BPE displays a leading space. It's purely cosmetic; decoding turns it back into a space.

#### Special Tokens
Tokenizers reserve a few IDs for control signals the model learns to use:

- **End of text** (`<|endoftext|>`, `</s>` and so on): marks document boundaries during pretraining and tells a generator to stop.
- **Chat markers:** instruction-tuned models wrap each message in role tokens. For example, models using the **ChatML** convention write `<|im_start|>user ... <|im_end|>`. Each model family defines a **chat template** (stored with its tokenizer) that converts a list of messages into exactly the token sequence it was trained on. Using the wrong template is a classic cause of a fine-tuned model that babbles (Section 39).
- **Padding:** fills short sequences in a batch so they line up; masked out of the loss.

#### Tokenizer Rules of Thumb

1. **Train the tokenizer on data that looks like your training mix**, including code and other languages if the model should handle them.
2. **Never change the tokenizer of a trained model.** The embedding table is indexed by token ID; a new tokenizer scrambles the meaning of every row. When you fine-tune someone else's model, you always use *their* tokenizer.
3. **Round-trip test it:** `decode(encode(s)) == s` on a sample of tricky strings (emoji, tabs, Unicode, code).

> **Try It Yourself (5 mins):** Train `train_tok.py` twice, once with `vocab_size=300` and once with `vocab_size=1000`, and print `len(tok.encode(" ".join(lines)).ids)` each time. More vocabulary, fewer tokens for the same text. Then encode a sentence in another language and watch the token count jump: the tokenizer never saw it.

---

### 11. Embeddings: Where Tokens Become Meaning

**Why it matters:** Token IDs are arbitrary labels; token 512 isn't "bigger" than token 17. The first thing a model does is look each ID up in a table of learned vectors. Those vectors are where meaning starts.

#### The Lookup Table
An **embedding layer** is a matrix with one row per vocabulary entry and one column per model dimension. Our tiny GPT will have a `4096 × 384` table: every token maps to 384 learned numbers.

```python
import torch, torch.nn as nn

emb = nn.Embedding(num_embeddings=4096, embedding_dim=384)
ids = torch.tensor([[17, 512, 9]])     # (batch=1, time=3)
vecs = emb(ids)
print(vecs.shape)                      # torch.Size([1, 3, 384])
```

It's literally indexing: `emb(ids)` returns `emb.weight[ids]`. At the start those rows are random. During training, gradients flow back into exactly the rows that were used, and similar tokens drift toward similar vectors because they appear in similar contexts and predict similar things. Nobody tells the model that `" king"` and `" queen"` are related; the geometry emerges from next-token prediction.

#### The Output Side: Tied Embeddings
At the other end of the model, a final linear layer (the **language-modeling head** or **unembedding**) turns each 384-number vector back into 4,096 logits, one per token. That's a `384 × 4096` matrix, the same shape as the embedding table turned on its side. Many models **tie** the two, using one matrix for both jobs. It saves parameters (a lot, relative to a small model) and often trains a bit better. Our tiny GPT ties them. Many large models don't, because at their size the savings are negligible.

#### Embeddings Beyond LLMs
The same idea powers **embedding models** used for search and retrieval-augmented generation (RAG): a model maps a whole sentence or document to one vector, and you find related documents by comparing vectors with a dot product or **cosine similarity**. Different model, same geometry.

> **Try It Yourself (3 mins):** Verify that an embedding layer is just indexing:
> ```python
> import torch, torch.nn as nn
> emb = nn.Embedding(10, 4)
> ids = torch.tensor([3, 3, 7])
> print(torch.equal(emb(ids), emb.weight[ids]))   # True
> ```

---

### 12. Self-Attention: Queries, Keys and Values

**Why it matters:** Attention is the one genuinely new idea in the transformer. Everything else (linear layers, normalization, residuals) existed before 2017. Understand attention and the rest is plumbing.

#### The Problem It Solves
Take the sentence *"The trophy didn't fit in the suitcase because **it** was too big."* To understand "it," the model has to look back and decide which earlier word it refers to. A bigram model can't. An RNN has to hope the right information survived in its memory vector. Attention lets every token **look directly at every earlier token** and pull in whatever it needs.

#### The Library Analogy
Picture each token walking into a library:

- Its **query** (Q) is the question it's asking: *"I'm a pronoun; which noun do I refer to?"*
- Every token also posts a **key** (K) on the shelf: a label describing what it offers: *"I'm a noun, a physical object, the subject."*
- And every token has a **value** (V): the actual content it hands over if you pick it.

Each token compares its query against every key (dot products: Section 4's "how much do these agree?"), turns those scores into weights with softmax, and takes a weighted average of the values. High agreement means "pay attention to this one."

```mermaid
flowchart LR
    X["token vectors x"] --> Q["queries = x Wq"]
    X --> K["keys = x Wk"]
    X --> V["values = x Wv"]
    Q --> S["scores = Q times K-transpose / sqrt(d)"]
    K --> S
    S --> W["softmax -> attention weights"]
    W --> O["output = weights times V"]
    V --> O
```

The query, key and value vectors are made by three learned matrices (`Wq`, `Wk`, `Wv`). Training figures out what questions to ask and what labels to post. Nobody hand-designs "pronoun-finding"; it emerges if it helps predict the next token.

#### The Code
Attention is short enough to write by hand:

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)

T, C = 4, 8                          # 4 tokens, each an 8-number vector
x = torch.randn(T, C)
Wq, Wk, Wv = (torch.randn(C, C) for _ in range(3))

q, k, v = x @ Wq, x @ Wk, x @ Wv     # each (T, C)
scores = q @ k.T / C ** 0.5          # (T, T): row i = how much token i likes each token j
weights = F.softmax(scores, dim=-1)  # each row sums to 1
out = weights @ v                    # (T, C): each row is a weighted mix of values

print(weights)                       # a 4 x 4 grid of attention weights
print(out.shape)
```

#### Why Divide by the Square Root?
Dot products of long random vectors get large (their spread grows with the square root of the length). Large scores push softmax into putting nearly all weight on one token, which makes gradients tiny and training sluggish. Dividing by `sqrt(C)` keeps the scores in a sensible range. It's the "scaled" in **scaled dot-product attention**.

#### The Cost
The score grid is `T × T`. Double the context length and attention does four times the work and needs four times the memory for that grid. This quadratic cost is why long context is hard and expensive, and why tricks like FlashAttention (which computes attention in tiles without ever storing the full grid) matter so much. Section 37 comes back to it.

> **Try It Yourself (3 mins):** In the snippet, set `Wk = Wq` and look at `weights`: each token now tends to attend most to itself, because a vector agrees most with itself. Then multiply `scores` by 10 before the softmax and watch the rows become nearly one-hot. That's what the scaling factor prevents.

---

### 13. Multi-Head Attention and Causal Masking

#### Many Heads, Many Questions
One attention operation asks one kind of question per token. But a token might need several things at once: its grammatical subject, the previous mention of a name, the opening bracket it should close. **Multi-head attention** runs several attention operations in parallel, each on a slice of the vector. With a model width of 384 and 6 heads, each head works with 64 numbers, asks its own questions, and the results are glued back together and mixed by one more linear layer (the **output projection**).

In code, "split into heads" is just the reshape you did in Section 7's exercise:

```python
B, T, C, n_head = 2, 5, 384, 6
x = torch.randn(B, T, C)
q = x.view(B, T, n_head, C // n_head).transpose(1, 2)   # (B, 6, T, 64)
```

Every head runs attention independently, so the `(B, n_head, T, 64)` shape lets the GPU do all heads at once.

Researchers have found heads that specialize (some track the previous token, some copy patterns seen earlier in the context, called **induction heads**), though many heads do things that are hard to describe in words. Studying them is the field of **mechanistic interpretability**.

#### Causal Masking: No Peeking
We're training a model to predict the next token. If token 3 could attend to token 4, it would just copy the answer. So we **mask** the future: before the softmax, set every score where `j > i` to negative infinity. After softmax those become exactly zero.

```python
import torch, torch.nn.functional as F
T = 4
scores = torch.randn(T, T)
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))   # lower triangle = allowed
scores = scores.masked_fill(~mask, float("-inf"))
print(F.softmax(scores, dim=-1))
```
```text
tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.4127, 0.5873, 0.0000, 0.0000],
        [0.2331, 0.1529, 0.6140, 0.0000],
        [0.1027, 0.5113, 0.2142, 0.1718]])
```
*(Your numbers will differ; the zeros above the diagonal won't.)*

This is the trick that makes transformers so efficient to train. One forward pass over a 256-token sequence produces **256 predictions at once**: position 0 predicts token 1, position 1 predicts token 2, and so on, each seeing only its own past. An RNN would have needed 256 sequential steps.

#### Use the Built-In
PyTorch has a fused, optimized version that picks the fastest kernel for your hardware (including FlashAttention-style kernels on supported NVIDIA GPUs):

```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

Write attention by hand once to understand it; use `scaled_dot_product_attention` in real code.

#### Variants You'll See in Model Cards

- **Multi-query (MQA) and grouped-query attention (GQA):** several query heads share one set of keys and values. It barely hurts quality and shrinks the KV cache a lot (Section 36). Most current open models use GQA.
- **Sliding-window attention:** each token only looks back a fixed distance, which caps the cost for long inputs. Often mixed with some full-attention layers.

> **Try It Yourself (5 mins):** Prove the built-in matches your hand-written version:
> ```python
> import torch, torch.nn.functional as F
> T, C = 6, 16
> q, k, v = torch.randn(3, 1, T, C).unbind(0)
> scores = (q @ k.transpose(-2, -1)) / C ** 0.5
> scores = scores.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
> manual = F.softmax(scores, dim=-1) @ v
> fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
> print(torch.allclose(manual, fused, atol=1e-5))   # True
> ```

---

### 14. The Rest of the Block: MLPs, Residuals and Normalization

**Why it matters:** Attention moves information *between* tokens. The rest of the transformer block processes information *within* each token and keeps a deep stack of layers trainable.

#### The MLP (Feed-Forward) Layer
After attention, each token's vector goes through a small two-layer network on its own: expand (typically 4× wider), apply a non-linearity, project back down.

```python
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))
```

A good mental model: attention is the meeting where tokens share notes; the MLP is each token going back to its desk to think. Roughly two-thirds of a transformer's parameters live in these MLPs, and interpretability research suggests a lot of factual knowledge is stored there.

**GELU** is a smooth cousin of ReLU (which just zeroes negative numbers). Many modern models use **SwiGLU** instead: two parallel expansions, one passed through a gating function and multiplied by the other. It tends to train slightly better for the same compute. Our tiny model sticks with GELU for readability.

#### Residual Connections: The Express Lane
Stack 6, 30 or 100 layers and gradients struggle to flow from the loss back to the early layers. The fix is beautifully simple: instead of `x = layer(x)`, write

```python
x = x + layer(x)
```

Each layer *adds* a small edit to a running vector rather than replacing it. That running vector is called the **residual stream**. Gradients can flow straight back along the `+` path untouched, so even very deep networks train. Picture a shared document passed down a line of editors, each adding margin notes, rather than each rewriting it from scratch.

#### Normalization: Keeping Numbers in Range
As vectors flow through many layers, their scale can drift up or down, which destabilizes training. **Layer normalization** (**LayerNorm**) rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift. **RMSNorm** is a simpler variant that skips the mean subtraction and just divides by the root-mean-square. It's cheaper and works as well in practice, so most recent open models use it, and so will we:

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
```

*(Recent PyTorch also ships `nn.RMSNorm`; we write it out so you can see there's no magic.)*

**Where the norm goes matters.** The original 2017 transformer normalized *after* each residual add (**post-norm**). Nearly every modern LLM normalizes the *input* to each sub-layer instead (**pre-norm**), which is much more stable for deep stacks.

#### The Whole Block

```mermaid
flowchart TD
    IN["residual stream in"] --> N1["RMSNorm"]
    N1 --> ATT["causal multi-head attention"]
    ATT --> ADD1["add back to the stream"]
    IN --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> MLP["MLP (expand, GELU, project)"]
    MLP --> ADD2["add back to the stream"]
    ADD1 --> ADD2
    ADD2 --> OUT["residual stream out"]
```

In code, the entire block is four lines of `forward`:

```python
def forward(self, x):
    x = x + self.attn(self.norm1(x))
    x = x + self.mlp(self.norm2(x))
    return x
```

> **Try It Yourself (3 mins):** See what normalization does:
> ```python
> import torch
> x = torch.randn(3, 384) * 50 + 7             # badly scaled vectors
> rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
> print(x.pow(2).mean(-1).sqrt())              # big root-mean-square values
> print(rms.pow(2).mean(-1).sqrt())            # all about 1.0
> ```

---

### 15. Where Am I? Positional Information

**Why it matters:** Attention, as written so far, has a blind spot: it treats the input as a *bag* of tokens. "Dog bites man" and "man bites dog" contain the same vectors, and attention's weighted averages don't care about order. The model needs to know where each token sits.

#### Option 1: Learned Absolute Positions
The original GPT approach: a second embedding table with one row per position (0, 1, 2 ... up to the context length). Add the position vector to the token vector at the input. Simple and it works, but the model has never seen position 2,049 if it trained on 2,048, so it can't extend beyond its training length.

#### Option 2: Sinusoids
The 2017 paper used fixed sine and cosine waves of different frequencies instead of a learned table. Mostly of historical interest now.

#### Option 3: Rotary Position Embeddings (RoPE)
**RoPE** (introduced in 2021 and now used by most open LLMs, including the Llama, Qwen and Mistral families) takes a cleverer route. Instead of adding position to the input, it **rotates** the query and key vectors inside every attention layer by an angle that depends on the token's position.

The analogy: think of each pair of numbers in a query or key as a clock hand. RoPE turns the hands of token *n* by *n* ticks. When a query at position 10 compares itself with a key at position 7 (a dot product), the result depends only on the *difference* in rotation, three ticks. So attention naturally sees **relative** position ("this key is 3 tokens back"), which is what language mostly cares about. Different pairs of numbers rotate at different speeds, like the second, minute and hour hands, so the model can sense both short and long distances.

```python
def rope_cache(seq_len, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len).float(), inv_freq)   # (T, head_dim/2)
    return angles.cos(), angles.sin()

def apply_rope(x, cos, sin):
    # x: (B, n_head, T, head_dim). Rotate each pair (x1, x2) by its position's angle.
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.size(-2)
    cos, sin = cos[:T], sin[:T]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)
```

That's the 2D rotation formula from high-school trigonometry, applied to many pairs at once. It has no learned parameters at all.

A bonus: because RoPE is a formula, you can extend a model's context after training by stretching the angles (methods with names like position interpolation, NTK-aware scaling and YaRN), followed by a short fine-tune on longer documents. That's how many models get from a 4k or 8k pretraining length to 128k and beyond.

> **Try It Yourself (5 mins):** Check RoPE's key property, that the score depends only on relative position. With the two functions above defined:
> ```python
> cos, sin = rope_cache(32, 8)
> q, k = torch.randn(8), torch.randn(8)
> def at(v, pos):                       # place one vector at a given position
>     x = torch.zeros(1, 1, 32, 8); x[0, 0, pos] = v
>     return apply_rope(x, cos, sin)[0, 0, pos]
> print(at(q, 10) @ at(k, 7))           # distance 3
> print(at(q, 25) @ at(k, 22))          # also distance 3: same score
> print(at(q, 25) @ at(k, 7))           # distance 18: different
> ```

---

### 16. Putting It Together: The Decoder-Only Transformer and Next-Token Prediction

#### The Full Stack
A GPT-style model is a **decoder-only transformer**: token embeddings in, a stack of identical blocks, a final norm, and the language-modeling head out.

```mermaid
flowchart LR
    A["token IDs (B, T)"] --> B["embedding (B, T, C)"]
    B --> C["N x transformer block"]
    C --> F["final RMSNorm"]
    F --> G["LM head: logits (B, T, vocab)"]
    G --> H["cross-entropy vs. next tokens"]
```

The "decoder-only" name comes from the 2017 paper, which had an **encoder** (reads the input with full, unmasked attention) and a **decoder** (generates output with causal attention) for translation. BERT kept only the encoder; GPT kept only the decoder. Encoder-decoder models (like T5) still exist, but nearly every chat and code LLM today is decoder-only: one stack, causal attention, next-token prediction.

#### Where the Parameters Live
For model width `C` and `L` layers, each block has about `12 × C²` parameters (4C² in attention's four matrices, 8C² in the 4×-wide MLP). Add the embedding table (`vocab × C`). Our tiny model: `C = 384`, `L = 6`, vocab 4,096:

```text
blocks:     6 * 12 * 384^2  ~ 10.6 million
embedding:  4096 * 384      ~  1.6 million   (shared with the LM head)
total                       ~ 12 million parameters
```

Scaling up is mostly turning those dials: wider `C`, more layers `L`, more heads, longer context.

#### The Training Objective
Take a chunk of text, tokenize it, and shift it by one:

```text
tokens:   [To] [ be] [,] [ or] [ not] [ to] [ be]
inputs:   [To] [ be] [,] [ or] [ not] [ to]
targets:  [ be] [,] [ or] [ not] [ to] [ be]
```

The model reads the inputs and, at every position, outputs a distribution over the next token. The loss is the average cross-entropy across all positions against the targets. That's **next-token prediction**, also called **causal language modeling** or **autoregressive** modeling. It is the entire pretraining objective of GPT-style LLMs.

#### Why Something So Simple Works

1. **It's self-supervised.** The labels come free with the text. Any document is millions of training examples, so you can train on trillions of tokens without paying anyone to label anything.
2. **It's a compression game.** Predicting text well means modeling whatever produced the text: grammar, facts, arithmetic, code semantics, the beliefs and goals of the writer. The cheapest way to drive the loss down on a huge, diverse corpus is to learn those regularities.
3. **It's dense.** Every token is a prediction with a gradient, so no data is wasted.
4. **It's general.** Any task you can write down as text (translate this, fix this bug, answer this question) is "just" a continuation. Post-training (Part 5) then teaches the model which continuations people actually want.

It's also why LLMs **hallucinate**: the objective rewards *plausible* continuations, not *true* ones. When the model doesn't know, a confident-sounding guess often scores better than "I don't know" did in its training text. Post-training and retrieval help; the root cause comes with the objective.

#### Generation
At inference time you run the model on the prompt, take the logits at the **last** position, pick a token (Section 21 covers how), append it, and run again. One token per forward pass. That's why generation feels like typing: it literally is one piece at a time, and why the KV cache (Section 36) exists to make each step cheap.

> [!IMPORTANT]
> **You now know every part of the model.** Embeddings (11), attention (12), heads and masking (13), MLP, residuals and RMSNorm (14), RoPE (15), and the stack and objective (16). Part 3 assembles them into about 150 lines of Python and trains the result.

> **Try It Yourself (3 mins):** Use the parameter formula to estimate a model with `C = 4096`, `L = 32` and a 128,000-token vocabulary (untied, so count the embedding twice). You should land a little under 8 billion, which is the right ballpark for real "7B/8B" models. (Real ones differ slightly because of SwiGLU widths and grouped-query attention.)

---

## Part 3: Hands-On: Build, Fine-Tune and Ship a Model

### Build a Tiny GPT, Then Adapt a Real One (Sections 17–24)

Here's the project. You'll build a language model from nothing but PyTorch and a tokenizer library, train it on the complete works of Shakespeare (public domain, about 5 MB of text), and make it write fake Shakespeare. Then you'll switch to the way most real-world work happens: take a small open-weight instruction model, teach it new behavior with LoRA, shrink it to 4 bits and chat with it locally. Each section starts with **the goal**, shows the code and **what you'll see**, and ends with what to try next.

*(Outputs below are trimmed examples. Your exact numbers will differ with hardware, library versions and random seeds.)*

```mermaid
flowchart LR
    A["Shakespeare text (Gutenberg)"] --> B["prepare.py: BPE tokenizer + token IDs"]
    B --> C["train.py: train tiny GPT"]
    C --> D["ckpt.pt"]
    D --> E["sample.py: generate text"]
    F["SmolLM2-360M-Instruct"] --> G["finetune.py: LoRA on your examples"]
    G --> H["merge.py: merged model"]
    H --> I["GGUF + Q4_K_M quantize"]
    I --> J["llama.cpp / Ollama chat"]
```

### 17. The Plan, the Project Folder and the Corpus

**The goal:** a clean project folder and a corpus you're allowed to use.

Use the `tinygpt` folder and virtual environment from Section 3. By the end of Section 21 it will look like this:

```text
tinygpt/
├── .venv/
├── data/
│   ├── shakespeare_raw.txt   # downloaded once
│   ├── corpus.txt            # cleaned text
│   ├── tokenizer.json        # our trained BPE tokenizer
│   ├── train.bin             # 90% of the token IDs
│   └── val.bin               # the last 10%, held out
├── prepare.py
├── model.py
├── train.py
├── sample.py
└── ckpt.pt                   # best checkpoint so far
```

#### Why Shakespeare?

- **It's in the public domain**, so there's no licensing question about training on it or sharing what the model writes. That habit matters: Section 25 covers why data rights are one of the hardest problems in the field.
- **It's small enough to train on a laptop** in minutes and big enough to learn real structure: speaker names, verse lines, archaic grammar.
- **You can judge the output by eye.** Bad Shakespeare looks obviously bad; better Shakespeare looks better. That makes progress visible.

We'll pull it from **Project Gutenberg**, the long-running library of free public-domain e-books. Gutenberg adds a license header and footer to each file; those aren't Shakespeare, so the prep script cuts them out.

> [!CAUTION]
> **Be a polite downloader.** Project Gutenberg asks people not to scrape its website in bulk. Downloading one book once, as this script does (it skips the download if the file already exists), is fine. If the download fails or is refused, open the book's page on gutenberg.org in a browser, save the **Plain Text UTF-8** version as `data/shakespeare_raw.txt`, and rerun the script. (Gutenberg's main site sometimes answers automated downloads with a `503` error; its official mirror has the same file at `https://aleph.pglaf.org/1/0/100/100-0.txt`.)

#### Held-Out Data
We'll keep the last 10% of the tokens as a **validation set** the model never trains on. Training loss tells you how well the model memorizes what it has seen; validation loss tells you how well it handles text it hasn't. The gap between them is your early-warning system for overfitting (Section 22). Because the split is at the end of the file, the validation set is mostly plays the model never saw, which makes it an honest test.

> **Try It Yourself (2 mins):** Before you write any code, guess: how many tokens will 5 MB of Shakespeare become with a 4,096-token vocabulary? Write the number down; `prepare.py` prints the real one in the next section.

---

### 18. Step 1: Prepare the Data and Train the Tokenizer (`prepare.py`)

**The goal:** turn raw text into a trained tokenizer plus two binary files of token IDs that the training script can read quickly.

```python
"""prepare.py: download Shakespeare, train a BPE tokenizer, write token IDs to disk."""
import pathlib
import urllib.request

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"  # Complete Works, public domain
DATA = pathlib.Path("data")
DATA.mkdir(exist_ok=True)
raw = DATA / "shakespeare_raw.txt"

if not raw.exists():
    req = urllib.request.Request(URL, headers={"User-Agent": "tinygpt-tutorial"})
    with urllib.request.urlopen(req) as r:
        raw.write_bytes(r.read())

text = raw.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
start, end = text.find("*** START OF"), text.find("*** END OF")
if start != -1 and end != -1:             # drop Project Gutenberg's license header/footer
    text = text[text.find("\n", start) + 1 : end]
text = text.strip()
(DATA / "corpus.txt").write_text(text, encoding="utf-8")
print(f"corpus: {len(text):,} characters")

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=4096,
    special_tokens=["<|endoftext|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tok.train([str(DATA / "corpus.txt")], trainer)
tok.save(str(DATA / "tokenizer.json"))

ids = np.array(tok.encode(text).ids, dtype=np.uint16)   # vocab < 65,536 fits in uint16
n = int(0.9 * len(ids))
ids[:n].tofile(DATA / "train.bin")
ids[n:].tofile(DATA / "val.bin")
print(f"tokens: {len(ids):,} (train {n:,} / val {len(ids) - n:,}), vocab {tok.get_vocab_size()}")
print(f"about {len(text) / len(ids):.1f} characters per token")
```

```bash
python prepare.py
```
```text
corpus: 5,3xx,xxx characters
tokens: 1,4xx,xxx (train ... / val ...), vocab 4096
about 3.x characters per token
```

**What just happened:**

1. **Download and clean:** the raw file is fetched once and the Gutenberg boilerplate is sliced off between the `*** START OF` and `*** END OF` markers. Opening with `utf-8-sig` quietly drops the invisible byte-order mark some files start with.
2. **Train the tokenizer:** the same byte-level BPE setup as Section 10, now with a 4,096-token vocabulary over the full corpus. It takes seconds because the library is written in Rust.
3. **Encode and save:** every token ID fits in 16 bits (`uint16`, values up to 65,535), so the whole corpus is a couple of megabytes on disk. The training script will read it with `np.memmap`, which maps the file into memory without loading it all. That trick is how real pipelines stream terabyte-scale token files.

**Why not a character-level model?** It would work, and many tutorials start there. But BPE packs several characters into each token, so the same 256-token context window covers roughly three to four times more text, and you get to see a real tokenizer in action.

> **Try It Yourself (3 mins):** Peek at what the tokenizer learned:
> ```python
> from tokenizers import Tokenizer
> tok = Tokenizer.from_file("data/tokenizer.json")
> enc = tok.encode("Wherefore art thou Romeo?")
> print(enc.tokens)
> vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
> print([t for t, _ in vocab[-20:]])   # the last merges it learned
> ```
> Compare the real token count with your guess from Section 17.

---

### 19. Step 2: The Model (`model.py`)

**The goal:** every component from Part 2 assembled into one file. Read it top to bottom; you've seen every piece already.

```python
"""model.py: a small GPT with RMSNorm, rotary position embeddings and causal attention."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256    # maximum context length in tokens
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(seq_len, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len).float(), inv_freq)   # (T, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: (B, n_head, T, head_dim); rotate each pair (x1, x2) by a position-dependent angle
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.size(-2)
    cos, sin = cos[:T], sin[:T]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.attn_dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.attn_dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # glue the heads back together
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # weight tying (Section 11)

        cos, sin = rope_cache(cfg.block_size, cfg.n_embd // cfg.n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():           # smaller init for residual outputs
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        x = self.drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.norm_f(x))              # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]      # crop to the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                     # only the last position matters
            if temperature == 0:                          # greedy decoding
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                if top_p is not None:
                    sorted_p, sorted_i = torch.sort(probs, descending=True, dim=-1)
                    cumulative = sorted_p.cumsum(dim=-1)
                    sorted_p[cumulative - sorted_p > top_p] = 0.0   # keep the smallest "nucleus"
                    probs = torch.zeros_like(probs).scatter(-1, sorted_i, sorted_p)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
```

**A guided tour:**

- **`GPTConfig`** holds the dials: 6 layers, 6 heads of 64 dimensions each (384 total), a 256-token context and 10% dropout. That's about 12 million parameters (Section 16's arithmetic).
- **`RMSNorm`, `rope_cache` and `apply_rope`** are copied from Sections 14 and 15.
- **`CausalSelfAttention`** computes queries, keys and values with one combined linear layer (faster than three), splits them into heads, rotates queries and keys with RoPE, and calls PyTorch's fused `scaled_dot_product_attention` with `is_causal=True`.
- **`Block`** is the pre-norm residual pattern: `x + attn(norm(x))`, then `x + mlp(norm(x))`.
- **`GPT`** stacks the blocks, ties the LM head to the embedding table, and caches the RoPE angles as **buffers** (tensors that move with the model to the GPU but aren't trained or saved).
- **Initialization:** weights start as small random numbers (standard deviation 0.02), and the layers that write into the residual stream start even smaller, scaled by the depth. Without that, the stream's values grow with every layer at the start of training. It's a small detail borrowed from GPT-2 that makes training noticeably smoother.
- **`generate`** is the loop from Section 16, with the sampling controls you'll explore in Section 21.

**Dropout** randomly zeroes a fraction of values during training, which forces the network not to depend on any single path and reduces overfitting. Large pretraining runs often use no dropout at all, because they rarely see the same text twice; our small corpus will be repeated many times, so 10% helps.

> **Try It Yourself (3 mins):** Before training, check the model's starting loss against Section 5's `ln(V)` rule:
> ```python
> import math, torch
> from model import GPT, GPTConfig
> m = GPT(GPTConfig())
> x = torch.randint(0, 4096, (2, 65))
> _, loss = m(x[:, :-1], x[:, 1:])   # shift targets by one token, just like training
> print(f"{m.num_params()/1e6:.1f}M params, loss {loss.item():.2f}, ln(4096) = {math.log(4096):.2f}")
> ```
> The two loss numbers should be close. If yours is far higher, something in the initialization is off.

---

### 20. Step 3: The Training Loop (`train.py`)

**The goal:** train the model, watch the loss fall, and save the best checkpoint.

```python
"""train.py: train the tiny GPT on data/train.bin, evaluating on data/val.bin."""
import contextlib
import dataclasses
import math
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig

# ---- settings: edit freely ----
batch_size = 32
block_size = 256
grad_accum = 1            # raise to simulate a bigger batch (Section 29)
max_iters = 5000
eval_interval = 250
eval_iters = 50
max_lr, min_lr = 1e-3, 1e-4
warmup_iters = 200
weight_decay = 0.1
grad_clip = 1.0
# --------------------------------

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
torch.manual_seed(1337)
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

train_data = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("data/val.bin", dtype=np.uint16, mode="r")


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64))
                     for i in ix])
    return x.to(device), y.to(device)


vocab_size = Tokenizer.from_file("data/tokenizer.json").get_vocab_size()
cfg = GPTConfig(vocab_size=vocab_size, block_size=block_size)
model = GPT(cfg).to(device)
print(f"device: {device} | parameters: {model.num_params() / 1e6:.1f}M")

# Weight decay on matrices only, not on norm weights
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
    lr=max_lr,
    betas=(0.9, 0.95),
)


def lr_at(it):
    if it < warmup_iters:                                   # linear warmup
        return max_lr * (it + 1) / warmup_iters
    progress = min(1.0, (it - warmup_iters) / max(1, max_iters - warmup_iters))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))   # cosine decay


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


best_val, t0 = float("inf"), time.time()
for it in range(max_iters + 1):
    lr = lr_at(it)
    for group in opt.param_groups:
        group["lr"] = lr

    if it % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {it:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
              f"| val ppl {math.exp(losses['val']):7.1f} | lr {lr:.1e} | {time.time() - t0:5.0f}s")
        if losses["val"] < best_val:
            best_val = losses["val"]
            torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg),
                        "step": it, "val_loss": best_val}, "ckpt.pt")
    if it == max_iters:
        break

    loss_accum = torch.zeros((), device=device)
    for _ in range(grad_accum):
        x, y = get_batch("train")
        with ctx:
            _, loss = model(x, y)
        loss_scaled = loss / grad_accum
        loss_accum += loss_scaled.detach()          # full effective-batch loss, no graph kept
        loss_scaled.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if it % 50 == 0:
        if not torch.isfinite(loss_accum):
            raise SystemExit(f"loss became {loss_accum.item()} at step {it}: see Section 39")
        print(f"  step {it:5d} loss {loss_accum.item():.3f} grad_norm {grad_norm.item():.2f}")

print(f"done. best val loss {best_val:.3f} "
      f"(perplexity {math.exp(best_val):.1f}), saved to ckpt.pt")
```

```bash
python train.py
```
```text
device: mps | parameters: 12.2M
step     0 | train 8.33 | val 8.33 | val ppl  4140.1 | lr 5.0e-06 |     4s
  step     0 loss 8.331 grad_norm 1.12
  step    50 loss 6.102 grad_norm 0.71
...
step  1000 | train 3.9xx | val 4.3xx | ...
...
done. best val loss 4.xxx (perplexity ...), saved to ckpt.pt
```

**What's going on, line by line:**

- **Device and precision:** on an NVIDIA GPU that supports it, the forward pass runs under **bf16 autocast** (Section 29), which is faster and uses less memory. On Apple Silicon and CPU the script stays in float32 for simplicity and maximum compatibility.
- **`get_batch`** picks 32 random starting points and slices out 256-token windows. The targets are the same windows shifted by one token: Section 16's objective in two lines.
- **AdamW with two parameter groups:** matrices get weight decay, the tiny norm weights don't (shrinking a normalization scale toward zero isn't useful). The `betas=(0.9, 0.95)` setting is a common choice for transformer training.
- **Warmup then cosine:** `lr_at` ramps up for 200 steps, then glides down to a tenth of the peak.
- **Gradient clipping:** `clip_grad_norm_` scales the gradients down whenever their total size exceeds 1.0, so a single weird batch can't fling the model off a cliff. The printed `grad_norm` is one of your best health signals (Section 31).
- **Evaluation:** every 250 steps, the script averages the loss over 50 batches from each split with dropout off, and saves the checkpoint only when validation loss improves. That's **early stopping by checkpoint**: if the model starts overfitting, `ckpt.pt` still holds the best version.
- **NaN guard:** if the loss stops being a finite number, the script stops instead of wasting an hour.

**How long it takes:** depends heavily on hardware. On a recent NVIDIA GPU, a few minutes. On an Apple Silicon laptop, expect tens of minutes for 5,000 steps. On a CPU, cut `max_iters` to 1,000 and `n_layer` to 4 in `GPTConfig`, and be patient. You can stop at any time with `Ctrl+C`; `ckpt.pt` keeps the best model so far.

> [!TIP]
> **Run long jobs so they survive.** Use `python train.py | tee train.log` to keep a copy of the output, and run it inside `tmux` on a remote machine so a dropped connection doesn't kill it.

> **Try It Yourself (5 mins):** While it trains, open a second terminal and run `grep "^step" train.log` (if you used `tee`) to see just the evaluation lines. Watch the gap between train and val loss. When does it start to widen?

---

### 21. Step 4: Make It Talk (`sample.py`) and the Art of Sampling

**The goal:** load the best checkpoint and generate text, then learn the knobs that shape what comes out.

```python
"""sample.py: generate text from the trained tiny GPT."""
import argparse

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig

parser = argparse.ArgumentParser()
parser.add_argument("--prompt", default="To be, or not to be")
parser.add_argument("--tokens", type=int, default=300)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top_k", type=int, default=None)
parser.add_argument("--top_p", type=float, default=0.95)
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()

if args.seed is not None:
    torch.manual_seed(args.seed)
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

ckpt = torch.load("ckpt.pt", map_location=device, weights_only=True)
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"loaded checkpoint from step {ckpt['step']} (val loss {ckpt['val_loss']:.3f})\n")

tok = Tokenizer.from_file("data/tokenizer.json")
idx = torch.tensor([tok.encode(args.prompt).ids], dtype=torch.long, device=device)
out = model.generate(idx, args.tokens, temperature=args.temperature,
                     top_k=args.top_k, top_p=args.top_p)
print(tok.decode(out[0].tolist()))
```

```bash
python sample.py --prompt "ROMEO" --seed 1
```

Early in training you'll get something like `"the the and, of to shall"`. After a full run you'll get recognizable Shakespeare *texture*: character names in capitals, line breaks in verse, "thou" and "thee," plausible-sounding but nonsensical speeches. It won't make sense for long, because a 12M-parameter model with a 256-token window trained on 5 MB can't hold a plot. But it will clearly have learned the *shape* of the text, from nothing, on your machine. That's the moment.

#### The Sampling Knobs
At every step the model hands you a probability distribution. How you pick from it changes the output dramatically:

| Setting | What it does | Effect |
| :--- | :--- | :--- |
| `--temperature 0` | Always take the single most likely token (**greedy**) | Deterministic; often repetitive loops |
| `--temperature 0.7` | Divide logits by 0.7 before softmax: sharpen | Safer, more focused |
| `--temperature 1.0` | Sample from the model's raw distribution | The model's "true" voice |
| `--temperature 1.5` | Flatten the distribution | Creative, then chaotic |
| `--top_k 50` | Only consider the 50 most likely tokens | Cuts off the long tail of junk |
| `--top_p 0.9` | Keep the smallest set of tokens whose probabilities add up to 90% (**nucleus sampling**) | Adapts: few options when confident, many when not |

Why does the tail matter? A 4,096-way distribution has thousands of tokens with tiny probabilities. Each is individually unlikely, but together they add up, and over 300 steps you'll almost certainly sample a few of them. Top-k and top-p trim that tail. Production chat APIs expose the same knobs; now you know what they do. (Pass `--top_p 1.0` to switch nucleus filtering off.)

> **Try It Yourself (5 mins):** Use the same prompt and seed. Start with greedy decoding as a baseline, then compare three temperatures with nucleus filtering disabled.
> ```bash
> python sample.py --seed 1 --temperature 0 --top_p 1.0 --tokens 100
> python sample.py --seed 1 --temperature 0.5 --top_p 1.0 --tokens 100
> python sample.py --seed 1 --temperature 1.0 --top_p 1.0 --tokens 100
> python sample.py --seed 1 --temperature 1.6 --top_p 1.0 --tokens 100
> ```
> Compare repetition and coherence across the four samples. Greedy decoding ignores `top_p`. To isolate the effect of nucleus sampling, repeat the temperature 1.0 run with `--top_p 0.9`. What changed?

---

### 22. Step 5: Read Your Results and Run Experiments

**The goal:** learn to read a training log like a pro, and change one thing at a time.

#### Reading the Log

- **Step 0 loss near 8.3:** matches `ln(4096)`. Setup is sound.
- **Fast early drop:** the model learns frequent tokens, then common pairs, then words and short phrases. The first few hundred steps are where the loss falls fastest.
- **Train and val fall together, then separate:** at some point train loss keeps falling while val loss flattens or rises. That's **overfitting**: our roughly 1.4M training tokens get seen dozens of times over 5,000 steps (5,000 steps × 32 × 256 is about 41 million tokens), so the model starts memorizing lines instead of learning patterns. The checkpoint logic saves the best val point, so you're protected.
- **Perplexity:** a val loss of 4.5 is a perplexity of about 90: at each step the model is about as unsure as if it were choosing among 90 equally likely tokens. For a tiny model on a tiny corpus, with plays it has never seen in the validation set, that's respectable. Comparing perplexities only makes sense with the **same tokenizer and the same evaluation text**.

#### A Simple Experiment Log
Change one thing, rerun, record the best val loss. A starter table:

| Run | Change | Params | Best val loss | Notes |
| :--- | :--- | :--- | :--- | :--- |
| A | baseline | 12.2M | ? | |
| B | `dropout=0.2` | 12.2M | ? | Does the gap shrink? |
| C | `n_layer=4, n_head=4, n_embd=256` | ~4.2M | ? | Smaller: faster, worse? (`n_embd` must stay divisible by `n_head`) |
| D | `max_lr=3e-3` | 12.2M | ? | Too hot? |
| E | `block_size=128` | 12.2M | ? | Less context |

*(Edit `GPTConfig` defaults in `model.py`, or add arguments in `train.py`'s `GPTConfig(...)` call.)*

This is genuinely how research works, at every scale: form a hypothesis, change one variable, compare held-out loss. Labs do it with thousands of GPUs and tools like Weights & Biases or TensorBoard to chart runs side by side; you're doing it with a table, and the logic is identical.

#### How to Make It Much Better
In rough order of payoff: **more data** (add more public-domain authors so the model stops memorizing), **a bigger model** (once you have the data to feed it), **a longer context**, and **more steps**. Section 27 explains why data and model size must grow together.

> [!NOTE]
> **Want to go further from scratch?** Andrej Karpathy's open-source **nanoGPT** and **nanochat** repositories (and his "Let's build GPT" video) are the classic next steps: similar code, more knobs, and a path to reproducing a GPT-2-sized model on rented GPUs. Appendix C lists more.

> **Try It Yourself (20+ mins):** Run experiment B or C from the table and fill in its row. Bonus: add a second public-domain author to the corpus in `prepare.py` (concatenate the texts) and see whether the train/val gap shrinks.

---

### 23. Step 6: Fine-Tune a Real Open-Weight Model With LoRA

**The goal:** switch from "build from scratch" to what most teams actually do: take a capable pretrained model and teach it something specific, cheaply.

#### Why Fine-Tune Instead of Pretrain?
Our tiny GPT learned Shakespeare's texture from 5 MB. A modern small model was pretrained on trillions of tokens and then instruction-tuned to chat. You can't match that on a laptop, and you don't need to: you can *adapt* it with a few hundred examples.

#### LoRA in One Paragraph
Full fine-tuning updates every weight, which means storing gradients and optimizer states for all of them (Section 28's memory math). **LoRA (Low-Rank Adaptation)** freezes the original weights and adds a tiny trainable "patch" next to selected matrices: instead of learning a full `d × d` update, it learns two skinny matrices, `d × r` and `r × d`, whose product is the update. With `r = 16` and `d = 960`, that's about 31,000 trainable numbers instead of over 900,000 for that matrix. You train well under 10% of the parameters (often around 1%), memory use drops sharply, and the result is a small **adapter** file you can share or swap. Section 35 goes deeper, including QLoRA.

#### The Model and the Task
We'll use **SmolLM2-360M-Instruct** from Hugging Face: about 360 million parameters, Apache 2.0 licensed, small enough to fine-tune on a laptop. *(Newer small models appear constantly: Qwen3-0.6B, Gemma's small variants and newer SmolLM releases are good alternatives. Check each model card for the license before you use it.)*

The task, in keeping with Part 3: a **"Bard Bot"** that answers everyday tech questions correctly, but in Elizabethan English. It's a style transfer that's easy to see working. Create `chat.jsonl` with one example per line, in TRL's conversational **prompt-completion** format (splitting `prompt` and `completion` tells `SFTTrainer` to compute loss only on the assistant's reply, not the user's question—see Section 33):

```json
{"prompt": [{"role": "user", "content": "How do I undo my last git commit but keep the changes?"}], "completion": [{"role": "assistant", "content": "Hark! Speak thou `git reset --soft HEAD~1`, and thy last commit shall vanish whilst thy labours remain staged, unharmed and ready."}]}
{"prompt": [{"role": "user", "content": "What does chmod +x do?"}], "completion": [{"role": "assistant", "content": "It grants the file leave to run, good friend: `chmod +x script.sh` marketh it executable, that thou mayst summon it with `./script.sh`."}]}
{"prompt": [{"role": "user", "content": "Why is my Python import failing?"}], "completion": [{"role": "assistant", "content": "Alas, most oft the module dwelleth not in thy present environment. Activate thy virtual environment, then `pip install` the missing package, and try once more."}]}
```

Each example must sit on one line of the file (the printed version wraps them). You'll want **100 to 300 examples** for the style to stick reliably. Write some yourself (it's educational) and vary the questions. If you use another AI model to help draft examples, check that model's terms of use: some providers restrict using their outputs to train other models. Whatever you do, read the answers: the model will faithfully learn any wrong facts you feed it.

*(Just want to see the machinery run? Replace the `load_dataset` line with `load_dataset("trl-lib/Capybara", split="train[:500]")`, a small public multi-turn chat dataset in the standard `{"messages": [...]}` format used in the TRL docs.)*

#### Install and Train
```bash
uv pip install transformers peft trl datasets accelerate
```

```python
"""finetune.py: LoRA fine-tune a small open-weight chat model on chat.jsonl."""
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"   # Apache 2.0, about 360M parameters

dataset = load_dataset("json", data_files="chat.jsonl", split="train")
split = dataset.train_test_split(test_size=0.1, seed=0)

peft_config = LoraConfig(
    r=16,                         # rank of the low-rank update
    lora_alpha=32,                # scaling; alpha = 2 * r is a common starting point
    lora_dropout=0.05,
    target_modules="all-linear",  # put adapters on every linear layer
    task_type="CAUSAL_LM",
)

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
args = SFTConfig(
    output_dir="smol-lora",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,           # LoRA likes a higher LR than full fine-tuning
    lr_scheduler_type="cosine",
    warmup_steps=10,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    max_length=512,
    bf16=use_bf16,
    fp16=torch.cuda.is_available() and not use_bf16,   # native fp16 on older GPUs like T4
    report_to="none",
)

trainer = SFTTrainer(
    model=MODEL_ID,
    args=args,
    train_dataset=split["train"],
    eval_dataset=split["test"],
    peft_config=peft_config,
)
trainer.model.print_trainable_parameters()
trainer.train()
trainer.save_model("smol-lora/final")      # saves only the small adapter + tokenizer
```

```bash
python finetune.py
```
```text
trainable params: ~8M || all params: ~370M || trainable%: ~2%
{'loss': 2.1, 'grad_norm': ..., 'learning_rate': ..., 'epoch': 0.2}
...
{'eval_loss': ..., 'epoch': 3.0}
```

The first run downloads the model (under 1 GB) into your Hugging Face cache. **SFTTrainer** from the **TRL** library applies the model's chat template to each conversation, tokenizes it, wraps the model with the LoRA adapter, and runs the familiar loop: AdamW, warmup, cosine decay, gradient clipping, the lot. It's the same loop you wrote in `train.py`, with a lot of production polish.

A few settings worth understanding:

- **`learning_rate=2e-4`:** adapters start from zero and need bigger steps than full fine-tuning (which typically uses around `1e-5` to `2e-5`).
- **`num_train_epochs=3`:** small datasets need a few passes. Watch `eval_loss`: if it rises in epoch 3 while training loss keeps falling, you're overfitting, so use 2.
- **`bf16` / `fp16`:** uses native `bf16` on newer NVIDIA GPUs (Ampere and later; `including_emulation=False` avoids slow emulated bf16 or errors on T4 GPUs), falls back to `fp16` on older NVIDIA GPUs like Colab's T4, and trains in `float32` on Apple Silicon and CPU (fine for a 360M model).

#### Try It Before You Ship It
`merge.py` folds the adapter into the base weights so you have one normal model, and `chat.py` asks it a question:

```python
"""merge.py: fold the LoRA adapter into the base weights and save a normal model."""
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("smol-lora/final", dtype="auto")
merged = model.merge_and_unload()
merged.save_pretrained("smol-merged")
AutoTokenizer.from_pretrained("smol-lora/final").save_pretrained("smol-merged")
print("saved merged model to smol-merged/")
```

```python
"""chat.py: try a Hugging Face model directory (or Hub ID) from the command line."""
import sys

from transformers import pipeline

model_path = sys.argv[1] if len(sys.argv) > 1 else "smol-merged"
chat = pipeline("text-generation", model=model_path)
messages = [{"role": "user", "content": "How do I see which files changed in my git repo?"}]
reply = chat(messages, max_new_tokens=200, do_sample=True, temperature=0.7)
print(reply[0]["generated_text"][-1]["content"])
```

```bash
python merge.py
python chat.py                                          # the fine-tuned Bard Bot
python chat.py HuggingFaceTB/SmolLM2-360M-Instruct      # the original, for comparison
```

If the fine-tuned answer comes back in Elizabethan English and the original doesn't, it worked. Small models have limited knowledge, so check the technical content too: style is easy to teach, facts are not.

> **Try It Yourself (10 mins):** Train once with `r=4` and once with `r=64` (set `lora_alpha` to twice `r`). Compare `print_trainable_parameters()` output and how well the style sticks. For a narrow style task, a small rank is often enough.

---

### 24. Step 7: Quantize It and Run It Locally (GGUF, llama.cpp, Ollama)

**The goal:** turn `smol-merged/` into a single compact file that runs fast on a laptop CPU or GPU, then chat with it in two popular local runtimes.

#### Why Quantize?
The merged model stores each weight in 16 or 32 bits. **Quantization** stores weights in fewer bits (8, 5 or 4) with a shared scale for each small block of weights. A 4-bit model is roughly a quarter of the 16-bit size, loads faster, and generates faster because generation speed is mostly limited by how fast weights can be read from memory. Quality drops a little; at 4–5 bits with modern methods, usually only a little. Section 36 covers the details.

**GGUF** is the single-file format used by **llama.cpp** and the tools built on it, including **Ollama** and LM Studio. One file holds the weights, the tokenizer and the chat template.

#### Step A: Convert to GGUF
The converter is a Python script in the llama.cpp repository. It has its own requirements, so give it its own environment:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp
uv venv .venv-gguf && source .venv-gguf/bin/activate
uv pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py smol-merged --outfile bardbot-f16.gguf --outtype f16
deactivate && source .venv/bin/activate
```

#### Step B: Install llama.cpp's Tools and Quantize
On macOS or Linux with Homebrew, `brew install llama.cpp` gives you prebuilt `llama-cli`, `llama-server` and `llama-quantize` commands. Elsewhere, download a prebuilt release from the project's GitHub releases page, or build from the clone (`cmake -B build && cmake --build build --config Release`, which puts the tools in `build/bin/`).

```bash
llama-quantize bardbot-f16.gguf bardbot-Q4_K_M.gguf Q4_K_M
ls -lh bardbot-*.gguf
```
```text
-rw-r--r--  1 alex  staff   7xxM  bardbot-f16.gguf
-rw-r--r--  1 alex  staff   2xxM  bardbot-Q4_K_M.gguf
```

**Q4_K_M** is the common default: 4-bit "K-quant" with some sensitive tensors kept at higher precision ("M" for medium). Always quantize from the f16 (or bf16) file, never from an already-quantized one.

*(For a model this small, the savings are modest and quality loss is more noticeable than on big models. Try `Q8_0` too. The workflow is identical for a 7B model, where 4-bit is the difference between "fits on my laptop" and "doesn't.")*

#### Step C: Chat With llama.cpp
```bash
llama-cli -m bardbot-Q4_K_M.gguf          # interactive chat in the terminal
llama-server -m bardbot-Q4_K_M.gguf --port 8080
```

`llama-server` serves an OpenAI-compatible HTTP API (plus a simple web chat page at `http://localhost:8080`). Any tool that speaks the OpenAI chat format can talk to it:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"How do I list files, including hidden ones?"}]}' \
  | python -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
```

*(llama.cpp's command-line tools evolve quickly; if a flag has changed, `llama-cli --help` and the repository's README are the source of truth.)*

#### Step D: Package It for Ollama
**Ollama** wraps llama.cpp in a friendly model manager. Create a file named `Modelfile`:

```text
FROM ./bardbot-Q4_K_M.gguf
PARAMETER temperature 0.7
SYSTEM "You are Bard Bot. Answer technical questions accurately, in Elizabethan English."
```

```bash
ollama create bardbot -f Modelfile
ollama run bardbot "How do I check my disk space on Linux?"
ollama list
```

Ollama reads the chat template from the GGUF file for common formats. If replies look garbled or never stop, the template is the usual suspect; Ollama's Modelfile documentation shows how to set a `TEMPLATE` explicitly.

You've now done the full lifecycle: **pretrain** a model from scratch, **fine-tune** a real one, **quantize** it and **serve** it. Everything in Parts 4 and 5 is these same steps at a larger scale or with more care.

> [!TIP]
> **On a Mac, look at MLX too.** Apple's open-source MLX framework and its `mlx-lm` package can fine-tune (including LoRA) and run models efficiently on Apple Silicon, and many models are published in MLX format on Hugging Face. It's a good alternative to the PyTorch path when you're Mac-only.

> **Try It Yourself (10 mins):** Quantize the same f16 file to `Q8_0`, `Q5_K_M` and `Q4_K_M`. Ask each the same three questions with `llama-cli` and compare file size, speed (llama.cpp prints tokens per second) and answer quality. Where does it start to degrade?

---

## Part 4: How the Big Ones Are Made: Data, Scale and Compute

You've built the whole pipeline in miniature. Part 4 is about what changes when the corpus is fifteen trillion tokens instead of five megabytes and the "laptop" is thousands of GPUs. The ideas carry over; the problems get bigger and more interesting.

### 25. Data, Part 1: Sourcing, Licensing and Consent

**Why it matters:** Ask people who train models what matters most and many will say data, before architecture. It's also where the hardest legal and ethical questions live.

#### Where Pretraining Text Comes From

- **Web crawls:** the bulk of most pretraining mixes. **Common Crawl**, a nonprofit, has published regular snapshots of billions of web pages since 2008. Projects like Hugging Face's **FineWeb** (and its educational-quality subset **FineWeb-Edu**) and AI2's **Dolma** turn those raw crawls into cleaned, documented datasets.
- **Code:** public repositories, typically filtered by license. **The Stack** (from the BigCode project) is a well-known example that lets developers opt their code out.
- **Books, papers and reference works:** high quality but legally the most contested.
- **Openly licensed collections:** for example EleutherAI's **Common Pile** (2025), built only from public-domain and openly licensed text, showing you can train useful models that way.
- **Synthetic data:** text generated by other models, now a large part of many recipes, especially for math, code and post-training. Powerful, but it can pass on the generator's mistakes and biases.

#### Licensing and Consent, Honestly
The law here is unsettled and varies by country. Several lawsuits by authors, news organizations and artists against AI companies are working through the courts, and regulators (the EU AI Act, for one, now requires providers of general-purpose models to publish a summary of their training content and to respect copyright opt-outs) are adding rules. You don't need to be a lawyer, but a pro-enough builder follows a few habits:

1. **Prefer data with clear rights:** public domain, permissive licenses (CC0, CC BY, MIT, Apache), or data you own or have permission to use.
2. **Respect opt-outs:** honor `robots.txt` and AI-specific opt-out signals when crawling, and dataset opt-out requests.
3. **Read dataset cards and licenses**, including "non-commercial" or "research only" restrictions, and the terms of any model whose outputs you train on.
4. **Keep personal data out.** Filter emails, phone numbers and other identifiers; don't train on private messages, medical or customer records without a real legal basis and consent.
5. **Document everything:** where each source came from, its license, and what you filtered. You'll need it for your model card (Section 38).

> [!WARNING]
> **"It's on the internet" is not a license.** Publicly visible is not the same as free to use. When rights are unclear, leave it out or ask someone qualified. Your employer's legal team would much rather hear from you before training than after release.

> **Try It Yourself (5 mins):** Open the dataset card for FineWeb or Dolma on Hugging Face. Find: the source, the license, what filtering was done, and how someone can request removal. That's the checklist for any dataset you use.

---

### 26. Data, Part 2: Cleaning, Deduplication, Filtering, Mixtures and Contamination

**Why it matters:** Raw web text is mostly junk: navigation menus, spam, cookie banners, duplicated boilerplate, machine-translated filler. The difference between a good and a mediocre model is often the pipeline that throws most of it away.

```mermaid
flowchart LR
    A["raw crawl"] --> B["extract text from HTML"]
    B --> C["language ID"]
    C --> D["heuristic filters"]
    D --> E["deduplicate"]
    E --> F["quality classifier"]
    F --> G["PII + safety filters"]
    G --> H["decontaminate vs. benchmarks"]
    H --> I["mix + tokenize"]
```

#### The Stages

- **Extraction:** pull the main text out of HTML and drop menus, footers and ads.
- **Language identification:** fast classifiers label each document's language so you can control the mix.
- **Heuristic filters:** simple rules catch a lot. Too short, too many symbols, too many repeated lines, lines that don't end in punctuation, "lorem ipsum." Cheap and effective.
- **Deduplication:** the web is full of copies. Duplicates waste compute and encourage memorization (a model that sees the same text hundreds of times can regurgitate it word for word). **Exact dedup** uses hashes; **near-duplicate** detection uses techniques like **MinHash** to find documents that are mostly the same.
- **Quality classifiers:** a small model scores each document for how "educational" or "reference-like" it looks, and you keep the top slice. FineWeb-Edu showed this can improve benchmark results substantially for the same compute.
- **PII and safety filtering:** remove personal information and the worst content.

#### Mixtures
The final training set is a **mixture**: some percentage web, some code, some math, some books and papers, some multilingual. The proportions are tuned with small experimental runs and matter a lot: more code tends to help reasoning, too little of a language makes the model weak in it. Many recipes also **anneal** at the end of pretraining: the last stretch of training uses a higher-quality mix while the learning rate decays.

#### Benchmark Contamination
If the questions from a test set appear in your training data, the model can memorize answers, and its scores stop meaning anything. That's **contamination**, and with web-scale data it happens easily: benchmark questions get posted, discussed and copied all over the internet. Good practice:

- Search your training data for overlapping n-grams with every benchmark you report, and remove matches (**decontamination**).
- Report which benchmarks you checked.
- Treat suspiciously high scores on old, public benchmarks with skepticism, and lean on fresh or private test sets (Section 32).

> **Try It Yourself (10 mins):** Write a tiny exact-dedup filter for your Shakespeare corpus: split `data/corpus.txt` on blank lines into passages, hash each with `hashlib.sha256(p.encode()).hexdigest()`, and count how many are exact duplicates. Stage directions like "Exit." will dominate. Would you remove those?

---

### 27. Scaling Laws: Bigger, But How?

**Why it matters:** Training runs cost anywhere from thousands to hundreds of millions of dollars. Scaling laws let you predict the result before you spend the money, and they explain the shape of the whole industry.

#### The Big Finding
In 2020, Kaplan and colleagues at OpenAI showed that a language model's loss falls as a smooth **power law** as you increase parameters, data and compute: plotted on log-log axes, the curves are nearly straight lines across many orders of magnitude. Practically: you can train a series of small models, fit the line, and forecast how a model 100 times bigger will do.

#### Chinchilla and Compute-Optimal Training
The original analysis suggested spending most of a bigger budget on a bigger model. In 2022, DeepMind's "Chinchilla" paper (Hoffmann and colleagues) redid the experiments more carefully and found that **parameters and training tokens should grow roughly in proportion**. Their rule of thumb works out to **about 20 training tokens per parameter** for compute-optimal training. Their 70-billion-parameter Chinchilla, trained on 1.4 trillion tokens, beat their own much bigger Gopher (280 billion parameters) trained with similar compute on fewer tokens. Many earlier models had been oversized and undertrained.

A handy approximation ties it together: training compute is about **6 × parameters × tokens** floating-point operations (FLOPs). For a 1B-parameter model on 20B tokens, that's `6 × 1e9 × 2e10 = 1.2e20` FLOPs.

#### Why Modern Models "Overtrain"
Chinchilla optimizes for *training* cost. But a popular model is trained once and run billions of times, and a smaller model is cheaper to run. So many labs now train small models far past 20 tokens per parameter (Meta reported training Llama 3's 8B model on over 15 trillion tokens, nearly 2,000 per parameter). The loss keeps improving, just more slowly, and the result is a small model that punches above its weight. The scaling-law view helps you choose your trade-off deliberately.

#### The Limits
Scaling laws predict **loss**, not specific abilities, and some skills appear to jump suddenly at certain scales (whether that's real or an artifact of how benchmarks score is debated). High-quality text is finite, which is one reason for the push toward synthetic data, multimodal data and post-training with reinforcement learning, where compute spent *after* pretraining (and at inference time, by "thinking" longer) buys capability too.

> **Try It Yourself (5 mins):** Our tiny GPT has about 12M parameters. What's its Chinchilla-optimal token count? (About 240M.) We trained on ~41M token-reads from a 1.4M-token corpus. What does that predict about where its quality is limited: model size, or data? (Data, and you saw it as overfitting in Section 22.)

---

### 28. Compute and Memory Math

**Why it matters:** "Will it fit?" is the first question of every training or inference job. A few lines of arithmetic answer it.

#### The Hardware

- **NVIDIA data-center GPUs** (H100, H200 and the Blackwell generation such as B200) dominate training. What matters is **high-bandwidth memory** (HBM, tens to hundreds of GB per GPU), **matrix throughput in low precision**, and **interconnect**: NVLink between GPUs in a server and InfiniBand or fast Ethernet between servers.
- **Google TPUs** are custom accelerators that Google uses for Gemini and rents out on Google Cloud, typically programmed through JAX.
- **AMD Instinct** GPUs (MI300-series and later) are a growing alternative, programmed through ROCm.
- **Consumer GPUs and Apple Silicon** are great for learning, fine-tuning small models and local inference.

#### Memory for Inference
Weights only, roughly: **parameters × bytes per parameter**.

| Model | 16-bit (2 bytes) | 8-bit | 4-bit |
| :--- | :--- | :--- | :--- |
| 1B | ~2 GB | ~1 GB | ~0.5–0.7 GB |
| 8B | ~16 GB | ~8 GB | ~4.5–5 GB |
| 70B | ~140 GB | ~70 GB | ~35–40 GB |

Add room for the KV cache (Section 36), which grows with context length and the number of simultaneous users.

#### Memory for Training
Training needs far more, because besides the weights you store gradients and optimizer state. A standard accounting for mixed-precision AdamW (from the ZeRO paper) is about **16 bytes per parameter**: 2 for the bf16 weights, 2 for the gradients, and 12 for the float32 master copy of the weights plus AdamW's two running averages. Then add **activations**: the intermediate results saved during the forward pass for use in backprop, which grow with batch size × sequence length × width × layers.

```text
8B model, full fine-tune:  8e9 * 16 bytes = 128 GB   (before activations!)
8B model, LoRA:            ~16 GB frozen bf16 weights + a small adapter + activations
8B model, QLoRA:           ~5 GB 4-bit weights + adapter + activations
```

That table is why LoRA and QLoRA (Section 35) changed who gets to fine-tune.

> **Try It Yourself (3 mins):** Estimate full-training memory for our tiny GPT: 12.2M × 16 bytes. (About 200 MB.) Now for a 1B model. Which of your machines could hold each?

---

### 29. Training Tricks: Mixed Precision, Gradient Accumulation and Checkpointing

**Why it matters:** These three techniques let you train bigger models, with bigger batches, on the hardware you have.

#### Mixed Precision (bf16)
A normal float uses 32 bits. Modern accelerators run matrix math much faster on 16-bit numbers. **bfloat16 (bf16)** keeps float32's *range* (so values rarely overflow to infinity) with less *precision*. It has become the default for training LLMs on hardware that supports it. The older **fp16** format has more precision but a narrower range, so it needs **loss scaling** to stop small gradients from rounding to zero.

"Mixed" precision means keeping a float32 master copy of weights for the optimizer update while doing the heavy math in bf16. In PyTorch, `torch.autocast` handles which operations run in which precision, as in `train.py`. Labs push further with **FP8** (and newer formats with even fewer bits) on the latest GPUs, carefully.

#### Gradient Accumulation
Want a batch of 512 sequences but only 32 fit in memory? Run 16 micro-batches, call `backward()` on each (gradients add up, as Section 7 warned), and step the optimizer once. That's the `grad_accum` setting in `train.py`; dividing each loss by `grad_accum` keeps the average right. Same math as the big batch, at the cost of time.

#### Activation (Gradient) Checkpointing
Activations often dominate training memory. **Activation checkpointing** saves only some of them during the forward pass and recomputes the rest during backprop. You trade roughly a third more compute for a large memory saving. Hugging Face models enable it with `model.gradient_checkpointing_enable()`, and TRL's SFTTrainer turns it on by default.

#### Other Everyday Speedups

- **`torch.compile(model)`** fuses operations into faster kernels on supported hardware (mostly NVIDIA).
- **FlashAttention-style kernels** (used automatically by `scaled_dot_product_attention` where available) make attention faster and avoid storing the `T × T` grid.
- **Sequence packing** concatenates short examples into full-length sequences so no compute is wasted on padding.

> **Try It Yourself (5 mins):** In `train.py`, set `batch_size = 8` and `grad_accum = 4`. The effective batch is unchanged (32), memory drops, and each step takes longer. Compare the loss curve with the baseline: it should look about the same.

---

### 30. Distributed Training: Many GPUs, One Model

**Why it matters:** A frontier training run spreads one model across thousands of accelerators for weeks or months. Even fine-tuning a 70B model needs several GPUs. Knowing the four basic strategies lets you read any training report.

```mermaid
flowchart TD
    A["Too slow or too big for one GPU?"] --> B["Data parallel (DDP): copy model, split batches"]
    A --> C["FSDP / ZeRO: shard weights, grads, optimizer state"]
    A --> D["Tensor parallel: split each matrix across GPUs"]
    A --> E["Pipeline parallel: split layers into stages"]
    B --> F["Combine them: 3D/4D parallelism"]
    C --> F
    D --> F
    E --> F
```

1. **Data parallel (DDP):** every GPU holds a full copy of the model and processes different batches. After backprop, the GPUs average their gradients (an **all-reduce**) so every copy takes the same step. Simple and efficient, but every GPU must hold the whole model plus optimizer state.
2. **Sharded data parallel (FSDP, ZeRO):** like data parallel, but each GPU stores only a *slice* of the weights, gradients and optimizer state, gathering the pieces just in time for each layer. Microsoft's **DeepSpeed ZeRO** introduced the stages; PyTorch's **FSDP** is the built-in equivalent. This is the workhorse for fine-tuning and mid-size pretraining.
3. **Tensor parallel:** split individual weight matrices across GPUs, so each computes part of every matrix multiply. Needs very fast links (usually GPUs in the same server, over NVLink). Popularized by NVIDIA's Megatron-LM.
4. **Pipeline parallel:** put different layers on different GPUs and stream micro-batches through like an assembly line. Has idle "bubbles" that clever scheduling reduces.

Big runs combine all of these (plus **context parallelism** for very long sequences and **expert parallelism** for mixture-of-experts models, Section 37).

#### What It Costs
Communication is the hidden tax: GPUs spend time waiting for each other, and at scale, hardware fails regularly, so jobs checkpoint often and restart automatically. The efficiency metric to know is **MFU (model FLOPs utilization)**: the fraction of the hardware's peak math throughput you actually achieve. Well-tuned large runs often report something in the 30–50% range. For a rough cost estimate: total FLOPs (6 × params × tokens) ÷ (GPU peak FLOPs × MFU) = GPU-seconds, then multiply by the hourly rental price.

#### Using It Yourself
You don't write the communication code. `torchrun` launches one process per GPU; PyTorch's DDP and FSDP wrap your model; **Hugging Face Accelerate** and the `Trainer` turn it on with a config file; frameworks like Megatron-LM, DeepSpeed and TorchTitan handle the biggest runs. *(*The "Pro Enough" Guide to VMs, Docker & Kubernetes* covers the cluster side.)*

> **Try It Yourself (5 mins):** Estimate it: a 1B model, Chinchilla-optimal (20B tokens), on GPUs with roughly 1e15 bf16 FLOP/s peak at 40% MFU. Total FLOPs: 1.2e20. GPU-seconds: 1.2e20 / 4e14 = 300,000, about 83 GPU-hours. Multiply by a rental price you look up today. Training a small model from scratch is within reach of a well-funded hobbyist.

---

### 31. Keeping Training Healthy: Stability and Monitoring

**Why it matters:** Long training runs fail in expensive ways. Watching the right signals catches problems in minutes instead of days.

#### The Dashboard
Log these every few steps (Weights & Biases, TensorBoard, MLflow or even a CSV file):

- **Training loss** (smoothed) and **validation loss** at intervals.
- **Gradient norm** before clipping: should settle into a steady band. Sudden growth often precedes a loss spike.
- **Learning rate:** confirm the schedule is doing what you think.
- **Throughput:** tokens per second and MFU. A drop means a slow node, data-loading bottleneck or thermal throttling.
- **Sample outputs** every so often. Numbers can look fine while the model has learned to emit only newlines.

#### Loss Spikes
Sometimes the loss jumps suddenly and either recovers or diverges into NaN. Common causes: a learning rate that's too high, a batch of bad data, numerical overflow in attention logits, or an unlucky interaction with the optimizer's running averages. Standard defenses:

- **Warmup** at the start (Section 8), and a peak learning rate that isn't too greedy.
- **Gradient clipping** (max norm 1.0 is common).
- **Normalization tricks:** pre-norm, and in some models extra normalization on queries and keys (**QK-norm**) or a cap on logits.
- **Restart from the last good checkpoint**, skipping the offending batches, possibly with a lower learning rate. Large-run logbooks published by some labs describe doing exactly this many times.

> [!IMPORTANT]
> **Save checkpoints like your weekend depends on it.** Checkpoint the model, optimizer state, learning-rate schedule position, random-number state and data position, so a restart continues exactly where it left off. `train.py` saves only the model, which is fine for a 20-minute run, not for a week-long one.

> **Try It Yourself (5 mins):** In `train.py`, set `warmup_iters = 0` and `max_lr = 1e-2`, and run 300 steps. Watch the grad norm and loss. Then restore the defaults.

---

### 32. Evaluation: How Good Is It, Really?

**Why it matters:** "The loss went down" is necessary but not sufficient. Evaluation tells you whether the model is actually useful, and it's one of the hardest, least glamorous and most important parts of the job.

#### The Layers of Evaluation

1. **Held-out loss and perplexity:** cheap, smooth and great for comparing runs with the same tokenizer and data. They don't tell you if the model can do any particular task.
2. **Benchmarks:** fixed question sets with automatic scoring. Classics include **MMLU** (multiple-choice knowledge across many subjects), **HellaSwag** (commonsense sentence completion), **ARC** (grade-school science), **GSM8K** (grade-school math word problems) and **HumanEval** (writing Python functions that pass tests). Harder, newer ones include **GPQA** (graduate-level science), **SWE-bench** (fixing real GitHub issues) and many more. Tools like EleutherAI's **lm-evaluation-harness** and the UK AI Security Institute's **Inspect** run them in a standard way.
3. **Human evaluation:** people compare or rate outputs. Expensive and slow, but closest to what users experience. **LMArena** (originally Chatbot Arena) crowdsources head-to-head votes between anonymous models into a leaderboard.
4. **LLM-as-judge:** a strong model grades outputs against a rubric. Cheap and scalable, and correlates reasonably with humans, but judges have biases (they often prefer longer answers, their own style, or the first option shown). Randomize order, use clear rubrics, and spot-check with humans.
5. **Your own task evals:** the most valuable of all. Fifty to a few hundred real examples from your use case, with a clear pass/fail check, beat any leaderboard for deciding whether *your* fine-tune is better.

#### The Limits of Benchmarks

- **Saturation:** top models score near the ceiling on older benchmarks, so they stop separating good from great.
- **Contamination:** Section 26.
- **Overfitting to the test:** when a number becomes the goal, teams tune toward it (Goodhart's law). Treat any single score with suspicion.
- **Prompt sensitivity:** formatting, few-shot examples and answer extraction can swing scores by several points. Compare models only under identical settings.

> **Try It Yourself (15 mins):** Write a 20-question eval for your Bard Bot: ten technical questions where you know the right answer, scored for correctness, and ten for style ("is it Elizabethan?"). Run the base and fine-tuned models through it with `chat.py` and tally the results. Congratulations: you've built a task eval, and you've probably found that the style improved more than the facts.

---

## Part 5: After Pretraining: Post-Training, Inference and Responsibility

A freshly pretrained **base model** is a brilliant autocomplete: ask it a question and it might continue with three more questions, because that's what text on the web often does. Part 5 covers how base models become assistants, how they're served efficiently, and how to release them responsibly.

### 33. Supervised Fine-Tuning and Instruction Tuning

**Why it matters:** SFT is the step that turns "continue this document" into "answer this person," and it's the same tool you used in Section 23.

```mermaid
flowchart LR
    A["pretrained base model"] --> B["SFT: instruction and chat examples"]
    B --> C["preference tuning: RLHF or DPO"]
    C --> D["RL with verifiable rewards"]
    D --> E["safety evals + red-teaming"]
    E --> F["release: weights or API"]
```

**Supervised fine-tuning (SFT)**, also called **instruction tuning**, continues training on curated conversations: a prompt, then the ideal response, formatted with the model's chat template. Usually the loss counts only the **assistant's tokens**, so the model learns to *answer*, not to imitate users. In TRL, `completion_only_loss=True` (automatic for `prompt`/`completion` datasets like Section 23's `chat.jsonl`) works with any chat template; for multi-turn `messages` datasets, `assistant_only_loss=True` achieves the same masking but requires the tokenizer's Jinja chat template to contain `{% generation %}...{% endgeneration %}` tags (otherwise TRL raises an error).

What makes SFT data good:

- **Quality over quantity.** Research (for example the "LIMA" paper, 2023) suggested a carefully chosen thousand examples can go a long way, because SFT mostly teaches *format and behavior* the base model can already almost do.
- **Diversity:** many task types, lengths, languages and difficulty levels.
- **Correctness:** the model copies mistakes faithfully.
- **Multi-turn and tool use:** conversations with follow-ups, and examples of calling tools or functions if you want those skills.

A known risk is **catastrophic forgetting**: fine-tune hard on a narrow dataset and general abilities can degrade. LoRA, lower learning rates, fewer epochs and mixing in some general data all help.

> **Try It Yourself (5 mins):** Load SmolLM2's tokenizer and print what the chat template does to a conversation:
> ```python
> from transformers import AutoTokenizer
> tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
> msgs = [{"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello."}]
> print(tok.apply_chat_template(msgs, tokenize=False))
> ```
> Every model family's template differs. That string is exactly what the model sees during SFT.

---

### 34. Preference Learning, RL and Reasoning Models

**Why it matters:** SFT teaches the model to imitate good answers. Preference learning and reinforcement learning teach it to *prefer* better answers over worse ones, and they're behind most of the big jumps in helpfulness and reasoning since 2022.

#### RLHF: Reinforcement Learning From Human Feedback
The recipe popularized by OpenAI's InstructGPT work (2022), which led to ChatGPT:

1. Sample several answers to each prompt; have people rank them.
2. Train a **reward model** (usually an LLM with a single-number output) to predict which answer people prefer.
3. Use reinforcement learning (classically **PPO**) to update the chat model to produce answers the reward model scores highly, with a penalty (a **KL penalty**) for drifting too far from the SFT model, so it doesn't find weird loopholes.

It works, but it's complex: four models in memory, finicky hyperparameters, and **reward hacking** (the policy learns to please the reward model in ways people don't actually like, such as excessive length or flattery).

#### DPO: Direct Preference Optimization
DPO (2023) showed you can skip the separate reward model and the RL loop. Given pairs of (preferred, rejected) answers, a simple loss directly raises the probability of the preferred one relative to the rejected one, compared with a frozen reference model. It's stable, cheap and supported out of the box by TRL's `DPOTrainer`. Many open models use DPO or a variant for preference tuning.

#### RL With Verifiable Rewards and Reasoning Models
For math and code, you don't need a learned reward model: you can **check** the answer. Did the final number match? Do the unit tests pass? **Reinforcement learning with verifiable rewards (RLVR)** samples many attempts per problem and reinforces the ones that succeed. Trained this way at scale, models learn to produce long chains of intermediate reasoning, try approaches, notice mistakes and backtrack before answering. These are **reasoning models**. DeepSeek-R1 (January 2025) published its weights and a detailed description of this approach, including the **GRPO** algorithm (which compares each sample against the average of its group instead of training a separate value model), and it spread quickly through the open-model world. This "spend more compute thinking at inference time" idea is called **test-time compute** scaling.

#### AI Feedback and Constitutional Approaches
Human labels are slow and expensive, so labs increasingly use **AI feedback**: a model critiques and ranks outputs according to written principles. Anthropic's **Constitutional AI** (2022) is the best-known example: a short list of principles guides the model's self-critique and revision, and the AI-generated preferences then feed preference training (**RLAIF**). Most frontier pipelines now combine human and AI feedback.

> **Try It Yourself (5 mins):** Write five prompts and, for each, one "chosen" and one "rejected" answer as JSON lines with `prompt`, `chosen` and `rejected` fields: the preference format TRL's DPO trainer expects. Notice how hard it is to write rejected answers that are *subtly* worse. That difficulty is the whole game in preference data.

---

### 35. Efficient Fine-Tuning in Depth: LoRA and QLoRA

**Why it matters:** Parameter-efficient fine-tuning is how most people outside big labs customize models.

#### LoRA, a Closer Look
For a frozen weight matrix `W`, LoRA learns `A` (`r × d_in`) and `B` (`d_out × r`) and uses `W + (alpha / r) · B·A` in the forward pass. `B` starts at zero, so training begins exactly at the original model. The knobs:

- **`r` (rank):** capacity of the update. 8–64 is typical; narrow tasks need less.
- **`lora_alpha`:** scales the update; `alpha = r` or `2r` are common starting points.
- **`target_modules`:** which layers get adapters. Attention-only used to be common; adding the MLP layers (`"all-linear"`) usually helps.
- **Learning rate:** around `1e-4` to `2e-4`.

Adapters are small (megabytes), so you can keep one base model and many adapters for different tasks, swap them at runtime, or **merge** one into the weights for deployment, as in Section 23.

#### QLoRA
**QLoRA** (2023) loads the frozen base model in **4-bit** (a format called NF4, via the `bitsandbytes` library), trains LoRA adapters in 16-bit on top, and uses tricks like paged optimizers to survive memory spikes. That's how people fine-tune 7–8B models on a single consumer GPU and much larger models on one data-center GPU. In code it's a quantization config on the load:

```python
# First: uv pip install bitsandbytes
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

compute_dtype = (torch.bfloat16
                 if torch.cuda.is_bf16_supported(including_emulation=False)
                 else torch.float16)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,      # quantizes the quantization scales too
    bnb_4bit_compute_dtype=compute_dtype,
)
model = AutoModelForCausalLM.from_pretrained("<model-id>", quantization_config=bnb,
                                             device_map="auto")
# then pass this model and a LoraConfig to SFTTrainer exactly as in Section 23
```

Do **not** call `merge_and_unload()` directly on the 4-bit quantized model (merging into 4-bit weights introduces rounding error and can't be saved as a standard checkpoint). Instead, save the adapter, then reload the unquantized 16-bit base model to merge (which is what Section 23's `merge.py` does with `dtype="auto"`), and re-quantize for serving if needed.

QLoRA through `bitsandbytes` is best supported on NVIDIA GPUs; on Apple Silicon, plain LoRA on a smaller model (or MLX) is the practical route. Tools like **Unsloth** and **Axolotl** wrap these recipes with speed and memory optimizations if you want to go further.

#### When to Fine-Tune at All
Fine-tuning teaches **behavior and style**: formats, tone, a narrow skill, domain jargon. It's a poor way to add **facts** that change, because the model memorizes them unreliably and can't cite them. For "answer questions from our documents," start with **retrieval-augmented generation (RAG)**: search your documents and put the relevant passages in the prompt. Many real systems use both.

> **Try It Yourself (5 mins):** Compute LoRA's trainable parameters for one `4096 × 4096` matrix at `r = 16`: `16 × (4096 + 4096)`. Compare with the full matrix. (About 131,000 versus 16.8 million, under 1%.)

---

### 36. Inference: KV Cache, Quantization and Serving

**Why it matters:** Training happens once; inference happens every time anyone uses the model. Most of an LLM's lifetime cost is serving it.

#### Two Phases

1. **Prefill:** process the whole prompt in one parallel pass. Compute-heavy and fast per token.
2. **Decode:** generate one token at a time. Each step reads every weight from memory to produce a single token, so decode speed is usually limited by **memory bandwidth**, not math. That's why quantization makes generation faster.

#### The KV Cache
In our `generate` function, every new token re-runs the whole sequence through the model. Wasteful: the keys and values for earlier tokens never change. A **KV cache** stores them, so each step computes attention only for the newest token against the cached keys and values. It turns generation from quadratic into linear work per token, at the cost of memory:

```text
KV cache bytes ~ 2 (K and V) x layers x kv_heads x head_dim x context_length x bytes_per_value
```

For long contexts and many simultaneous users, the KV cache can outgrow the weights. That's why grouped-query attention (Section 13) and KV-cache quantization exist.

#### Quantization Formats

- **GGUF quant types** (llama.cpp): `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M` and others; numbers are roughly bits per weight. `Q4_K_M` and `Q5_K_M` are the popular sweet spots for local use.
- **int8 and int4 in GPU servers:** methods like **GPTQ** and **AWQ** produce 4-bit weights for GPU inference; **FP8** is common on recent data-center GPUs.
- **Rule of thumb:** larger models tolerate quantization better than small ones, and below about 4 bits quality usually drops off quickly.

#### Serving Tools
| Tool | Best for | Notes |
| :--- | :--- | :--- |
| **llama.cpp** | Laptops, CPUs, Apple Silicon, edge | GGUF; `llama-server` gives an OpenAI-compatible API |
| **Ollama** | Easiest local setup | Wraps llama.cpp; `ollama run <model>`; local REST API |
| **LM Studio** | Desktop GUI | Browse, download and chat with GGUF/MLX models |
| **vLLM** | High-throughput GPU serving | **PagedAttention** for KV memory, continuous batching; `vllm serve <model>` |
| **SGLang, TensorRT-LLM** | Production GPU serving | Actively maintained alternatives with different strengths *(Hugging Face's older TGI was archived in early 2026 in favor of vLLM and SGLang)* |

The two big ideas behind vLLM-style servers: **continuous batching** (new requests join the running batch as soon as others finish, instead of waiting for the whole batch) and **paged KV memory** (allocating cache in small blocks like an operating system's virtual memory, so little is wasted). Other speedups you'll see: **speculative decoding** (a small draft model guesses several tokens and the big model verifies them in one pass) and **prefix caching** (reusing the KV cache for a shared system prompt).

> **Try It Yourself (10 mins):** Add a KV cache to the tiny GPT? That's a real project. A quicker one: time `sample.py` generating 50 versus 250 tokens and notice that later tokens get slower as the context grows, since our `generate` recomputes everything each step. Then compare against `llama-cli`, which uses a KV cache.

---

### 37. Architecture Variants: Mixture-of-Experts, Long Context and Multimodal

**Why it matters:** The decoder-only transformer is the base; these are the extensions you'll see in nearly every new model card.

#### Mixture-of-Experts (MoE)
Replace each MLP with many smaller "expert" MLPs and a **router** that sends each token to just a few of them (for example 2 of 8, or 8 of a few hundred). The model has a huge **total** parameter count but a small **active** count per token, so it has the knowledge capacity of a big model with the per-token compute of a small one. Mixtral 8x7B (2023) popularized open MoE models; DeepSeek-V3, Qwen's MoE models and many others followed. The catches: all experts must still fit in memory, the router must keep experts evenly used (an auxiliary **load-balancing loss** helps), and training and serving across GPUs need **expert parallelism**.

#### Long Context
Context windows grew from 2k tokens to 128k and beyond. The ingredients: efficient attention kernels, RoPE scaling (Section 15), training on long documents late in the run, and sometimes **sliding-window** or other sparse attention in some layers. A long window is not the same as using it well: test retrieval from the middle of long inputs ("needle in a haystack" tests and harder successors), and remember the KV-cache cost grows with every token.

Alternatives to attention, like **state-space models** (Mamba and relatives), process sequences with fixed-size memory, and several recent models are **hybrids** that mix a few attention layers with these cheaper layers.

#### Multimodal Models
To handle images, a **vision encoder** (often a vision transformer) turns an image into a grid of vectors, a small projection maps them into the LLM's embedding space, and they're fed in alongside text tokens. The transformer doesn't care that some "tokens" came from pixels. Audio works similarly. Some models are trained on mixed modalities from the start; others bolt an encoder onto a pretrained LLM and fine-tune.

> **Try It Yourself (3 mins):** A mixture-of-experts model has 30B total parameters and 3B active. Estimate its 4-bit memory footprint (all 30B must be loaded: about 15–17 GB) and how its per-token compute compares with a dense 3B model (about the same). That trade is why MoE is popular for local use when you have the RAM.

---

### 38. Safety, Alignment and Responsible Release

**Why it matters:** A model you release, even a small one, will be used in ways you didn't plan. Responsible builders think about that before release, not after.

#### What Can Go Wrong

- **Harmful assistance:** detailed help with weapons, malware or other serious harm.
- **Hallucination:** confident falsehoods, especially in medical, legal and financial contexts.
- **Bias and unfairness** absorbed from training data.
- **Privacy leaks:** regurgitating personal data or memorized text.
- **Prompt injection and misuse in agents:** instructions hidden in documents or web pages that hijack a model with tool access.
- **Jailbreaks:** prompts that get around safety training.

#### Practices That Help

- **Alignment training:** SFT and preference data that teach the model to be helpful *and* to decline genuinely harmful requests without being preachy about harmless ones. Over-refusal is a failure too.
- **Red-teaming:** people (and automated tools) actively try to make the model misbehave before release, across risk areas, with the findings feeding back into training and filters.
- **Evaluations for dangerous capabilities**, scaled to how capable the model is. Frontier labs publish frameworks for this; for a small fine-tune, a focused misuse test set for your domain is the proportionate version.
- **System-level safeguards:** input and output classifiers, rate limits, monitoring and human review where stakes are high. Safety isn't only in the weights.
- **Model-artifact and supply-chain safety:** PyTorch `.pt`/`.bin` checkpoints use Python `pickle`, which can execute arbitrary code on load if `weights_only=False`. Always pass `weights_only=True` to `torch.load`, prefer **Safetensors** (`.safetensors`, a safe tensor-only weight format) when downloading or sharing weights, and treat `trust_remote_code=True` on Hub models as running untrusted code—inspect the repository's Python files before enabling it.

#### Model Cards and Licenses
A **model card** (a README for a model, a convention dating back to a 2018 research paper) should say what the model is for, what it isn't for, the training data and its licenses, evaluation results, known limitations and risks, and contact information. Hugging Face model pages *are* model cards; fill them in properly.

Pick a license deliberately, and respect the base model's license when you fine-tune:

- **Permissive** (Apache 2.0, MIT): use, modify and redistribute broadly, including commercially.
- **Custom community licenses** (for example Meta's Llama licenses, Google's Gemma terms): downloadable weights with conditions such as acceptable-use policies, attribution or naming requirements. Not "open source" in the OSI sense.
- **Responsible AI licenses (RAIL)**: permissive use with behavioral restrictions.
- **Non-commercial / research-only:** read carefully before building a product.

Your fine-tune is usually a derivative of the base model, so the base license's conditions travel with it.

> [!CAUTION]
> **Releasing weights is irreversible.** Once weights are public, you can't patch or recall them. Before publishing a fine-tune, run your misuse tests, write the model card, and make sure you have the rights to the training data.

> **Try It Yourself (10 mins):** Write a model card for Bard Bot: intended use (playful tech Q&A), out-of-scope uses (anything where wrong technical advice could cause damage), base model and license (SmolLM2-360M-Instruct, Apache 2.0), training data (your examples, and who wrote them), evaluation (your 20-question eval from Section 32), and limitations.

---

### 39. Something Broke, Now What? The LLM Troubleshooting Playbook

When training or fine-tuning misbehaves, don't change five things at once. Find your symptom, check the likely causes in order, change one thing, rerun.

#### Loss Isn't Going Down

1. **Check the starting loss.** It should be near `ln(vocab_size)`. Far above means bad initialization or a scaling bug; exactly `0.0` means the targets are leaking into the inputs (a broken shift or a missing causal mask).
2. **Learning rate:** too low crawls, too high bounces. Try 3× up and 3× down.
3. **Is the optimizer stepping?** Missing `opt.step()`, missing `zero_grad()`, or parameters accidentally frozen (`requires_grad=False`). Print `sum(p.numel() for p in model.parameters() if p.requires_grad)`.
4. **Overfit one batch:** train repeatedly on a single batch. The loss should go near zero. If it can't, the bug is in the model or loss, not the data.
5. **Look at the data:** decode a batch back to text and read it. Empty strings, all padding, or garbled encoding are common.

#### NaN or Inf Loss

- Lower the learning rate, add or lengthen warmup, keep gradient clipping on.
- Using fp16? Switch to bf16, or make sure loss scaling is on.
- Look for `log(0)`, division by zero, or a mask that sets *every* position to `-inf` (a row of all `-inf` makes softmax return NaN).
- Find the step where it broke and inspect that batch.

#### Out of Memory (OOM)
In order of least pain: smaller micro-batch with more gradient accumulation; shorter sequence length; activation checkpointing; bf16; LoRA instead of full fine-tuning; QLoRA; a smaller model; FSDP across more GPUs. Also make sure evaluation runs under `torch.no_grad()`, and that you're not keeping losses as tensors in a list (`losses.append(loss)` keeps the whole graph alive; use `loss.item()`).

#### Overfitting
Validation loss rises while training loss keeps falling. Get more (and more varied) data, train for fewer steps or epochs, add dropout (for small models), use weight decay, use a smaller model or lower LoRA rank, and stop at the best validation checkpoint. For fine-tunes, check that the eval set isn't a near-copy of training examples.

#### Gibberish or Weird Samples

- **Forgot `model.eval()`** before generating (dropout still on).
- **Tokenizer mismatch:** sampling with a different tokenizer than training. Always load the tokenizer saved with the model.
- **Wrong chat template** for a fine-tuned model: the model was trained on one format and you're prompting with another. Use `apply_chat_template`; check the GGUF's template in Ollama.
- **Never stops:** the end-of-turn token wasn't in the training examples or isn't set as a stop token.
- **Repetition loops:** greedy decoding or very low temperature; raise temperature slightly or add a repetition penalty.
- **Undertrained:** sometimes the answer is just "train longer."

#### Training Is Slow

- **Confirm the device:** print it. Training on `cpu` by accident is the classic.
- **Data loading:** if the GPU is idle between steps (check `nvidia-smi` or Activity Monitor), your batch preparation is the bottleneck. Pre-tokenize, use memory-mapped files, use `DataLoader` workers.
- **Use bf16, `torch.compile` and fused attention** on supported GPUs.
- **Avoid needless syncs:** calling `.item()` or printing every step forces the CPU to wait for the GPU. Log every N steps.
- **Batch size too small** to keep the GPU busy: raise it until memory is nearly full.

> [!TIP]
> **The golden rule for ML debugging: make it small and make it fail fast.** A tiny model, a tiny dataset and a hundred steps reproduce most bugs in seconds. Fix it there, then scale up. And when an AI assistant suggests a fix, make sure you can explain *why* it should work before you burn GPU hours on it.

> **Try It Yourself (10 mins):** Break `model.py` on purpose by deleting `is_causal=True` from the attention call, then train for 200 steps. The loss collapses toward zero suspiciously fast, and samples are garbage. You've just reproduced the "targets leaking into inputs" bug. Put it back.

---

## Appendix A: The "Pro Enough" LLM Cheat Sheet

Grouped by job. The section number tells you where the full story lives.

### Setup and Sanity Checks
| Task | Command / code | Notes |
| :--- | :--- | :--- |
| New project env | `uv venv --python 3.12 && source .venv/bin/activate` | Section 3 |
| Install basics | `uv pip install torch numpy tokenizers` | Add `transformers peft trl datasets accelerate` for fine-tuning |
| Pick a device | `"cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"` | Every script |
| Expected starting loss | `math.log(vocab_size)` | Section 5 |
| Count parameters | `sum(p.numel() for p in model.parameters())` | Section 7 |
| GPU memory in use (NVIDIA) | `nvidia-smi` | Watch utilization too |

### PyTorch Everyday
| Task | Code | Notes |
| :--- | :--- | :--- |
| Training step | `loss.backward(); opt.step(); opt.zero_grad()` | Section 8 |
| Clip gradients | `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` | Section 20 |
| No-grad evaluation | `with torch.no_grad():` + `model.eval()` | Section 7 |
| Fused causal attention | `F.scaled_dot_product_attention(q, k, v, is_causal=True)` | Section 13 |
| bf16 autocast | `with torch.autocast("cuda", dtype=torch.bfloat16):` | Section 29 |
| Save / load | `torch.save(sd, "ckpt.pt")` / `model.load_state_dict(torch.load(..., weights_only=True))` | Section 20; prefer `.safetensors` when sharing |
| Compile for speed | `model = torch.compile(model)` | Mostly NVIDIA |

### Tokenizers
| Task | Code | Notes |
| :--- | :--- | :--- |
| Train BPE | `Tokenizer(models.BPE())` + `trainers.BpeTrainer(vocab_size=...)` | Section 10 |
| Encode / decode | `tok.encode(s).ids` / `tok.decode(ids)` | Round-trip test |
| Chat template | `tok.apply_chat_template(msgs, tokenize=False)` | Section 33 |

### Tiny GPT Project
| Task | Command | Notes |
| :--- | :--- | :--- |
| Prepare data | `python prepare.py` | Section 18 |
| Train | `python train.py` | Section 20; pipe through `tee train.log` to keep a log |
| Sample | `python sample.py --prompt "ROMEO" --temperature 0.8` | Section 21 |
| Greedy | `--temperature 0` | Deterministic |

### Fine-Tune, Quantize, Serve
| Task | Command | Notes |
| :--- | :--- | :--- |
| LoRA SFT | `SFTTrainer(model=..., peft_config=LoraConfig(...))` | Section 23 |
| Merge adapter | `AutoPeftModelForCausalLM.from_pretrained(dir).merge_and_unload()` | Section 23 |
| HF to GGUF | `python llama.cpp/convert_hf_to_gguf.py model_dir --outfile m-f16.gguf --outtype f16` | Section 24 |
| Quantize | `llama-quantize m-f16.gguf m-Q4_K_M.gguf Q4_K_M` | From f16 only |
| Chat locally | `llama-cli -m m-Q4_K_M.gguf` | Section 24 |
| OpenAI-style API | `llama-server -m m.gguf --port 8080` | `/v1/chat/completions` |
| Ollama import | `ollama create name -f Modelfile` (with `FROM ./m.gguf`) | Section 24 |
| GPU serving | `vllm serve <model-id>` | Section 36 |

### Rules of Thumb
| Question | Rule | Section |
| :--- | :--- | :--- |
| Params per block | `~12 × width²` | 16 |
| Training FLOPs | `~6 × params × tokens` | 27 |
| Compute-optimal tokens | `~20 × params` (Chinchilla) | 27 |
| Inference memory | `params × bytes per param` + KV cache | 28 |
| Full training memory | `~16 bytes per param` + activations | 28 |
| LoRA learning rate | `~1e-4` to `2e-4` | 35 |
| Local quant sweet spot | `Q4_K_M` / `Q5_K_M` | 36 |

---

## Appendix B: The "Pro Enough" Glossary

Every term, acronym and tool in this guide, in plain English.

### A

- **Accelerate (Hugging Face):** A library that runs the same PyTorch training code on one GPU, many GPUs or mixed precision with minimal changes.
- **Activation:** An intermediate value computed during the forward pass; many are saved for backprop.
- **Activation Checkpointing:** Saving fewer activations and recomputing the rest during backprop to save memory.
- **Adam / AdamW:** Adaptive optimizers that keep running averages of gradients; AdamW adds decoupled weight decay. The default for transformers.
- **Adapter:** A small set of trainable weights added to a frozen model, such as a LoRA adapter.
- **Alignment:** Training a model to behave as intended: helpful, honest and harmless.
- **All-Reduce:** A communication step where GPUs combine (for example, average) their values so all end up with the result.
- **Apple Silicon / MPS (Metal Performance Shaders):** Apple's M-series chips; PyTorch uses them through the `mps` backend.
- **Attention:** The mechanism that lets each token weigh and mix information from other tokens.
- **Autograd:** PyTorch's automatic differentiation system that computes gradients.
- **Autoregressive:** Generating one token at a time, each conditioned on the previous ones.
- **AWQ / GPTQ:** Methods for quantizing model weights to about 4 bits for GPU inference.
- **Axolotl:** An open-source tool for configuring and running fine-tuning jobs.

### B

- **Backpropagation (Backprop):** Applying the chain rule backward through the network to get every parameter's gradient.
- **Base Model:** A pretrained model before instruction tuning; continues text rather than following instructions.
- **Batch:** A group of examples processed together in one step.
- **Benchmark:** A fixed test set with automatic scoring, such as MMLU, HellaSwag, ARC, GSM8K, HumanEval, GPQA or SWE-bench.
- **BERT (Bidirectional Encoder Representations from Transformers):** Google's 2018 encoder-only model trained to fill in blanks.
- **bf16 (bfloat16):** A 16-bit float format with float32's range; the default for LLM training.
- **bitsandbytes:** A library providing 8-bit and 4-bit quantization for PyTorch, used by QLoRA.
- **BPE (Byte-Pair Encoding):** A tokenizer algorithm that repeatedly merges the most frequent adjacent token pair.
- **Buffer:** A tensor stored in a PyTorch module that moves with it but isn't trained.

### C

- **Catastrophic Forgetting:** Losing general abilities after fine-tuning hard on narrow data.
- **Causal Mask:** Blocking attention to future positions so a token can only see its past.
- **Chain Rule:** The calculus rule that lets gradients be multiplied through a chain of operations.
- **Chat Template:** The model-specific format that turns a list of messages into the exact tokens the model was trained on.
- **ChatML:** A chat format using `<|im_start|>` and `<|im_end|>` markers.
- **Checkpoint:** A saved snapshot of model (and ideally optimizer) state.
- **Chinchilla:** DeepMind's 2022 scaling study; source of the "about 20 tokens per parameter" rule.
- **Common Crawl:** A nonprofit's free, regular snapshots of the web.
- **Common Pile:** EleutherAI's dataset of public-domain and openly licensed text.
- **Constitutional AI:** Anthropic's approach of using written principles to guide AI-generated feedback.
- **Contamination:** Test data leaking into training data, inflating benchmark scores.
- **Context Window (Context Length, Block Size):** The maximum number of tokens a model processes at once.
- **Continuous Batching:** Adding and removing requests from a running inference batch as they arrive and finish.
- **Cosine Similarity:** A dot product of two vectors divided by their lengths; measures direction only.
- **Cosine Schedule:** A learning rate that decays along a cosine curve.
- **Cross-Entropy Loss:** The negative log of the probability assigned to the correct token, averaged.
- **CUDA (Compute Unified Device Architecture):** NVIDIA's GPU computing platform; PyTorch's `cuda` device.

### D

- **Data Parallel (DDP, Distributed Data Parallel):** Each GPU holds a full model copy and processes different data.
- **Decoder-Only:** A transformer with only causal (masked) attention layers, like GPT.
- **Deduplication:** Removing exact and near-duplicate documents from training data.
- **DeepSpeed:** Microsoft's library for large-scale training, including ZeRO.
- **Dolma:** AI2's open pretraining dataset.
- **Dot Product:** Multiply two vectors element-wise and sum; measures agreement.
- **DPO (Direct Preference Optimization):** Training directly on preferred/rejected answer pairs without a separate reward model.
- **Dropout:** Randomly zeroing values during training to reduce overfitting.

### E

- **Embedding:** A learned vector representing a token (or a sentence, for embedding models).
- **Encoder:** A transformer stack with unmasked attention that reads a whole input, like BERT.
- **Epoch:** One pass over the whole training set.
- **EU AI Act:** European Union regulation that includes obligations for general-purpose AI model providers.
- **Expert Parallelism:** Placing different MoE experts on different GPUs.

### F

- **FineWeb / FineWeb-Edu:** Hugging Face's cleaned web datasets; FineWeb-Edu keeps educational-quality pages.
- **Fine-Tuning:** Continuing training of a pretrained model on new data.
- **FlashAttention:** Fast attention kernels that avoid storing the full attention grid.
- **FLOPs (Floating-Point Operations):** A count of arithmetic operations; FLOP/s is a rate.
- **FP8 / fp16:** 8-bit and 16-bit float formats; fp16 has less range than bf16 and needs loss scaling.
- **FSDP (Fully Sharded Data Parallel):** PyTorch's way of sharding weights, gradients and optimizer state across GPUs.

### G

- **GELU (Gaussian Error Linear Unit):** A smooth activation function.
- **GGUF:** The single-file model format of llama.cpp, holding weights, tokenizer and metadata.
- **GPT (Generative Pre-trained Transformer):** OpenAI's decoder-only model family; also the generic name for the architecture.
- **GPU (Graphics Processing Unit):** A massively parallel processor used for neural network math.
- **Gradient:** How much the loss changes when a parameter changes slightly; points uphill.
- **Gradient Accumulation:** Summing gradients over several micro-batches before one optimizer step.
- **Gradient Clipping:** Scaling gradients down when their total norm exceeds a limit.
- **Gradient Descent:** Repeatedly stepping parameters against the gradient.
- **Greedy Decoding:** Always picking the most likely next token.
- **GRPO (Group Relative Policy Optimization):** An RL algorithm that scores each sample against its group's average, used for DeepSeek-R1.
- **GQA (Grouped-Query Attention) / MQA (Multi-Query Attention):** Query heads share key/value heads to shrink the KV cache.

### H

- **Hallucination:** A fluent but false or unsupported output.
- **HBM (High-Bandwidth Memory):** The fast memory stacked on data-center GPUs.
- **Head (Attention Head):** One of several parallel attention operations in a layer.
- **Hugging Face Hub:** The main website for sharing models, datasets and demos.
- **Hyperparameter:** A setting you choose, such as learning rate or batch size, rather than one the model learns.

### I

- **Induction Head:** An attention circuit that finds an earlier occurrence of the current token and copies what followed it.
- **Inference:** Running a trained model to produce outputs.
- **Inspect:** The UK AI Security Institute's open-source framework for running evaluations.
- **Instruction Tuning:** SFT on instruction-response examples so a model follows requests.
- **Interpretability (Mechanistic):** Research into the internal circuits that produce a model's behavior.

### J

- **JAX:** Google's numerical computing library, often used with TPUs.
- **JSONL (JSON Lines):** A file with one JSON object per line; common for datasets.

### K

- **KL Penalty:** A term in RLHF that keeps the tuned model close to its starting point.
- **KV Cache:** Stored keys and values from earlier tokens, reused during generation.

### L

- **Layer:** One transformation step in a network, such as a linear layer or a transformer block.
- **LayerNorm:** Normalizes each vector to zero mean and unit variance, with learned scale and shift.
- **Learning Rate:** The step size for parameter updates.
- **Linear Layer:** A learned matrix multiply plus optional bias (`nn.Linear`).
- **llama.cpp:** A C/C++ engine for running LLMs efficiently on CPUs, GPUs and Apple Silicon.
- **LLM (Large Language Model):** A large neural network trained to predict text.
- **LLM-as-Judge:** Using a model to grade other models' outputs.
- **lm-evaluation-harness:** EleutherAI's tool for running standard benchmarks.
- **LMArena:** A crowdsourced leaderboard built from head-to-head human votes (formerly Chatbot Arena).
- **Logits:** Raw, unnormalized scores before softmax.
- **LoRA (Low-Rank Adaptation):** Fine-tuning by training small low-rank matrices beside frozen weights.
- **Loss:** A number measuring how wrong the model is; training minimizes it.
- **LSTM (Long Short-Term Memory):** A recurrent network design with gates to retain information longer.

### M

- **Matrix Multiply (matmul):** Many dot products at once; the core operation of neural networks.
- **Megatron-LM:** NVIDIA's framework for large-scale tensor and pipeline parallel training.
- **MFU (Model FLOPs Utilization):** Achieved training FLOP/s divided by hardware peak.
- **MinHash:** A technique for quickly estimating document similarity, used for near-duplicate removal.
- **Mixed Precision:** Doing most math in 16-bit while keeping key values in 32-bit.
- **Mixture:** The proportions of different data sources in a training set.
- **MLP (Multi-Layer Perceptron) / Feed-Forward Layer:** The per-token expand-activate-project network in each block.
- **MLX / mlx-lm:** Apple's machine learning framework for Apple Silicon, and its LLM package.
- **Model Card:** Documentation of a model's purpose, data, evaluations, limitations and license.
- **MoE (Mixture-of-Experts):** Layers with many expert MLPs and a router that activates a few per token.
- **Momentum:** A running average of gradients that smooths updates.

### N

- **N-gram:** A sequence of N words or tokens; n-gram models predict from counts.
- **nanoGPT / nanochat:** Andrej Karpathy's minimal open-source GPT training repositories.
- **NaN (Not a Number):** An invalid float value; in training, a sign of numerical blow-up.
- **Next-Token Prediction (Causal Language Modeling):** The pretraining objective of GPT-style models.
- **NF4 (4-bit NormalFloat):** The 4-bit weight format used by QLoRA.
- **Nucleus Sampling (Top-p):** Sampling from the smallest set of tokens whose probabilities sum to p.
- **NVLink / InfiniBand:** Fast links between GPUs in a server and between servers.

### O

- **Ollama:** A tool for downloading, managing and running local models, built on llama.cpp.
- **Open Weight:** Model weights you can download, possibly under license conditions.
- **Optimizer:** The algorithm that updates parameters from gradients.
- **Overfitting:** Learning the training data too specifically, so validation performance worsens.

### P

- **PagedAttention:** vLLM's block-based KV-cache memory management.
- **Parameter (Weight):** A learned number inside the model.
- **PEFT (Parameter-Efficient Fine-Tuning):** Methods like LoRA that train a small fraction of parameters; also Hugging Face's library of them.
- **Perplexity:** `e^loss`; the effective number of choices the model is unsure between.
- **PII (Personally Identifiable Information):** Data that identifies a person, such as emails or phone numbers.
- **Pipeline Parallel:** Splitting a model's layers across GPUs as stages.
- **Post-Training:** Everything after pretraining: SFT, preference tuning, RL and safety work.
- **PPO (Proximal Policy Optimization):** The RL algorithm classically used in RLHF.
- **Pre-Norm / Post-Norm:** Normalizing before or after each sub-layer; pre-norm is standard now.
- **Prefill / Decode:** Processing the prompt in parallel, then generating tokens one by one.
- **Pretraining:** Training from scratch on a large general corpus.
- **Prompt Injection:** Malicious instructions hidden in content a model reads.
- **PyTorch:** The dominant deep learning framework for LLM work.

### Q

- **QK-Norm:** Normalizing queries and keys to stabilize attention.
- **QLoRA:** LoRA on top of a 4-bit quantized frozen base model.
- **Quantization:** Storing weights (or activations) in fewer bits; `Q4_K_M`, `Q5_K_M` and `Q8_0` are GGUF types.
- **Query, Key, Value (Q, K, V):** The three projections attention uses: what I'm looking for, what I offer, what I hand over.

### R

- **RAG (Retrieval-Augmented Generation):** Searching documents and adding relevant passages to the prompt.
- **Reasoning Model:** A model trained (often with RL) to produce long intermediate reasoning before answering.
- **Red-Teaming:** Deliberately trying to make a model misbehave to find problems before release.
- **Residual Connection / Residual Stream:** Adding each layer's output to its input; the running vector those additions build.
- **Reward Hacking:** A policy exploiting flaws in its reward signal.
- **Reward Model:** A model trained to score outputs by predicted human preference.
- **RLHF / RLAIF:** Reinforcement learning from human feedback / from AI feedback.
- **RLVR (RL with Verifiable Rewards):** RL where answers are checked automatically, as in math and code.
- **RMSNorm (Root-Mean-Square Normalization):** Scaling each vector by its root-mean-square; simpler than LayerNorm.
- **RNN (Recurrent Neural Network):** A network that processes sequences step by step with a hidden state.
- **ROCm:** AMD's GPU computing platform.
- **RoPE (Rotary Position Embedding):** Encoding position by rotating query and key vectors.

### S

- **Safetensors:** Hugging Face's fast, zero-code-execution file format for storing model weights safely (unlike Python `pickle` checkpoints).
- **Sampling:** Choosing the next token at random according to the model's probabilities.
- **Scaled Dot-Product Attention:** Attention with scores divided by the square root of the head dimension.
- **Scaling Laws:** Predictable power-law relationships between loss and model size, data and compute.
- **SentencePiece:** Google's tokenizer library supporting BPE and Unigram.
- **Sequence Packing:** Concatenating short examples to fill each training sequence.
- **SFT (Supervised Fine-Tuning):** Training on example prompts and ideal responses.
- **SFTTrainer / DPOTrainer:** TRL's trainers for supervised fine-tuning and DPO.
- **Sliding-Window Attention:** Attention limited to a fixed number of recent tokens.
- **Softmax:** Turns logits into probabilities that sum to 1.
- **Special Tokens:** Reserved tokens for control, such as end-of-text or chat role markers.
- **Speculative Decoding:** A small model drafts tokens that a large model verifies in one pass.
- **State-Space Model (Mamba):** A sequence model with fixed-size memory, an alternative or complement to attention.
- **SwiGLU:** A gated MLP variant used in many modern LLMs.
- **Synthetic Data:** Training data generated by models.

### T

- **Temperature:** Divides logits before softmax; lower is more focused, higher more random.
- **Tensor:** A multi-dimensional array, the basic data type in PyTorch.
- **Tensor Parallel:** Splitting individual weight matrices across GPUs.
- **Test-Time Compute:** Spending more computation at inference (for example, longer reasoning) to improve answers.
- **The Stack:** The BigCode project's dataset of permissively licensed source code.
- **tiktoken:** OpenAI's fast BPE tokenizer library.
- **Token:** A unit of text (often part of a word) that the model reads and writes.
- **Tokenizer:** The component that converts text to token IDs and back; `tokenizers` is Hugging Face's library.
- **Top-k Sampling:** Sampling only among the k most likely tokens.
- **TPU (Tensor Processing Unit):** Google's custom machine learning accelerator.
- **Transformer:** The attention-based architecture from 2017 behind modern LLMs.
- **transformers (library):** Hugging Face's library of model implementations and training utilities.
- **TRL (Transformer Reinforcement Learning):** Hugging Face's library for SFT, DPO, GRPO and other post-training.

### U

- **Unigram:** A tokenizer algorithm (in SentencePiece) that prunes a large vocabulary down by likelihood.
- **Unsloth:** An open-source library that speeds up and slims down fine-tuning.
- **uv:** A fast Python package and environment manager.

### V

- **Validation Set (Held-Out Data):** Data kept out of training to measure generalization.
- **Vector:** A list of numbers representing a point or direction.
- **Vision Encoder:** The part of a multimodal model that turns images into vectors.
- **vLLM:** A high-throughput open-source LLM serving engine.
- **Vocabulary:** The set of tokens a tokenizer can produce.

### W

- **Warmup:** Gradually raising the learning rate at the start of training.
- **Weight Decay:** Shrinking weights slightly each step to discourage large values.
- **Weight Tying:** Sharing one matrix between the embedding table and the output layer.
- **word2vec:** A 2013 method for learning word embeddings.

### Z

- **ZeRO (Zero Redundancy Optimizer):** DeepSpeed's technique for sharding optimizer state, gradients and weights across GPUs.

---

## Appendix C: Where to Learn More

### Books Worth Putting on Your Shelf

- ***Build a Large Language Model (From Scratch)* (Sebastian Raschka, Manning):** A step-by-step book-length version of Part 3, in PyTorch.
- ***Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst, O'Reilly):** Beautifully illustrated tour of how LLMs work and how to use them.
- ***Natural Language Processing with Transformers* (Lewis Tunstall, Leandro von Werra & Thomas Wolf, O'Reilly):** The Hugging Face team's practical guide to the library ecosystem.
- ***AI Engineering* (Chip Huyen, O'Reilly):** Building real products on top of foundation models: evaluation, RAG, fine-tuning and serving.
- ***Deep Learning with PyTorch* (Eli Stevens, Luca Antiga & Thomas Viehmann, Manning):** Solid PyTorch fundamentals.
- ***Understanding Deep Learning* (Simon J. D. Prince, MIT Press):** Modern, clear theory with great figures; free PDF from the author's site.
- ***Deep Learning* (Goodfellow, Bengio & Courville, MIT Press):** The classic textbook, free to read online.
- ***Dive into Deep Learning* (d2l.ai):** Free, interactive textbook with runnable code.

### Official Docs

- **PyTorch tutorials and docs (`pytorch.org`):** Start with the "Learn the Basics" tutorials.
- **Hugging Face docs (`huggingface.co/docs`):** transformers, tokenizers, datasets, PEFT and TRL.
- **llama.cpp and Ollama repositories and docs:** The README and `docs/` folders are the source of truth for flags and formats.
- **vLLM docs (`docs.vllm.ai`):** Serving models on GPUs.

### Courses and Videos

- **Andrej Karpathy, "Neural Networks: Zero to Hero" (YouTube):** Builds backprop, a bigram model and a GPT from scratch. The single best companion to this guide.
- **3Blue1Brown, neural networks and transformers series (YouTube):** Gorgeous visual intuition for gradients and attention.
- **Stanford CS336, "Language Modeling from Scratch":** Course materials and lectures that go deep on every stage of building an LLM.
- **Hugging Face LLM Course and smol-course:** Free, hands-on courses on using and fine-tuning models.
- **fast.ai "Practical Deep Learning for Coders":** Top-down, code-first deep learning.

### Sites, Papers and Communities

- **The Illustrated Transformer (Jay Alammar's blog):** The famous visual walkthrough of attention.
- **Hugging Face "Ultra-Scale Playbook":** A free, detailed guide to distributed training.
- **arXiv and Hugging Face Papers:** Where new research appears; read the abstract, figures and conclusion first.
- **r/LocalLLaMA:** The busiest community for running and fine-tuning open models locally.
- **EleutherAI and Hugging Face Discord servers:** Friendly places to ask questions and find projects.

### Hands-On Labs and Practice

- **Google Colab and Kaggle Notebooks:** Free GPU time for experiments.
- **nanoGPT, nanochat and modded-nanogpt (GitHub):** Read, run and modify real minimal training code; modded-nanogpt is a community speedrun of GPT-2-scale training.
- **Hugging Face Spaces:** Publish small demos of your models.

### One Final Rule of Being "Pro Enough"
Start small, measure everything, change one thing at a time, and read the outputs, not just the numbers. That's how a 12M-parameter Shakespeare bot and a frontier model are both built.
