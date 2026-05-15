# 🚀 Learn GPU Programming by Building an Image Filter Engine

> A hands-on, project-based introduction to GPU programming using Python, CUDA, and Google Colab. No prior GPU experience required — just curiosity and some Python.

By the end of this project, you'll understand how GPUs work, why they're fast, and you'll have written real CUDA kernels — in Python, and in C.

---

## 🎯 What you'll build

A progressively-faster image processing library. The same operation (grayscale, blur, edge detection) implemented six different ways, so you can *see and measure* how each GPU concept makes things faster.

The final stage is a **real-time webcam filter** running edge detection at 30+ FPS on the GPU. 🪄

---

## 🧠 What you'll learn

- **Why GPUs are fast** — and why they're slow at other things
- **The CUDA execution model** — threads, warps, blocks, grids
- **GPU memory hierarchy** — global, shared, registers, and why it dominates performance
- **How to write CUDA kernels** in Python (CuPy, Numba) and in raw C (PyCUDA)
- **How to benchmark GPU code honestly** (it's trickier than it looks)
- **Enough fluency to read real CUDA code** in projects like PyTorch, llama.cpp, etc.

---

## 📋 Prerequisites

- **Python**: comfortable with functions, NumPy basics
- **C/C++**: helpful by stage 4, but you can fake it with a tutorial
- **Math**: high-school algebra. Convolutions explained as we go.
- **Hardware**: nothing! We use [Google Colab](https://colab.research.google.com) for a free GPU.

---

## ⚡ Quick start

### Option A: Google Colab (recommended)

1. Open [colab.research.google.com](https://colab.research.google.com)
2. Click **Runtime → Change runtime type → GPU** (T4 is the free option)
3. Verify your GPU:
   ```python
   !nvidia-smi
   ```
   You should see a Tesla T4 (or similar) listed.
4. Open `notebooks/stage_0_baseline.ipynb` and start running cells.

### Option B: Local machine with NVIDIA GPU

```bash
git clone https://github.com/YOUR_USERNAME/gpu-image-filters.git
cd gpu-image-filters
pip install -r requirements.txt
jupyter lab
```

You'll need:
- An NVIDIA GPU (anything from the last ~8 years)
- CUDA Toolkit 11.x or 12.x ([installer](https://developer.nvidia.com/cuda-downloads))
- Python 3.9+

### Option C: No GPU, no Colab

You can still do Stages 0 and the conceptual reading for 1–5. But honestly, just use Colab — it's free and works in your browser.

---

## 🗺️ The curriculum

Six stages. Each stage = one new GPU concept + working code + a benchmark + a small exercise.

### Stage 0 — CPU baseline 🐌
**File:** `notebooks/stage_0_baseline.ipynb`

Implement grayscale conversion two ways: a naive Python `for` loop, then NumPy. Time them. Watch NumPy beat naive Python by ~1000x.

**Concept:** Why naive loops are slow. What "vectorized" means. This sets up the mental model we'll port to the GPU.

**You'll write:** Two grayscale functions and a benchmarking helper.

---

### Stage 1 — Your first GPU code with CuPy 🟢
**File:** `notebooks/stage_1_cupy.ipynb`

CuPy is "NumPy, but it runs on the GPU." One-line change. Watch it beat NumPy by another 10–50x on big images.

**Concepts:** Host (CPU) vs. device (GPU) memory. Data transfer overhead. Warmup runs (the first call is slow — here's why). How to benchmark GPU code without lying to yourself.

**You'll write:** The same grayscale filter in CuPy. A benchmark that correctly handles GPU timing.

**Gotcha you'll learn:** If your image is small, the GPU is *slower* than the CPU because data transfer dominates. This matters a lot in practice.

---

### Stage 2 — Real kernels with Numba CUDA 🧵
**File:** `notebooks/stage_2_numba.ipynb`

Now we write an actual CUDA kernel — but in Python syntax. Numba's `@cuda.jit` decorator compiles Python down to GPU machine code. We implement **2D convolution** (the math behind blur, sharpen, and edge detect).

**Concepts:**
- The thread hierarchy: **threads → blocks → grid**
- `threadIdx`, `blockIdx`, `blockDim` — how each thread knows which pixel it owns
- Why 2D launch configs match 2D problems
- Choosing block sizes (and why 16×16 or 32×32 is common)

**You'll write:** A general 2D convolution kernel. Use it to implement blur (3×3 box), Gaussian blur (5×5), and Sobel edge detection.

---

### Stage 3 — Shared memory: the secret sauce 🚀
**File:** `notebooks/stage_3_shared_memory.ipynb`

A 3×3 blur reads each pixel 9 times. That's wasted bandwidth — global memory is slow. **Shared memory** is a tiny scratchpad (~48–100 KB per block) that's ~100x faster than global memory. We use it to cache an image tile per block.

**Concepts:**
- GPU memory hierarchy: global / L2 / shared / registers
- **Memory coalescing** — why aligned reads are massively faster
- **Tile-based algorithms** — the pattern behind GEMM, convolutions, attention
- `__syncthreads()` — and why race conditions are your new enemy
- **Bank conflicts** (intro) — shared memory has its own gotchas

**You'll write:** A tiled convolution kernel. Benchmark it against the Stage 2 version. Expect ~2–5x speedup on big kernels.

**This is the stage that makes you a real GPU programmer.** Almost every high-performance kernel — matmul, attention, FFT — uses these ideas.

---

### Stage 4 — Raw CUDA C with PyCUDA ⚙️
**File:** `notebooks/stage_4_pycuda.ipynb`

We rewrite the convolution as actual `.cu` C code and call it from Python. After this stage, you can read any CUDA tutorial or source file on the internet.

**Concepts:**
- `__global__`, `__device__`, `__shared__`, `__syncthreads()` — what they really do
- Compiling and linking CUDA C from a Python wrapper
- How the Python-level concepts you've learned map directly to CUDA C syntax
- A peek at `nvcc` (NVIDIA's compiler) and what it produces

**You'll write:** A `.cu` file with your kernel. A Python wrapper that loads it. A version that beats Numba (sometimes — and we'll discuss when and why).

---

### Stage 5 — Capstone: real-time webcam edge detector 🎥
**File:** `notebooks/stage_5_capstone.ipynb`

Pipe your webcam through the GPU. Apply Sobel edge detection. Display at 30+ FPS. Feels like magic.

**Concepts:**
- End-to-end pipelines: capture → upload → compute → download → display
- Finding the real bottleneck (spoiler: it's often the transfer, not the compute)
- Pinned memory & async transfers (intro)
- Streams (intro) — overlapping compute and transfer

**You'll build:** A live demo. Show your friends. Put a GIF in your README. ✨

---

## 🛠️ Tools we use, and why

| Tool | What it is | When we use it |
|---|---|---|
| **NumPy** | CPU array library | Stage 0 — baseline |
| **CuPy** | NumPy clone for GPU | Stage 1 — instant speedup, no kernel writing |
| **Numba** | JIT-compiles Python (incl. CUDA kernels) | Stages 2–3 — write real kernels in Python |
| **PyCUDA** | Python bindings to raw CUDA C | Stage 4 — write actual C kernels |
| **OpenCV** | Image/video I/O | All stages — loading images, webcam |
| **Matplotlib** | Display in notebooks | All stages |

**Why this progression?** Each tool removes one layer of abstraction. By the end, you understand all of them — and you'll know which one to reach for in real life.

---

## 📚 Concepts cheat sheet

Quick reference you can come back to. We explain each one in depth in the relevant stage.

**Thread** — One unit of work. Typically processes one output element (e.g., one pixel).

**Warp** — A group of 32 threads that execute in lockstep on NVIDIA hardware. The fundamental unit of scheduling.

**Block** — A group of threads (typically 128–1024) that can share memory and synchronize with each other. Runs on a single Streaming Multiprocessor (SM).

**Grid** — The whole launch. A collection of blocks. Maps to your problem (e.g., a 2D grid for a 2D image).

**Global memory** — The GPU's main RAM (VRAM). Big (GBs), but slow (relatively). ~400–800 cycle latency.

**Shared memory** — Per-block scratchpad. Small (~48–100 KB), but ~100x faster than global. Manually managed.

**Registers** — Per-thread fastest memory. Compiler-managed.

**Memory coalescing** — When threads in a warp read consecutive memory addresses, the hardware combines them into one transaction. Massive bandwidth win.

**Occupancy** — How many warps are active on each SM. Higher is usually better (hides memory latency).

---

## 🧪 Exercises

Each notebook ends with 2–3 exercises, increasing in difficulty:
- 🟢 **Warm-up** — modify the given code (e.g., implement a different filter)
- 🟡 **Stretch** — small extension (e.g., handle color images, add a new optimization)
- 🔴 **Challenge** — open-ended (e.g., implement a separable Gaussian; profile and explain results)

Solutions are in `solutions/` — but seriously, try first. The struggle is where the learning happens.

---

## 📂 Repository structure

```
gpu-image-filters/
├── README.md                          ← you are here
├── requirements.txt
├── notebooks/
│   ├── stage_0_baseline.ipynb
│   ├── stage_1_cupy.ipynb
│   ├── stage_2_numba.ipynb
│   ├── stage_3_shared_memory.ipynb
│   ├── stage_4_pycuda.ipynb
│   └── stage_5_capstone.ipynb
├── kernels/                           ← raw CUDA C kernels (stage 4+)
│   └── convolution.cu
├── images/                            ← sample images for testing
├── solutions/                         ← exercise solutions
└── docs/
    ├── benchmarks.md                  ← reference numbers on a T4
    └── further_reading.md
```

---

## 🐛 Common gotchas

A list that will save you hours. Each is explained in the relevant notebook:

- **"It works the first time but takes 10 seconds!"** — JIT compilation. Warm up before benchmarking.
- **"The GPU is slower than CPU on my tiny image."** — Transfer overhead dominates. The GPU shines on big problems.
- **"My results are wrong at the image edges."** — Boundary handling in convolutions. Always check edge pixels.
- **"My kernel hangs / produces garbage."** — Likely a race condition or out-of-bounds access. The classic GPU debugging dance.
- **"`cuda.synchronize()` — why?"** — GPU calls are async. You must sync before timing or reading results.

---

## 📖 Further reading

Once you finish, here's where to go next:

**For more GPU programming:**
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — the official source. Dense, but authoritative.
- [Programming Massively Parallel Processors](https://www.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) (Kirk & Hwu) — the textbook.
- [GPU Mode](https://www.youtube.com/@GPUMODE) on YouTube — modern lectures, current topics.

**For applied/ML use:**
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) — modern GPU kernel DSL from OpenAI. The post-CUDA future, maybe.
- Reading [PyTorch's CUDA kernels](https://github.com/pytorch/pytorch/tree/main/aten/src/ATen/native/cuda) — now you can!

**For depth:**
- [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) — Horace He on what actually makes GPU code fast.

---

## 🤝 Contributing

Found a bug? An unclear explanation? A better way to teach a concept? PRs welcome! This is a learning resource, and your feedback makes it better for the next person.

---

## 📄 License

MIT. Learn, fork, remix, teach.

---

*Happy hacking. The first time you watch a 100ms operation drop to 1ms, you'll understand why people get obsessed with this stuff.* ⚡
