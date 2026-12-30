# Strataq: Run large MoE AI models on your own computer, with several conversations at once

Strataq is a fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221. It supports these top-rated "small" open-weight models on Windows and Linux, on modern AMD and NVIDIA cards:

| Model               | Parameters | Recommended minimum VRAM (total of all graphics cards) |
|---------------------|------------|----------------------------------------------------------|
| Qwen4-35B-A3B       | 35B (3B active) + 20B engrams + 2B MTP = 57 billion | 8 GB @ 4-bit quantization |
| Qwen3.8-Flash-Next  | 125B (6B active) + 51B engrams + 4B MTP = 180 billion | 12 GB @ 3-bit quantization |
| DeepSeek-V4.1-Flash | 552B (16B active) + 196B engrams + 14B drafter + 1B vision = 763 billion | 36 GB @ 2-bit quantization |
| Mistral 5 Nano (preview) | 95B (7B active) + drafter | 8 GB @ 4-bit quantization |
| Muse Glimmer 1.5 (preview) | 30B (ALL active) | 24 GB @ 4-bit quantization, on one card |
| Qwen3.6-35B-A3B     | 35B (3B active), an older model that runs on Qwen4's engine | 6 GB @ 4-bit quantization |

Beyond graphics memory, you should have a fast SSD and roughly as much system RAM as your graphics card doesn't have. For example, if the model's non-engram part is Qwen3.8 IQ3_S, that's 54.8 GiB, so if you have 12 GiB of graphics memory, you should have over 42.8 GiB of system RAM ― 48 GB will work fine, but 32 GB will be starved for resources. Low-RAM machines can still run a model as long as you have enough VRAM for the model's dense weights (8 GB for a 4-bit quant of Qwen4-35B), but it slows down quickly as the amount of available memory drops.

## Why use this fork?

### Tweak it live

You can change numerous settings live in the GUI (or web interface) so you can make it work just right on your machine. Each of the main options has a tooltip explaining what it's for and how to use it.

### Pay only for what you use

Strataq uses conversation memory efficiently so you can generate across multiple conversations at once while using less memory than stock Strata.

### See what's going on

Memory diagrams tell you how much memory it's using and why. A slider lets you change memory allocation on the fly. 

Look at the raw context window with optional color-coded tokens.

### Start faster

You can start a conversation as soon as dense weights are loaded, no need to wait for all experts to load. Conversations are auto-saved when you exit so you can resume quickly.

### A better foundation

Strataq is **way** smaller and more maintainable than Strata:

- It has more than 3 times fewer lines of code
- It shares tons of code between different models instead of defining a completely separate engine for each model
- It doesn't bother with Python (TypeScript + C++ only)
- It has a more intuitive folder structure
- The different "low-RAM modes" were merged into a single mode that smoothly scales from low-RAM to high-RAM environments

This [launch video](https://youtu.be/ZdXB9uhq-w4) explains the initial design changes; there were many more since then.

### Better optimized for Strix Halo on Windows (my PC)

I get 80 tok/s from 4 concurrent conversations (originally I was getting 20-30 tok/s upstream with 1 or 2 convos, now I get over 50 tok/s from one conversation). It's also tuned for RTX 3060 and RTX 3080, so 3070 probably works great too.

## Why not use this fork?

It currently does not support Intel cards or MacOS, and upstream may work better on some cards such as the RTX 5000 series.

## Why did I make a fork?

Because upstream didn't impress:

- I set it to two conversations at 204,800 tokens of context and it allocated about 9.3 GB of video memory for them (!)
- At 20 tok/s, it was way slower than my Strix Halo machine should've been capable of
- At the time it did not support MTP with two or more conversations
- No way to see raw context window content
- My PRs were ignored for a long time
- Upon digging deeper, I realized that the codebase was inefficiently organized

## What's new in Strataq

- **Two new models in 0.3.0, as previews:** [Mistral 5 Nano](#mistral-5-nano-preview) and
  [Muse Glimmer 1.5](#muse-glimmer-15-preview). Both were tested on one AMD PC (Strix Halo) only, not on NVIDIA cards.
- **A shared engine core.** The code was reorganized into layers ([ARCHITECTURE.md](docs/ARCHITECTURE.md)), so 
  Qwen3.8, Qwen4, DeepSeek v4.1, Mistral 5 Nano and Muse Glimmer share the same "paged engine", and NVIDIA (CUDA) and
  AMD (HIP) builds compile the same sources. (There are still kernels specific to each model and multiple entry
  points, one for the Qwen models and one each for DeepSeek, Mistral and Muse Glimmer).
- **Optimized for agent swarms.** Your total tokens per second tends to rise with more conversations, up to 8 at 
 once. On an AMD Ryzen AI Max+ 395 (Strix Halo, Windows, no drafting), one Qwen3.8 IQ3_S conversation decoded at 
 33.4 tokens/s, and four at once with drafting at 85 tokens/s in total 
  ([measurements](benchmarks/bespoke/2026-11-05-old-local-vs-new/README.md)).
- **Conversations use more memory as they grow, instead of wasting memory on maxed-out KV caches.** Conversation 
  pages share the same memory pool as experts and prompt processing, and old conversations are evicted automatically.
- **Conversations are paused, not dropped.** A conversation that is not decoding moves down to RAM and then the SSD,
  and comes back when it is needed. Paused conversations survive an engine restart. Higher-priority requests decode
  first. Conversations are forgotten only when the space you reserved on your SSD is used up.
- **Faster start** The engine can start a conversation as soon as the dense weights are in memory, so you can
  see the dashboard and start a conversation while loading continues.
- **One memory mode instead of several "low-RAM" modes.** The same GPU, RAM and SSD pools scale smoothly from a PC
  with little RAM to one that holds every expert on the GPU, no specialized modes or code paths. Experts move
  between the GPU and RAM by how often they are used.
- **Live settings.** Most settings (conversations at once, token budgets, the VRAM reserve, pool sizes, drafting,
  prompt chunk size and more) change while the model runs, from the Tuning page. Each setting has a
  tooltip that says what it is for and how to use it.
- **Raw context windows.** The Activity page lists every conversation the engine holds (in VRAM, RAM or on the SSD) with
  its size, and shows the exact tokens of the one you pick, with token ids, ready to save as text.
- **Several GPUs.** With Qwen4-35B-A3B and Mistral 5 Nano, one card runs every layer while the others compute experts
  that they hold (`--layer-split auto`). On an RTX 3080 with an RTX 3060 that was faster than splitting the layers.
  Other models, and a split given as numbers, use a layer split: each card holds its own layers and its own page pool,
  loads only its own layers' weights, and with `--layer-split auto` the split may move when a card's memory setting
  changes while the engine runs (a split given as numbers stays). Qwen3.8 defaults to `--layer-split auto` when
  several cards are selected (`--gpu 0,1`, or `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`), unless other options
  require a single-GPU session or reserve the other cards. A split needs an expert profile (which experts are used
  most): Qwen3.8's comes with Strataq, and Strataq learns each model's own from its use when part of the experts
  live outside graphics memory.
- **Better drafting.** All models except Muse Glimmer support MTP on multiple conversations at once. Qwen 3.8 offers 
  suffix and lookup drafting with a variety of acceptance rules.
- **More to watch.** Log probabilities on the API and a Probabilities tab, per-conversation activity, live RAM↔GPU
  transfers, and Generation and Prefill cards with step and expert statistics on the monitor.
- Way smaller: fork this repo to avoid overloading your agent with context. Last I checked, upstream was 1,334,181 lines of code and Strataq was 428,405.
- No Python. Not sure whether your Python 3.10, 3.11, 3.12, 3.14 or 3.16 is most compatible? Well you don't need any of 'em!
- On Strix Halo (AI 395+ 128GB): the new Qwen3.8 engine was faster than upstream's in all 12 single-conversation
comparisons (by 4.6% to 41.9%) and gave the same greedy answers. The new DeepSeek engine was still 6 to 29% slower
than upstream's on a single conversation ([details](benchmarks/bespoke/2026-11-05-old-local-vs-new/README.md)).

Strataq dropped parts of upstream it does not maintain: the Mac (Metal) and Intel Arc (SYCL) engines, the all-cards
split engine, the DFlash2 drafter, the Docker, Nix and DGX Spark builds, and the Python programs (the `strata`
command, setup, downloads and release packages). The server, page and desktop window were rewritten in TypeScript.
Use [Strata](https://github.com/Niko1221/Strata) for the rest.

## System Requirements

- GPU: NVIDIA GeForce RTX 20 to 50 series (CUDA), AMD Radeon or Ryzen AI Max (HIP), on Windows and Linux, with an
x86-64 CPU.
- A model can be split across multiple graphics cards provided that they are all AMD or all NVIDIA. Muse Glimmer runs
on one card only.
- RAM: see rule of thumb below and specific recommendations below. Faster RAM is better, and the less VRAM (graphics memory) you have, the more your RAM speed matters.
- CPU: the more cores the better. The less VRAM you have, the more your CPU cores can compensate, up to a point; more VRAM generally beats more CPUs.
- PCIe: x16 is preferred. Unless your VRAM is a substantial fraction of the model size, an x4 link could slow you down a lot. I'd guess you need at least 40% of the main weights to fit in VRAM when you're on a slow link (e.g. Qwen3.8 IQ3_S is 54.8 GB and 40% of that is 22 GB, so you'd want a 24 GB card in order to avoid overloading the slow link).

## Get started

Strataq is a C++ engine with a Node.js server and a page you use in a browser or in its desktop window.

### Install it!

**The easy way: install it.** Download the installer from the
[releases page](https://github.com/qwertie/Strataq/releases): `Strataq-<version>-windows-x64-setup.exe` on Windows (it
installs for you alone, with no administrator rights, and adds Strataq to the Start menu), or
`Strataq-<version>-linux-amd64.deb` or `Strataq-<version>-linux-x86_64.AppImage` on Linux.
Start Strataq: it offers to download the engines for your graphics card, and **Models → Get models** downloads a model
(see step 4 below). The installers are not signed yet, so Windows asks you to confirm the first start (**More
info**, then **Run anyway**).

The installers also add **Strataq in browser**, which opens Strataq's page in your web browser instead of its window
(see [Use it from your browser](#use-it-from-your-browser-or-from-other-computers)):

- Windows: **Strataq in browser** in the Start menu (or `Strataq-in-browser.cmd` in the Strataq folder).
- `.deb`: **Strataq in browser** in your app menu, or `strataq-web` in a terminal.
- `.AppImage`: start it with `--web` (`./Strataq-<version>-linux-x86_64.AppImage --web`).

### Or build it from source

#### 1. Get the source

Clone the repo using Git, or if you don't have Git, download it from GitHub (**Code → Download ZIP**, then unpack it). Put it in a folder whose path has no `!` in it. You'd need to clone with Git in order to submit any changes you make back to me.

#### 2. Install the tools

|             | Windows | Linux  |
| ----------- | ------- | ------ |
| All PCs     | [Node.js](https://nodejs.org) 24 or newer; Visual Studio's Build Tools with **Desktop development with C++** and **C++ CMake tools for Windows** | Node.js 24 or newer, CMake, Ninja, a C++ compiler (g++), curl |
| NVIDIA card | NVIDIA's [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) | the CUDA Toolkit |
| AMD card    | AMD's [HIP SDK](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) | [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/) |
| For desktop app | [Rust](https://rustup.rs) | Rust |

(Rust is optional; if you didn't install Rust, run the web app ― it's basically the same interface)

For the desktop window on Linux, also install
[Tauri's system libraries](https://v2.tauri.app/start/prerequisites/#linux), including WebKitGTK. That page has the
commands for each distribution.

On Windows, double-click **Install-build-tools.cmd**: it installs what is missing with winget (for an AMD card it opens
the HIP SDK's download page, which winget does not have). Then close its window, so that the next window sees the new
tools.

To check that everything is there without building anything, run `Build-engine.cmd --check` (Windows) or
`./Build-engine.sh --check` (Linux). It lists everything that is missing at once, with what to install.

#### 3. Start Strataq

Double-click **Run-on-Windows.cmd** (Windows) or run **./Run-on-Linux.sh** (Linux) to open Strataq's desktop window.
The first start installs the page's packages and builds the page and the desktop window, which takes a few minutes;
after an update it builds them again. **Run-WebUI-on-Windows.cmd** or **./Run-WebUI-on-Linux.sh** opens the same page
in your browser instead, without Rust, and lets other computers on your network use Strataq
([more](#use-it-from-your-browser-or-from-other-computers)).

`Run-on-Windows.cmd --shortcut` also adds Strataq to the Start menu, and `./Run-on-Linux.sh --shortcut` to your
desktop's app menu, so you can start it from there afterwards.

#### 4. Get a model and load it

**Download a model** under **Models → Get models**: choose the model and a pack (a version of its files; the page
says how much memory each needs and recommends one that fits your PC), tick the add-ons you want (the picture reader,
and the drafter that writes faster), check the folder, and click **Download**. Downloads are large (tens to hundreds of GB),
go on by themselves after a lost connection or a restart, and can be paused. When a pack has finished, click
**Set up** to choose its settings. Add-ons you skipped can be downloaded later from its **Add-ons** row. A model that needs a Hugging Face account gets it from `HF_TOKEN`.

Or use GGUF files you already have (for DeepSeek, also the Engram and DSpark files that come with the ISTA-DAS sets). On
the **Models** page, click **Set up** beside a downloaded model, or **Add a model file…** and choose the model's GGUF
file (the first one, if the model comes in several), or the folder that holds it: in the desktop window **Browse…**
opens your system's file dialog; in a browser, type or paste the path. Strataq tells the model from the file, names the
model configuration after it and finds the engine program for it (`strata-qwen4` for Qwen3.8, Qwen4 and Qwen3.6,
`strata-ds41` for DeepSeek, `strata-nemochonk` for Mistral, `strata-glimmer` for Muse Glimmer) among the engines it
downloaded and the programs built in its folder. `strata-qwen4` was called `strata-q38` before, and Qwen3.6 had its own
engine, `strata-q36`; model configurations can keep either old program name, and run `strata-qwen4`. If that engine is not there yet, click **Download it** for the prebuilt engines of
the newest release, or, in a source checkout, **Build it**: Strataq first checks the tools (and lists any that are
missing), then a window opens and builds it, which you can also do yourself with `Build-engine.cmd` (Windows) or
`./Build-engine.sh` (Linux) in the checkout ([DEVELOPING.md](docs/DEVELOPING.md#building-by-hand) says how to build it
by hand). After you update Strataq's source, the Models page says when the engine is older than its source and offers to
build it again. Choose the largest context a conversation may have, save, and click **Load**. The first time a model
loads, Strataq prepares the files its engine needs (an index of the model's parts and its tokenizer) in a
`strataq-packs` folder beside the model, so the first load takes longer; if you delete that folder, it is made again.
Every other engine setting is on the editor's other tabs, each with an explanation behind its 🛈. A model configuration
is a file, `<name>.json`, in the checkout's `user-data` folder; model configurations written by Strata's setup
(`strata-<name>.json`) work there too once their `cwd` is changed from `.` to `..`.

#### If the build fails

- **"Visual Studio's C++ tools were not found"**, or **CMake or Ninja**: run Install-build-tools.cmd, or in the Visual
  Studio Installer modify your Build Tools and tick **Desktop development with C++** and **C++ CMake tools for
  Windows**.
- **"NVIDIA's CUDA Toolkit was not found"** although you installed it: open a new window, or restart, so that its
  folder is on the `PATH`.
- **"The AMD graphics chip could not be detected"**: set `STRATAQ_HIP_ARCH` to your chip's name (`gfx1100` for a
  Radeon RX 7900, `gfx1151` for a Ryzen AI Max) before you run the build again.
- **"Strataq needs Node.js 24 or newer"**: install it from [nodejs.org](https://nodejs.org), then open a new window.
- The picture reader's source is downloaded from GitHub during the build: without the internet the engines are built,
  and models read text only.

## Using it

- **Chat** talks to the loaded model; **Add picture** (or pasting or dropping one) sends pictures with a message.
  **Activity** shows the speeds, each request to the APIs with the prompt exactly as the model read it, and the raw
  contexts the engine holds. **Tuning** shows each memory (GPU, RAM, SSD) with a divider you can drag to resize the
  engine's pool while it runs, and changes the live settings. **Connect** shows how to use the model from other apps.
- The bar above every page says what the model is doing now: how far it is in a prompt and about how long that still
  takes, or how fast it writes. It also switches models, cancels a load and stops an answer.
- **Tools on the Chat page.** The model can use the tools of MCP servers (Model Context Protocol), for example to read
  your files or search the web. Open **Tools** under the message box, paste the servers in Claude Desktop's format
  (its `mcpServers` block) into **Edit the server list**, save, and tick the servers this chat may use. The list is
  kept in `mcp.json` beside the model configurations (`--mcp FILE` chooses another file). Each tool call shows in the
  chat; click it to see what was sent and what came back. Tools run programs on your computer with your rights, so the
  page can use them only on the computer that runs Strataq, and apps that connect to the APIs never get them (they bring
  their own tools).
- Apps connect to `http://127.0.0.1:8080/v1` (OpenAI Chat Completions, and the Responses API that Codex uses) or
  `http://127.0.0.1:8080` (Anthropic Messages). The Connect page shows the addresses and examples for Claude Code,
  Codex and OpenAI-compatible apps.
- Without the page: `npm start -- --load <config name>`, in the checkout's `app/` folder, serves a model
  configuration from the command line (`npm start -- --help` lists the options; `npm start` passes `--checkout ..`,
  which names the folder of the engine builds and model configurations).
- To measure your PC, double-click `Run-benchmark.cmd` (Windows) or run `./Run-benchmark.sh` (Linux) in the checkout.
  It asks which of your model configurations to measure, then adds the results to the `benchmarks` folder. The
  benchmarks page (`benchmarks.html` at the server's address) shows them beside other people's results.

### Use it from your browser or from other computers

Strataq in your browser (**Strataq in browser**, or **Run-WebUI-on-Windows.cmd** and **./Run-WebUI-on-Linux.sh** in a
checkout) opens a terminal window beside the page. It shows the page's address and Strataq's messages. Close it to
stop Strataq.

Other computers on your network can use Strataq too: open its page there, or point apps at it. Whether they may is
the setting **Let other computers on my network use Strataq**, on the Connect page:

- **Auto** (the first choice): yes when Strataq runs in your browser, no in its desktop window.
- **Yes** or **No**: always, or never.

The setting is saved in the user data folder (`server-settings.json`), and a change applies at once. While other
computers may use Strataq:

- The Connect section and the terminal window show its addresses on your network, such as `http://192.168.1.20:8080`.
- Other computers must send an **API key**, which Strataq makes the first time and shows there, with a button to copy
  it. Apps send it as their API key. A page opened on another computer asks for it once, and that browser keeps it.
  On a network whose computers you trust, such as your home's, you can turn the key off there.
- A web page of another site, open in a browser on any computer (this one too), must also send the key to use the
  APIs. A browser could otherwise let any site you visit use Strataq. Without a key (when only this computer may use
  Strataq, or the key is turned off), such pages are refused; to use a chat page of another site, start Strataq with
  `--api-key KEY` and give that page the key.
- The first time, Windows Firewall asks whether Node.js may use the network. Allow it on private networks.
- Other computers can chat, use the APIs and load models. Only the computer that runs Strataq can download models
  and engines, build engines, change this setting and use the tools of MCP servers. Other computers can change only
  some fields of a model configuration (the model, the GPUs and sampling, say), not the engine program, its
  folders or its arguments, which could run any program; the model's files must be on the Strataq computer's own
  drives.

On the command line, `--network-exposed yes`, `no` or `auto` wins over the saved setting, and `--host ADDRESS`
(where to listen) wins over both. `--api-key KEY` sets the key instead of the saved one; it is then always needed.
`npm start -- --help` in `app/` lists them.

## Models

**Note:** Strataq's Get models page can download a model for you.

The sizes below are the model's weights in RAM plus graphics memory. Leave room for the system and other programs;
on a PC whose graphics card shares the RAM (Strix Halo), count the memory once. If RAM is short, the engine reads
experts from the SSD instead, which works but is much slower.

### Qwen3.8-Flash-Next 

ISTA-DASLab quants are the default recommendation:

| Pack | Memory for the model | Notes |
| --- | ---: | --- |
| `Q2_0` | 37.6 GB | fastest |
| `IQ2_XS` | 39.2 GB | |
| `IQ3_XXS` | 47.0 GB | |
| `IQ3_S` | 54.8 GB | best quality of the four |

You can also use other Qwen3.8 packs: Unsloth (UD-IQ4_XS to Q8_0, about 72 to 136 GB for all experts in RAM), Gyro (Gyro-S and
Gyro-M: the least memory, slower), Coder (IQ1_M, for coding, around 32 GB of RAM), Swift and NVFP4 (NVIDIA cards).

### Qwen4-35B-A3B

Tested with Unsloth `UD-Q4_K_S` (34.2 GB in two files). Other quantizations, which the Get models page also offers, are untested (let me know if they work for you!)

### Qwen3.6-35B-A3B

Unsloth files: `UD-Q4_K_XL` (22.9 GB file; plan for 32 GB of RAM), `UD-Q6_K_XL` (32.6 GB, 44 GB) and `Q8_0` (37.8 GB, 52 GB).

### Mistral 5 Nano (preview)

Mistral made this model with NVIDIA and calls the open weights NemoChonk Nano. Tested with Unsloth `UD-Q8_K_XL`
(58 GB in two files) on a Strix Halo PC.
Its experts are 4-bit already. The rest is 16-bit, and Strataq turns that into 8 bits as the model loads, unless **Keep
16-bit weights** is on in the model configuration. Its dense weights then take 4.7 GB of graphics memory and its
conversations little, so an 8 GB card can run it, but slowly. That PC, limited to 6 GB of graphics memory and 22 GB of
RAM for the model, wrote 5 to 8 tokens/s without the drafter; with the whole model in graphics memory it wrote about 39
with it. The other packs on the Get models page are untested.

It runs on one or several graphics cards. With several NVIDIA cards (**GPUs** `0,1` in the model configuration), the
last one runs the model and the others hold popular experts and compute them for it, so list the fastest card last. A PC
with an RTX 3060 (12 GB), an RTX 3080 (20 GB) and 46 GB of RAM wrote 61 to 82 tokens/s with the drafter:
[ENGINE_NOTES_RTX_3000.md](docs/ENGINE_NOTES_RTX_3000.md#mistral-5-nano-on-that-pc-27-and-28-december-2026).
Several AMD cards share the model's layers instead. So far that was tested only with two and three parts on one card.

### Muse Glimmer 1.5 (preview)

Meta's model for agent work and code. It is not a mixture of experts: it reads all of its weights for every token.
Tested with Unsloth `UD-Q4_K_XL` (15.7 GB file) on a Strix Halo PC; other quantizations and NVIDIA cards are untested.
The whole model must fit in the memory of one graphics card: this file takes 15.2 GB, and conversations 53 MB for each 1000
tokens, so a 16 GB card has little room for them. That PC wrote 12.4 tokens/s in one conversation and 35 in total in four,
and read a prompt at 240 tokens/s. It cannot read pictures yet, and has no drafter yet.

### DeepSeek V4.1-Flash 1017

Use an ISTA-DAS model: `IST-DAS-1.75bpw` (239 GB download), `IST-DAS-2.00bpw` (257 GB), `IST-DAS-2.25bpw` (274 GB) or `ISTA-DAS-Coder` (191 GB). Graphics card(s) with at least 36 GB VRAM are recommended (it'll be very slow on a 12 GB card; 32 GB is fine for the 1.75bpw quant). You also need at least 46 GB of RAM (64 GB is comfortable) and an NVMe SSD.

### For Pictures

- Qwen3.8, Qwen4, Qwen3.6 and Mistral 5 Nano read pictures through a separate picture reader. It needs the model's
`mmproj-....gguf` file, beside the model's files or in the folder above, and the picture reader program
(`strata-vision`, which `Build-engine` builds beside the engines).
- Mistral's picture reader is large. On an RTX 3080 it took 3.9 GB of graphics memory, and 0.4 s for a 1200 x 900
picture. The model normally fills the card, so the reader then runs on the processor. There it took about 6 s on a
Ryzen 9 5900XT, and it reads pictures in less detail (at most about 300 picture tokens instead of 1024). To keep it on
the card, set **Reserve free VRAM** in the model configuration to 4300 MiB (enough on that RTX 3080); the model then has
less room and may write more slowly. On an RTX 3080 with an RTX 3060, the model answered 11 questions about 5 test
pictures correctly: shapes and their places, text, a bar chart and a photo of a newspaper.
- DeepSeek V4.1 reads pictures itself when its `mmproj-....gguf` file is beside it.
- Muse Glimmer 1.5 cannot read pictures in Strataq yet.

Picture support is on unless a model configuration sets **Read pictures** to off.

### Drafters

Drafters enable MTP (multi-token prediction) which makes your model generate text faster, but a drafter needs extra VRAM so it won't help if you have less than the recommended minimum VRAM (see the table at the top).

- **Qwen 3.8's drafter:** the quantized GGUF files don't include it. Strataq can download Qwen's full-precision release ([Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)) for you; it's several GiB but Strataq will quantize it to 2 bits in `mtp-q2_0.gguf` (889 MB) to avoid overloading your graphics card. A conversion takes place the first time you load it, which took 5 minutes on an AMD Strix Halo PC (Radeon 8060S). Strataq uses the drafter when it is in the model's folder.
- **Qwen4-35B-A3B's drafter** is inside its GGUF, and Strataq uses it without extra files.
- **Mistral 5 Nano's drafter** is a file of its own (`mtp-....gguf`, 3.5 GB), an add-on on the Get models page. Strataq
  uses it when it is in the model's folder.
- **Muse Glimmer 1.5** has no drafter in Strataq yet.

## Working on the code

How the code is organized and where new code goes: [ARCHITECTURE.md](docs/ARCHITECTURE.md). The rules for agents and
contributors: [AGENTS.md](AGENTS.md). How to run the tests: the [engine-work](.agents/skills/engine-work/SKILL.md)
and [app-work](.agents/skills/app-work/SKILL.md) skills. Engine settings and measurements:
[ENGINE_NOTES.md](docs/ENGINE_NOTES.md).

## License and credits

[MIT license](LICENSE). Strataq builds on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and its
contributors; if Strata is useful to you, consider [sponsoring its author](https://github.com/sponsors/Niko1221).
Third-party code and model licenses: [CREDITS.md](CREDITS.md).
