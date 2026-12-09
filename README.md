# Strataq

**Run large mixture-of-experts models on your own computer, with several conversations at once.**

Strataq is a fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221. It runs Qwen3.8-Flash-Next,
Qwen4-35B-A3B, Qwen3.6-35B-A3B and DeepSeek V4.1-Flash behind an OpenAI- and Anthropic-compatible API, with a chat and
monitor web page. Its engines for Qwen3.8, Qwen4 and DeepSeek keep conversations and experts in shared memory pools,
so they serve several conversations at once, start answering sooner, and change most settings while they run.
(Qwen3.6 still runs on its own engine, as in upstream.)

## What is new in Strataq

- **A shared engine core for Qwen3.8 and DeepSeek.** The code was reorganized into layers
  ([ARCHITECTURE.md](docs/ARCHITECTURE.md)), so Qwen3.8 and DeepSeek V4.1 run on one shared engine (the "paged
  engine"), and NVIDIA (CUDA) and AMD (HIP) builds compile the same sources. A fix in the shared part reaches every
  model.
- **Qwen4-35B-A3B on the Qwen3.8 engine.** One engine program, `strata-qwen4`, runs Qwen3.8-Flash-Next and
  Qwen4-35B-A3B from the published GGUF files as they are, with Qwen4's own drafter, which is inside its GGUF. On
  the Strix Halo below, Qwen4 UD-Q4_K_S read prompts at about 1,100 tokens/s and decoded one conversation at 41 to 47
  tokens/s; its drafter made chat answers about 24% faster ([measurements](docs/ENGINE_NOTES.md)).
- **Conversations take memory as they grow.** Upstream reserves memory for an entire full context window for each
  conversation. In Strataq you only pay for what you use, and conversation pages share the same memory pool as experts
  and prompt processing, allowing old ones to be evicted. It's designed for running multiple conversations at once
  to increase total throughput. On an AMD Ryzen AI Max+ 395 (Strix Halo, Windows, no drafting), one Qwen3.8 IQ3_S
  conversation decoded at 33.4 tokens/s, and four at once with drafting at 85 tokens/s in total
  ([measurements](benchmarks/bespoke/2026-11-05-old-local-vs-new/README.md)).
- **Conversations are paused, not dropped.** A conversation that is not decoding moves down to RAM and then the SSD,
  and comes back when it is needed. Paused conversations survive an engine restart. Higher-priority requests decode
  first.
- **Start chatting faster.** The engine says it is ready as soon as the dense weights are in memory, so you can
  see the dashboard and start a conversation as experts load.
- **One memory mode instead of several "low-RAM" modes.** The same GPU, RAM and SSD pools scale smoothly from a PC
  with little RAM to one that holds every expert on the GPU, no specialized modes or code paths. Experts move
  between the GPU and RAM by how often they are used.
- **Live settings.** Most settings (conversations at once, token budgets, the VRAM reserve, pool sizes, drafting,
  prompt chunk size and more) change while the model runs, from the Settings tab. Each setting has a
  tooltip that says what it is for and how to use it.
- **Raw context windows.** The API monitor lists every conversation the engine holds (in VRAM, RAM or on the SSD) with
  its size, and shows the exact tokens of the one you pick, with token ids, ready to save as text.
- **Several GPUs on a layer split.** Each card holds its own layers and its own page pool, loads only its own
  layers' weights, and with `--layer-split auto` the split may move when a card's memory setting changes
  while the engine runs (a split given as numbers stays). Qwen3.8 defaults to `--layer-split auto` when
  several cards are selected (`--gpu 0,1`, or `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`), unless other options
  require a single-GPU session or reserve the other cards. A split needs an expert profile (which experts are used
  most): Qwen3.8's comes with Strataq, and Strataq learns each model's own from its use when part of the experts
  live outside graphics memory.
- **Better drafting.** Qwen3.8 can combine MTP, suffix and lookup drafting, with a live acceptance rule. DeepSeek
  drafts with DSpark for several conversations in one pass.
- **More to watch.** Log probabilities on the API and a Probabilities tab, per-conversation activity, live RAM↔GPU
  transfers, and Generation and Prefill cards with step and expert statistics on the monitor.
- **Faster tool loops.** Qwen keeps rewind checkpoints in RAM and reuses them when an agent continues after a tool
  call.

Measured on the Strix Halo above: the new Qwen3.8 engine was faster than upstream's in all 12 single-conversation
comparisons (by 4.6 to 41.9%) and gave the same greedy answers. The new DeepSeek engine was still 6 to 29% slower
than upstream's for a single conversation ([details](benchmarks/bespoke/2026-11-05-old-local-vs-new/README.md)).

Strataq dropped parts of upstream it does not maintain: the Mac (Metal) and Intel Arc (SYCL) engines, the all-cards
split engine, the DFlash2 drafter, the Docker, Nix and DGX Spark builds, and the Python programs (the `strata`
command, setup, downloads and release packages). The server, page and desktop window were rewritten in TypeScript.
Use [Strata](https://github.com/Niko1221/Strata) for the rest.

## What it runs on

NVIDIA GeForce RTX 20 to 50 series (CUDA) and AMD Radeon cards and Ryzen AI Max (HIP), on Windows and Linux, with an
x86-64 CPU. Most testing is on an AMD Ryzen AI Max+ 395 (Strix Halo) under Windows.

## Models

The sizes below are the model's weights in RAM plus graphics memory. Leave room for the system and other programs;
on a PC whose graphics card shares the RAM (Strix Halo), count the memory once. If RAM is short, the engine reads
experts from the SSD instead, which works but is much slower.

**Qwen3.8-Flash-Next** (ISTA-DASLab packs; the default recommendation):

| Pack | Memory for the model | Notes |
| --- | ---: | --- |
| `Q2_0` | 37.6 GB | fastest |
| `IQ2_XS` | 39.2 GB | |
| `IQ3_XXS` | 47.0 GB | |
| `IQ3_S` | 54.8 GB | best quality of the four |

Other Qwen3.8 packs: Unsloth (UD-IQ4_XS to Q8_0, about 72 to 136 GB for all experts in RAM), Gyro (Gyro-S and
Gyro-M: the least memory, slower), Coder (IQ1_M, for coding, around 32 GB of RAM), Swift and NVFP4 (NVIDIA cards).
When several fit, prefer ISTA-DASLab, then Unsloth, then Gyro.

**Qwen4-35B-A3B** (Unsloth files): tested with `UD-Q4_K_S` (34.2 GB in two files). Other quantizations, which the
Download tab also offers, are not tested.

**Qwen3.6-35B-A3B** (Unsloth files): `UD-Q4_K_XL` (22.9 GB file; plan for 32 GB of RAM),
`UD-Q6_K_XL` (32.6 GB, 44 GB) and `Q8_0` (37.8 GB, 52 GB).

**DeepSeek V4.1-Flash 1017** (ISTA-DAS sets): `IST-DAS-1.75bpw` (239 GB download),
`IST-DAS-2.00bpw` (257 GB), `IST-DAS-2.25bpw` (274 GB) and `ISTA-DAS-Coder` (191 GB). It needs a graphics card with
12 GB or more, at least 46 GB of RAM (64 GB is comfortable) and an NVMe SSD.

**Pictures.** Qwen3.8 and Qwen3.6 read pictures through a separate picture reader. It needs the model's
`mmproj-....gguf` file, beside the model's files or in the folder above, and the picture reader program
(`strata-vision`, which `Build-engine` builds beside the engines). DeepSeek V4.1 reads
pictures itself when its `mmproj-....gguf` file is beside it. Without these files the model reads text only, and the
Chat tab says why. Pictures are on unless a model configuration sets **Read pictures** to off.

**Qwen3.8's drafter.** Qwen3.8 writes faster with its drafter (its MTP layer), which the quantized GGUF files leave
out. Strataq uses the drafter when it is in the model's folder, in either form:

- the drafter file Strata made, `mtp-q2_0.gguf` (889 MB; any name works);
- the files of Qwen's full-precision release ([Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next))
  that hold the drafter's `mtp.*` tensors: 28 of its 131 `.safetensors` files, which its
  `model.safetensors.index.json` names. The first load converts them, which took 5 minutes on an AMD Strix Halo
  PC (Radeon 8060S).

Without either, Qwen3.8 runs without its drafter. Qwen4-35B-A3B's drafter is inside its GGUF, and Strataq uses it
without extra files. Whether Qwen4 reads pictures is not tested.

## Get started

Strataq is a C++ engine with a Node.js server and a page you use in a browser or in its desktop window.

**The easy way: install it.** Download the installer from the
[releases page](https://github.com/qwertie/Strataq/releases): `Strataq-<version>-windows-x64-setup.exe` on Windows (it
installs for you alone, with no administrator rights, and adds Strataq to the Start menu), or
`Strataq-<version>-linux-amd64.deb` or `Strataq-<version>-linux-x86_64.AppImage` on Linux.
Start Strataq: it offers to download the engines for your graphics card, and the **Download** tab downloads a model
(see step 4 below). The installers are not signed yet, so Windows asks you to confirm the first start (**More
info**, then **Run anyway**).

The installers also add **Strataq in browser**, which opens Strataq's page in your web browser instead of its window
(see [Use it from your browser](#use-it-from-your-browser-or-from-other-computers)):

- Windows: **Strataq in browser** in the Start menu (or `Strataq-in-browser.cmd` in the Strataq folder).
- `.deb`: **Strataq in browser** in your app menu, or `strataq-web` in a terminal.
- `.AppImage`: start it with `--web` (`./Strataq-<version>-linux-x86_64.AppImage --web`).

**Or build it from its source**, as below: you build the engine for your graphics card on your own PC, so you need
a few developer tools first.

### 1. Get the source

Download it from GitHub (**Code → Download ZIP**, then unpack it) or clone it with Git. Put it in a folder whose path
has no `!` in it.

### 2. Install the tools

| | Windows | Linux |
| --- | --- | --- |
| Always | [Node.js](https://nodejs.org) 24 or newer; Visual Studio's Build Tools with **Desktop development with C++** and **C++ CMake tools for Windows** | Node.js 24 or newer, CMake, Ninja, a C++ compiler (g++), curl |
| NVIDIA card | NVIDIA's [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) | the CUDA Toolkit |
| AMD card | AMD's [HIP SDK](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) | [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/) |
| Desktop window (optional) | [Rust](https://rustup.rs) | Rust |

For the desktop window on Linux, also install
[Tauri's system libraries](https://v2.tauri.app/start/prerequisites/#linux), including WebKitGTK. That page has the
commands for each distribution.

On Windows, double-click **Install-build-tools.cmd**: it installs what is missing with winget (for an AMD card it opens
the HIP SDK's download page, which winget does not have). Then close its window, so that the next window sees the new
tools.

To check that everything is there without building anything, run `Build-engine.cmd --check` (Windows) or
`./Build-engine.sh --check` (Linux). It lists everything that is missing at once, with what to install.

### 3. Start Strataq

Double-click **Run-on-Windows.cmd** (Windows) or run **./Run-on-Linux.sh** (Linux) to open Strataq's desktop window.
The first start installs the page's packages and builds the page and the desktop window, which takes a few minutes;
after an update it builds them again. **Run-WebUI-on-Windows.cmd** or **./Run-WebUI-on-Linux.sh** opens the same page
in your browser instead, without Rust, and lets other computers on your network use Strataq
([more](#use-it-from-your-browser-or-from-other-computers)).

`Run-on-Windows.cmd --shortcut` also adds Strataq to the Start menu, and `./Run-on-Linux.sh --shortcut` to your
desktop's app menu, so you can start it from there afterwards.

### 4. Get a model and load it

**Download a model** on the **Download** tab: choose the model and a pack (a version of its files; the tab says how
much memory each needs and recommends one that fits your PC), tick the add-ons you want (the picture reader, and the
drafter that writes faster), check the folder, and click **Download**. Downloads are large (tens to hundreds of GB),
go on by themselves after a lost connection or a restart, and can be paused. When a pack has finished, **Make a
model configuration** sets it up. Add-ons you skipped can be downloaded later from its **Add-ons** row. A model that needs a Hugging Face account gets it from `HF_TOKEN`.

Or use GGUF files you already have (for DeepSeek, also the Engram and DSpark files that come with the ISTA-DAS sets).
On the **Models** tab, click **New model configuration** and choose the model's GGUF file (the first one, if the model
comes in several), or the folder that holds it: in the desktop window **Browse…** opens your system's file dialog;
in a browser, type or paste the path. Strataq tells the model from the file, names the model configuration after it
and finds the engine program for it (`strata-qwen4` for Qwen3.8 and Qwen4, `strata-ds41` for DeepSeek, `strata-q36` for
Qwen3.6) among the engines it downloaded and the programs built in its folder. `strata-qwen4` was called `strata-q38`
before; model configurations can keep the old program name. If that engine is not there yet, click **Download it** for
the prebuilt engines of the newest release, or, in a source checkout, **Build it**: Strataq first checks the tools (and
lists any that are missing), then a window opens and builds it, which you can also do yourself with `Build-engine.cmd`
(Windows) or `./Build-engine.sh` (Linux) in the checkout ([DEVELOPING.md](docs/DEVELOPING.md#building-by-hand) says how
to build it by hand). After you update Strataq's source, the Models tab says when the engine is older than its source
and offers to build it again. Choose the largest context a conversation may have, and save. Select the model
configuration and click **Load model**. The first time a model loads, Strataq prepares the files its engine needs (an
index of the model's parts and its tokenizer) in a `strataq-packs` folder beside the model, so the first load takes
longer; if you delete that folder, it is made again. Every other engine setting is under **Advanced**, each with an
explanation behind its 🛈. A model configuration is a file, `<name>.json`, in the checkout's `user-data` folder; model
configurations written by Strata's setup (`strata-<name>.json`) work there too once their `cwd` is changed from `.` to
`..`.

### If the build fails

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
  **Monitor** shows the speeds, each memory (GPU, RAM, SSD) with a divider you can
  drag to resize the engine's pool while it runs, and the live settings. **API Monitor** shows each request to the
  APIs with the prompt exactly as the model read it, and the raw contexts the engine holds.
- **Tools on the Chat tab.** The model can use the tools of MCP servers (Model Context Protocol), for example to read
  your files or search the web. Open **Tools** under the message box, paste the servers in Claude Desktop's format
  (its `mcpServers` block) into **Edit the server list**, save, and tick the servers this chat may use. The list is
  kept in `mcp.json` beside the model configurations (`--mcp FILE` chooses another file). Each tool call shows in the
  chat; click it to see what was sent and what came back. Tools run programs on your computer with your rights, so the
  page can use them only on the computer that runs Strataq, and apps that connect to the APIs never get them (they bring
  their own tools).
- Apps connect to `http://127.0.0.1:8080/v1` (OpenAI Chat Completions, and the Responses API that Codex uses) or
  `http://127.0.0.1:8080` (Anthropic Messages). The Models tab shows the addresses and examples for Claude Code,
  Codex and OpenAI-compatible apps.
- Without the page: `node app/src/server/main.ts --checkout . --load <config name>`, in the checkout, serves a model
  configuration from the command line (`--help` lists the options; `--checkout` names the folder of the engine builds
  and model configurations).
- To measure your PC, double-click `Run-benchmark.cmd` (Windows) or run `./Run-benchmark.sh` (Linux) in the checkout.
  It asks which of your model configurations to measure, then adds the results to the `benchmarks` folder. The
  benchmarks page (`benchmarks.html` at the server's address) shows them beside other people's results.

### Use it from your browser or from other computers

Strataq in your browser (**Strataq in browser**, or **Run-WebUI-on-Windows.cmd** and **./Run-WebUI-on-Linux.sh** in a
checkout) opens a terminal window beside the page. It shows the page's address and Strataq's messages. Close it to
stop Strataq.

Other computers on your network can use Strataq too: open its page there, or point apps at it. Whether they may is
the setting **Let other computers on my network use Strataq**, in **Connect your apps** on the Models tab:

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
`node app/src/server/main.ts --help` lists them.

## Working on the code

How the code is organized and where new code goes: [ARCHITECTURE.md](docs/ARCHITECTURE.md). The rules for agents and
contributors, and how to run the tests: [AGENTS.md](AGENTS.md). Engine settings and measurements:
[ENGINE_NOTES.md](docs/ENGINE_NOTES.md).

## License and credits

[MIT license](LICENSE). Strataq builds on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and its
contributors; if Strata is useful to you, consider [sponsoring its author](https://github.com/sponsors/Niko1221).
Third-party code and model licenses: [CREDITS.md](CREDITS.md).
