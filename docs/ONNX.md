# Chat with Falcon-H1 Tiny in ONNX format

The experimental `strata-onnx` engine runs the Q4 export of Falcon-H1 Tiny 90M Instruct on the CPU.
It supports text chat with one request at a time. The app queues later requests. This small model is useful
for checking the engine. It can give poor answers.

## Try it from a checkout

1. Run `Build-engine.cmd strata-onnx` on Windows or `./Build-engine.sh strata-onnx` on Linux x86-64.
   This needs CMake, a C++20 compiler and Ninja (or Make on Linux). The first build downloads the matching
   [ONNX Runtime 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) CPU package and checks
   its SHA-256. The ordinary GPU builds skip this engine.
2. Download these four files from the
   [tested revision](https://huggingface.co/onnx-community/Falcon-H1-Tiny-90M-Instruct-ONNX/tree/330a401293cdaf7628eab9e7fb5d5ad9615bd9cc).
   Keep the file names and folders as shown. The app checks the tokenizer against this revision.
   The graph refers to its weights by file name.

   ```text
   models/Falcon-H1-Tiny-90M-Instruct-ONNX/
       chat_template.jinja
       tokenizer.json
       onnx/
           model_q4.onnx
           model_q4.onnx_data
   ```

3. Start Strataq. On the Models tab, make a new configuration and choose `model_q4.onnx`.
   Load it and open Chat. Alternatively, save this as `user-data/falcon-onnx.json` and run
   `node app/src/server/main.ts --checkout . --load falcon-onnx`.

   ```json
   {
     "model": "../models/Falcon-H1-Tiny-90M-Instruct-ONNX/onnx/model_q4.onnx",
     "args": ["--max-context", "8192"],
     "sampling": { "temperature": 0 }
   }
   ```

The default limit of 8,192 tokens follows the chat demo. A long prompt can take substantial RAM.
Temperature zero picks the most likely next token. The engine also supports sampling and token log probabilities.
It releases conversation state after every answer. The Monitor can report the live state tensors in RAM.
ONNX Runtime manages its own weights and temporary buffers, whose sizes the report omits.

## Check a change

In `app/`, set `STRATAQ_TEST_FALCON` to the full path to `model_q4.onnx`, then run
`npm test -- tests/onnx.test.ts`. Set `STRATAQ_TEST_ONNX_EXE` to the full program path to test a particular build.
The test compares the prompt and a short answer with Transformers.js. It also checks streaming, cancellation,
log probabilities, memory reporting, an invalid token and repeatable sampling. With no model set, the file
selection test still runs. No test downloads weights.

## What the engine does

The ONNX graph describes computation. For this export, Strataq's TypeScript app lays out the conversation
with the model's template and converts it to token numbers. The C++ engine reads the prompt in one call.
The graph returns scores for the next token and four state tensors per layer. They hold attention keys and
values and the two kinds of history used by Falcon's Mamba layers. Each later call reads one token and the
previous call's state. The app turns streamed token numbers back into text. This uses the same
[request protocol](contracts/requests.md) as the other engines.

## What to try next

- **AMD on Windows.** On a Strix Halo PC, ONNX Runtime DirectML 1.24.4 with DirectML 1.15.4 failed reading a
  Q4 prompt at `/model/layers.0/mamba/else/ssm/L` (`Trilu`, error `80070057`). Reading one token at a time
  avoided the error but the greedy tokens differed from CPU. Using a CPU prompt and DirectML decoding also
  diverged. The cause is unknown. Compare the first differing layer against CPU before enabling GPU execution.
  For native HIP, try one operation whose weights and output can stay on the device. Count the copies at
  the boundary with ONNX Runtime and verify its outputs before measuring speed.
- **Paging.** Falcon-H1 Tiny has no routed experts. Use a second fixture with a router that selects a subset
  of the weights. Check that only selected blocks are read. An operation using Strataq's expert cache must
  own those weights exclusively and wait for outstanding GPU reads before recycling a page. Check the answers
  against the original graph under forced eviction. Conversation paging also needs an attention operation
  that can read pages directly. This export passes whole tensors.
- **Pictures.** Start with a model that has a matching picture encoder. Verify image preparation, insertion
  positions and the shape of the vectors the decoder expects against its reference implementation. The
  existing picture request can carry vectors if that contract fits. Image generation remains separate.

## A possible next protocol

Keep the engine as a child process. A shared schema could generate C++ and TypeScript message types. Use a
versioned greeting to agree on features. Frame each message with bounded lengths for a UTF-8 JSON header
and an optional binary payload. For example, a generation request could carry the request ID and sampling
options in the header and a packed array of 32-bit token IDs in the payload. Ordinary text events stay readable.
Reserve standard error for diagnostics.

Keep cancellation by request ID. Require exactly one terminal event for each accepted request, even if
cancellation races with completion. Test fragmented reads, overlapping requests, invalid lengths and engine
exit. Put both transports behind the existing engine client and shared C++ command loop, then migrate one
engine at a time. The current release still uses the line protocol.
