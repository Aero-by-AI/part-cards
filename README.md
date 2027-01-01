<p align="center"><img src="docs/banner.svg" alt="part-cards: says what each type of tensor in a model reads, writes and computes, with the line of engine code that shows it" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="GPU: not needed" src="https://img.shields.io/badge/GPU-not%20needed-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**part-cards** opens a GGUF file and explains its parts: what each type of tensor reads, what it writes, its formula and what to expect when it goes up, down or to zero. Each card points to the line of engine code that shows it.

<p align="center"><img src="docs/page.jpg" alt="The page of part-cards" width="100%"></p>

<p align="center"><sub>Qwen4-35B-A3B: 882 tensors of 43 types. The strip on the right shows in which layers each one exists.</sub></p>

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## What you can see

- **The parts of your model**, grouped by family, with search by name.
- **The card of each one**, with its sources.
- **What was measured:** if live-weights left results of its tests in `tensor_names/`, they show up next to what the formula predicts. A measurement of one model never appears on another.

For a type that has no card, a local model can write a draft. The program looks for the lines where the engine uses the tensor, asks the model, and refuses a draft that quotes a line that is not in the code. A draft only becomes a card when you approve it.

## Quick start

You need Python 3 and the GGUF file. No engine and no GPU: the model is never loaded and the file is never written.

```
git clone https://github.com/Aero-by-AI/part-cards
cd part-cards
pip install -r requirements.txt
python live_weights_server.py /folder/with/your/models
```

Then open http://127.0.0.1:8772. The page answers only to this computer; to allow others, set `PESOS_REDES` with the networks you trust, such as `PESOS_REDES=127.0.0.0/8,192.168.1.0/24`. There is no password.

To write drafts you also need a model running on Gufo or llama.cpp, and the source folder of the engine in `PESOS_ENGINE_SOURCES`.

## Limits

- **What to expect comes from the formula, not from a test.** The page keeps the two apart.
- The cards were checked against the code that runs Qwen4. On another architecture the page warns that a card may not hold.
- The draft writer was tested with Qwen4-35B-A3B on Gufo: one card, accepted on the first try and in line with ours. Asked for in English, it came in Portuguese, so read a draft before you approve it.

## Run the tests

```
python tests.py
```

They use small files made on the spot, without a model.

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**part-cards** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). It is the **Part cards** tab of [live-weights](https://github.com/Aero-by-AI/live-weights), with the same code and the same screen, running on its own.

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). Other ideas of ours in that project, with the name each one has there:

- **Partial load:** send layers from VRAM to RAM and back while the model stays loaded, or start the engine from a skeleton, a copy of the model that is almost empty, and pull in only the weights you want.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.
- **Debugger:** stop a running model at a layer, look at its state, change it and let it go on.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

The code is our own; no third-party file was copied. The GGUF format and the tensor names come from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) (MIT). The model in the picture is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen (Apache-2.0).

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): everything a GGUF file says about a model.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): finds which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): shows how long each SSM head of a model tends to remember, from the model file alone.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): reads and edits the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): lets the model work on its own weights inside a closed box, and undoes everything at the end.

## Updates

- **30 Dec 2026:** First public version, taken from live-weights.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
