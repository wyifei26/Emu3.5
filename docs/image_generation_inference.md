# Image Generation During Inference

This document explains how Emu3.5 generates images during the inference phase.

## Overview

Emu3.5 is a **native multimodal model** that generates images by autoregressively predicting **discrete visual tokens** within a unified vision-language vocabulary — the same next-token prediction mechanism used for text. During inference the pipeline can be summarised in five stages:

```
Input Text (+ optional reference images)
        │
        ▼
┌─────────────────────────┐
│ 1. Encode Reference     │  (optional) VQ-encode reference images
│    Images                │  into visual-token strings
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 2. Prepare Prompt &     │  Build conditional + unconditional
│    Unconditional IDs    │  input token sequences
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 3. Autoregressive       │  model.generate() with
│    Token Generation     │  Classifier-Free Guidance
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 4. Multimodal Decode    │  Parse output tokens into
│                         │  text, images, and CoT
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 5. Visual Token →       │  VQ-decode visual token
│    Pixel Image          │  indices back to RGB pixels
└─────────────────────────┘
```

Each stage is described in detail below, with references to the relevant source files.

---

## Stage 1 — Encode Reference Images

> **Source**: `src/utils/input_utils.py` — `build_image()`, `smart_resize()`, `format_image_string()`

When a reference image is provided (e.g. for X2I or visual-guidance tasks), it is first encoded into a string of discrete visual tokens so it can be included in the text prompt.

### 1.1 Smart Resize

```python
image = smart_resize(image, cfg.image_area)   # default area ≈ 518 400 px
```

The image is resized so that its total pixel area is close to `image_area` while preserving the aspect ratio. Both height and width are rounded to the nearest multiple of 16 (the VQ encoder's spatial down-sampling factor).

### 1.2 VQ Encode

```python
image_tensor = torch.tensor((np.array(image) / 127.5 - 1.0))   # normalise to [-1, 1]
_, _, token = vq_model.encode(image_tensor[None])                # returns (quant, loss, indices)
token = token[-1].view(h // 16, w // 16)                        # reshape to 2-D grid
```

The `IBQ` (Index-Based Quantisation) vision tokenizer (`src/vision_tokenizer/ibq.py`) encodes the image:

1. **Encoder** — A CNN-based encoder maps the image to a spatial feature map.
2. **Quant Conv** — A 1×1 convolution projects features to the codebook embedding dimension.
3. **Quantiser** (`IndexPropagationQuantize`) — Each spatial position is mapped to the nearest codebook entry, yielding a 2-D grid of integer indices.

### 1.3 Format as Token String

```python
format_image_string(tokenizer, token)
```

The 2-D index grid is serialised into a special-token string. For example, for a 55×73 image:

```
<|image start|>55*73<|image token|><|visual token 001234|><|visual token 005678|>...<|extra_200|>...<|image end|>
```

| Token | Meaning |
|-------|---------|
| `<\|image start\|>` (BOI) | Marks beginning of an image |
| `55*73` | Height × Width of the token grid |
| `<\|image token\|>` (IMG) | Separator before visual data |
| `<\|visual token XXXXXX\|>` | A single codebook index (zero-padded to 6 digits) |
| `<\|extra_200\|>` (EOL) | End-of-line — separates rows of the token grid |
| `<\|image end\|>` (EOI) | Marks end of the image |

---

## Stage 2 — Prepare Prompt and Unconditional IDs

> **Source**: `inference.py` — `inference()` function, lines 70-97

### 2.1 Build the Conditional Prompt

A task-specific template wraps the user's text:

```python
prompt = cfg.template.format(question=question)
```

For a text-to-image task the template looks like:

```
<|extra_203|>You are a helpful assistant for t2i task. USER: {question} ASSISTANT: <|extra_100|>
```

If reference images exist, the `<|IMAGE|>` placeholder is replaced with the encoded image string from Stage 1.

### 2.2 Build the Unconditional Prompt

Classifier-Free Guidance (CFG) requires an *unconditional* forward pass. The unconditional prompt removes the task-specific content:

```
<|extra_203|>You are a helpful assistant. USER:  ASSISTANT: <|extra_100|>
```

Both prompts are tokenized into `input_ids` and `unconditional_ids`.

---

## Stage 3 — Autoregressive Token Generation

> **Source**: `src/utils/generation_utils.py` — `generate()`, `non_streaming_generate()`
> **Source**: `src/utils/logits_processor.py` — `UnbatchedClassifierFreeGuidanceLogitsForVisualTokenWithDifferentialTopKProcessor`

### 3.1 Generation Loop

The model generates tokens autoregressively using HuggingFace's `model.generate()`:

```python
token_ids = model.generate(
    input_ids,
    generation_config,
    logits_processor=logits_processor,
)
```

The `GenerationConfig` contains sampling parameters (top-k, top-p, temperature, max tokens, etc.).

### 3.2 Classifier-Free Guidance (CFG)

The core of image quality control is the **logits processor**, which intercepts every token prediction step. It maintains two parallel KV caches:

| Stream | Purpose |
|--------|---------|
| **Conditional** | The main `model.generate()` forward pass with the full prompt |
| **Unconditional** | A shadow forward pass with the stripped prompt (no user text) |

At each step the logits processor:

1. **Detects mode** — Tracks whether the model is currently generating *text tokens* or *visual tokens* by watching for `BOI` / `EOI` markers.
2. **Applies CFG to visual tokens** — For visual tokens between `BOI` and `EOI`:
   ```
   guided_logits = unconditional_logits + guidance_scale × (conditional_logits − unconditional_logits)
   ```
3. **Enforces structural constraints** — The logits processor masks illegal tokens to maintain the image format:
   - After `BOI`: only height/width digits and `*` are allowed (or forced if `target_height`/`target_width` is set).
   - After `IMG`: only visual tokens (`<|visual token ...|>`) are allowed.
   - At every `width`-th visual token: force an `EOL` (end-of-line) token.
   - After `height × (width + 1)` visual tokens: force an `EOI` (end-of-image) token.

### 3.3 Differential Sampling

When `use_differential_sampling=True`, different sampling parameters are used for text and image tokens:

| Parameter | Text tokens | Image tokens |
|-----------|-------------|--------------|
| `top_k` | 1 024 | 5 120–10 240 |
| `top_p` | 0.9 | 1.0 |
| `temperature` | 1.0 | 1.0 |

This is implemented inside the logits processor which applies the appropriate top-k / top-p / temperature *before* returning the modified logits to the sampler.

### 3.4 Aspect Ratio Control

For T2I tasks the user can specify an aspect ratio (e.g. `"4:3"`, `"16:9"`, `"1:1"`). This is mapped to a fixed height×width pair in token-grid units (see `configs/example_config_t2i.py`):

```python
aspect_ratios = {
    "4:3":  "55*73",
    "16:9": "47*85",
    "1:1":  "64*64",
    ...
}
```

When `target_height` and `target_width` are set, the logits processor *forces* the model to output those exact dimension tokens right after `BOI`, ensuring the generated image has the requested aspect ratio.

---

## Stage 4 — Multimodal Decode

> **Source**: `src/utils/generation_utils.py` — `multimodal_decode()`, `decode_image()`

After generation, the raw output token IDs are decoded back to a string and then parsed into structured multimodal segments:

```python
result = tokenizer.decode(result_tokens, skip_special_tokens=False)
mm_out = multimodal_decode(result, tokenizer, vq_model)
```

The parser uses regex to split the output into typed chunks:

| Segment type | Delimiters | Content |
|-------------|------------|---------|
| `"text"` | Plain text between special tokens | Natural-language narration |
| `"image"` | `<\|image start\|>` … `<\|image end\|>` | Visual token grid → decoded to PIL Image |
| `"global_cot"` | `<\|extra_60\|>` … `<\|extra_61\|>` | Global chain-of-thought reasoning |
| `"image_cot"` | `<\|extra_50\|>` … `<\|extra_51\|>` | Per-image chain-of-thought reasoning |

---

## Stage 5 — Visual Tokens → Pixel Image

> **Source**: `src/utils/generation_utils.py` — `decode_image()`
> **Source**: `src/vision_tokenizer/ibq.py` — `IBQ.decode_code()`

The `decode_image()` function extracts the integer indices from the visual-token strings and converts them back to an RGB image:

### 5.1 Parse Visual Token Indices

```python
token_ids = re.findall(r"<\|visual token (\d+)\|>", row)
image = torch.tensor(image, dtype=torch.long)          # shape: (H, W)
```

Rows are split on `EOL` tokens, and within each row the 6-digit indices are extracted via regex.

### 5.2 Codebook Lookup

```python
quant_b = self.quantize.get_codebook_entry(code_b, shape=(1, H, W, 256))
```

Each integer index is mapped to its corresponding embedding vector via the VQ codebook, producing a `(1, embed_dim, H, W)` feature tensor.

### 5.3 Decode to Pixels

```python
quant = self.post_quant_conv(quant_b)   # project back to decoder channels
dec = self.decoder(quant)               # CNN decoder → pixel values in [-1, 1]
```

The decoder mirrors the encoder and up-samples the quantised features by 16× to produce a full-resolution image.

### 5.4 Convert to PIL Image

```python
image = Image.fromarray(
    ((image + 1.0) * 127.5).clamp(0, 255).numpy().astype(np.uint8)
)
```

The `[-1, 1]` float tensor is rescaled to `[0, 255]` uint8 and wrapped in a PIL Image.

---

## End-to-End Example (Text-to-Image)

```
User prompt: "A cat sitting on a rainbow"
        │
        ▼
Template: "<|extra_203|>You are a helpful assistant for t2i task.
           USER: A cat sitting on a rainbow ASSISTANT: <|extra_100|>"
        │
        ▼
Tokenize → input_ids  (conditional)
Tokenize → unconditional_ids  (no user text)
        │
        ▼
model.generate()  ←── logits_processor applies CFG + token masking
        │
        ▼
Output tokens: ... <|extra_50|>thinking...<|extra_51|>
               <|image start|>55*73<|image token|>
               <|visual token 003421|><|visual token 008912|>...
               <|extra_200|>...
               <|image end|> ...
        │
        ▼
multimodal_decode() → [("image_cot", "thinking..."), ("image", <PIL Image>)]
        │
        ▼
Save to protobuf (.pb) file → visualize with vis_proto.py
```

---

## Key Source Files

| File | Role |
|------|------|
| `inference.py` | Main entry point for the inference pipeline |
| `configs/config.py` | Base configuration (sampling, tokens, templates) |
| `configs/example_config_t2i.py` | Text-to-Image specific config with aspect ratios |
| `src/utils/input_utils.py` | Image encoding, smart resize, token string formatting |
| `src/utils/generation_utils.py` | `generate()`, `multimodal_decode()`, `decode_image()` |
| `src/utils/logits_processor.py` | CFG, differential sampling, structural token masking |
| `src/utils/model_utils.py` | Model / tokenizer / VQ model loading (`build_emu3p5()`) |
| `src/vision_tokenizer/ibq.py` | IBQ vision tokenizer (encode / decode / codebook) |
| `src/vision_tokenizer/modules/vqvae/quantize.py` | Vector quantisation codebook |
| `src/utils/painting_utils.py` | Protobuf serialisation of results |
| `src/utils/vis_proto.py` | Protobuf visualisation (images, text, video) |
