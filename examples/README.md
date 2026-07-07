# Examples

Runnable, self-contained scripts. They synthesize their own audio, so no data
download is needed.

| script | what it shows |
| --- | --- |
| `encode_decode.py` | fit a codec on tones, encode/decode, and print SNR/SI-SDR at several bitrates |
| `train_codebook.py` | fit and save a codec, then report per-stage codebook perplexity/usage |
| `streaming_demo.py` | encode/decode in chunks and check it matches the batch path |

```bash
python examples/encode_decode.py
python examples/train_codebook.py
python examples/streaming_demo.py
```
