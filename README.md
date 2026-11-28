# SLM

A small language model written in pure C11 and trained from scratch. The
transformer, backpropagation, AdamW optimizer, checkpoints, and text generation
are implemented in [one source file](src/slm.c), using the standard C library.

The default model has 135,168 parameters, two transformer layers, four attention
heads, and a 64-byte context. Model dimensions are configurable.

## Build

Windows (PowerShell):

```powershell
.\build.ps1
```

If you need a compiler, run `.\setup-compiler.ps1` first. Linux/macOS: `make`.

## Train and chat

```powershell
New-Item -ItemType Directory -Force checkpoints | Out-Null
.\build\slm.exe train --data data/train.txt --out checkpoints/slm.bin --steps 1000
.\build\slm.exe chat --model checkpoints/slm.bin
```

Continue training:

```powershell
.\build\slm.exe train --data data/train.txt --resume checkpoints/slm.bin --steps 1000
```

Use your own UTF-8 text with `--data` and a new checkpoint path with `--out`.
`--steps` means additional updates; resuming requires the same corpus.
Windows launchers for training and chat are included. On Linux/macOS, use
`./build/slm` in place of `.\build\slm.exe`.

Run `slm selftest` to check gradients, causal attention, and checkpoint recovery.
`slm help` lists all options. Windows users can run `.\verify.ps1` for extra checks.

This is a CPU learning project. The included text is a small starter corpus;
useful conversation needs substantially more data and training.
