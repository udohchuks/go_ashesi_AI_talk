# Weight to Word — Go × Local LLMs

Live demo code and binaries for the **Weight to Word** talk (*"Have you ever wondered how ChatGPT works?"*).
Built in pure Go using [`yzma`](https://github.com/hybridgroup/yzma) (no CGO / no C compiler required).

---

## Project Layout

| Stage | Binary (Windows) | Source | What It Shows |
| --- | --- | --- | --- |
| **0. Before breakdown (Slide 2)** | `.\bin\00_demo_before.exe` | `00_demo_before/main.go` | Runs the local model in chat mode (`--chat=true`) and streams replies live |
| **1. Tokenization (After Slide 4)** | `.\bin\01_tokenize.exe` | `01_tokenize/main.go` | Splits your prompt into integer token IDs + `" Go"` vs `"Go"` |
| **2. Embeddings & Model (After Slide 5)** | `.\bin\02_model.exe` | `02_model/main.go` | Loads the model, prints a visual diagram, and shows raw logits with their token IDs |
| **3. Final Layer Scores (After Slide 6)** | `.\bin\03_logits.exe` | `03_logits/main.go` | Freezes before token #1, applies `Softmax` in Go, prints Top-5 probability bars |
| **4. Sampling & Loop (After Slide 7)** | `.\bin\04_generate_loop.exe` | `04_generate_loop/main.go` | Explicit Go `for`-loop comparing `--temp=0.0` vs `--temp=1.2` (`--chat=true` by default) |
| **Shared Package** | — | `pkg/llm/` | Thin `llama.cpp` wrapper (`model.go`), pure-Go `Softmax`/`Sample` (`math.go`), terminal prompt (`prompt.go`) |

---

## Quick Start — Run the Pre-Built Binaries (Windows PowerShell)

No Go installation required if you use the pre-built Windows binaries in `bin\`.

### 1. Clone the repository
```powershell
git clone https://github.com/udohchuks/go_ashesi_AI_talk.git
cd go_ashesi_AI_talk
```

### 2. Download `llama.dll` into `.\lib\`
```powershell
$rel = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12823" -Headers @{"User-Agent"="PowerShell"}
$asset = $rel.assets | Where-Object { $_.name -match "bin-win-cpu-x64\.zip$" } | Select-Object -First 1
curl.exe -L -o llama-win.zip $asset.browser_download_url
mkdir lib -Force | Out-Null
Expand-Archive -Path llama-win.zip -DestinationPath .\lib -Force
Remove-Item llama-win.zip
```

### 3. Download the small local model (`Qwen3-0.6B-Q4_K_M.gguf`, ~397 MB) into `.\models\`
```powershell
mkdir models -Force | Out-Null
curl.exe -L -o .\models\Qwen3-0.6B-Q4_K_M.gguf "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
```

### 4. Load the terminal environment once
```powershell
. .\env.ps1
```
*(Notice the dot + space before `.\env.ps1`!)*

### 5. Run any stage and type your prompt live
Press **Enter** on a blank line to use the default prompt `"In Go, concurrency is not"`.
`00_demo_before` and `04_generate_loop` run in **chat mode** by default (pass `--chat=false` for raw sentence completion).

```powershell
.\bin\00_demo_before.exe                           # Slide 2 — chat mode stream
.\bin\01_tokenize.exe                              # After Slide 4 — Token IDs
.\bin\02_model.exe                                 # After Slide 5 — Model diagram & raw logits
.\bin\03_logits.exe                                # After Slide 6 — Top-5 Softmax scores
.\bin\04_generate_loop.exe --temp=0.0              # After Slide 7 — Greedy (identical every run)
.\bin\04_generate_loop.exe --temp=1.2              # After Slide 7 — Creative (weighted dice roll)
.\bin\04_generate_loop.exe --chat=false --temp=0.0 # Optional: raw sentence completion mode
```

---

## Building From Source (Go 1.26+ — Windows / macOS / Linux)

If you want to modify the code or build on macOS/Linux:

```sh
go mod tidy
go build -o bin/00_demo_before ./00_demo_before
go build -o bin/01_tokenize ./01_tokenize
go build -o bin/02_model ./02_model
go build -o bin/03_logits ./03_logits
go build -o bin/04_generate_loop ./04_generate_loop
```

On macOS/Linux, set `YZMA_LIB` (folder containing `libllama.dylib` or `libllama.so`) and `LLM_MODEL` (path to `.gguf`), then run `./bin/00_demo_before`, etc.
