// Demo 2 (AFTER Slide 5 — Embeddings & The Model):
// Loads the local model, passes our tokenized prompt through its layers,
// and shows a peek at the raw numerical scores the model outputs.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/udohchuks/go_ashesi_AI_talk/pkg/llm"
)

func main() {
	modelPath := flag.String("model", os.Getenv("LLM_MODEL"), "path to local .gguf model")
	promptFlag := flag.String("prompt", "", "optional prompt (leave empty to type in terminal)")
	flag.Parse()

	start := time.Now()
	model, err := llm.LoadModel(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	fmt.Printf("Model loaded in %v\n", time.Since(start).Round(time.Millisecond))
	prompt := llm.ReadPrompt(*promptFlag)

	// 1. Convert text into token IDs.
	tokens := model.Tokenize(prompt, true)

	// 2. Pass tokens through the model's weights & attention layers.
	fwdStart := time.Now()
	if err := model.Forward(tokens); err != nil {
		log.Fatal(err)
	}
	fwdTime := time.Since(fwdStart).Round(time.Millisecond)

	// 3. Peek at the raw output from the final layer (1 score per word in vocab).
	logits, err := model.GetLogits()
	if err != nil {
		log.Fatal(err)
	}

	// Print a clean visual summary of what just happened inside the model.
	fmt.Println()
	fmt.Printf("  Input tokens : %v  (%d tokens)\n", tokens, len(tokens))
	fmt.Println("       │")
	fmt.Println("       ▼")
	fmt.Println("  ┌──────────────────────────────────────────────────────────┐")
	fmt.Printf("  │  THE MODEL  (%2d layers • %-6d vocab tokens)            │\n", model.Layers(), model.VocabSize())
	fmt.Println("  │  Embeddings → Attention connects tokens → Final Layer    │")
	fmt.Println("  └──────────────────────────────────────────────────────────┘")
	fmt.Printf("       │  (forward pass: %v)\n", fwdTime)
	fmt.Println("       ▼")
	fmt.Printf("  Raw Output   : []float32 with %d scores (1 per vocab word)\n", len(logits))
	fmt.Printf("  First 6 raw  : [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f, ...]\n\n",
		logits[0], logits[1], logits[2], logits[3], logits[4], logits[5])

	// Also show the single highest-scoring raw logit as a teaser for Demo 3.
	bestID := llm.Sample(logits, 0.0, 1.0)
	fmt.Printf("  Highest raw score : %.2f  ->  token %d (%q)\n", logits[bestID], bestID, model.Piece(bestID))
}
