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
	fmt.Printf("  Raw Output   : []float32 with %d scores (1 per vocab word)\n\n", len(logits))

	// Show the first 5 slots of the raw logits slice alongside their vocab token.
	fmt.Println("  Sample raw scores (by vocab index):")
	for i := 0; i < 5 && i < len(logits); i++ {
		id := llm.Token(i)
		fmt.Printf("    token %-6d %-12q -> raw logit %6.2f\n", id, model.Piece(id), logits[i])
	}

	// Show the Top 5 highest raw logits (before Softmax converts them to % in Demo 3).
	rawScores := make([]float64, len(logits))
	for i, v := range logits {
		rawScores[i] = float64(v)
	}
	fmt.Println("\n  Top 5 raw logits (before Softmax):")
	for rank, c := range llm.TopK(rawScores, 5) {
		fmt.Printf("    #%-2d token %-6d %-14q -> raw logit %6.2f\n", rank+1, c.ID, model.Piece(c.ID), c.Prob)
	}
}
