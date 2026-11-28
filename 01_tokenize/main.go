// Demo 1 (AFTER Slide 4 — Tokenization):
// Shows how text becomes integer token IDs, and why leading spaces matter.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/udohchuks/go_ashesi_AI_talk/pkg/llm"
)

func main() {
	modelPath := flag.String("model", os.Getenv("LLM_MODEL"), "path to local .gguf model")
	promptFlag := flag.String("prompt", "", "optional prompt (leave empty to type in terminal)")
	flag.Parse()

	model, err := llm.LoadModel(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	prompt := llm.ReadPrompt(*promptFlag)

	// 1. Tokenize the entire prompt.
	tokens := model.Tokenize(prompt, false)

	fmt.Printf("\nPrompt: %q\n", prompt)
	fmt.Printf("Tokens (%d):\n\n", len(tokens))
	fmt.Printf("  %-8s  %s\n", "TOKEN ID", "TEXT PIECE")
	fmt.Printf("  %-8s  %s\n", "--------", "----------")
	for _, id := range tokens {
		fmt.Printf("  %-8d  %q\n", id, model.Piece(id))
	}

	// 2. Quick gotcha: leading spaces change the token ID!
	fmt.Println("\nLeading space comparison:")
	for _, sample := range []string{" Go", "Go"} {
		ids := model.Tokenize(sample, false)
		fmt.Printf("  %-6q -> %v\n", sample, ids)
	}
}
