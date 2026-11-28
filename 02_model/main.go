// Demo 2 (AFTER Slide 5 — Embeddings & The Model):
// Loads the local model and passes our tokenized prompt through its layers.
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
	fmt.Printf("  Vocabulary size : %d tokens\n", model.VocabSize())
	fmt.Printf("  Model layers    : %d layers\n\n", model.Layers())

	prompt := llm.ReadPrompt(*promptFlag)

	// Turn text into token IDs, then pass them through the model.
	tokens := model.Tokenize(prompt, true)
	fmt.Printf("Passing %d tokens through the model...\n", len(tokens))

	fwdStart := time.Now()
	if err := model.Forward(tokens); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Forward pass done in %v — ready to read final layer scores!\n", time.Since(fwdStart).Round(time.Millisecond))
}
