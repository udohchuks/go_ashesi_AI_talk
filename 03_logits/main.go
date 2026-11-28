// Demo 3 (AFTER Slide 6 — Final Layer Scores & Softmax):
// Freezes right before token #1 and prints the Top 5 next-token probabilities.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/udohchuks/go_ashesi_AI_talk/pkg/llm"
)

func main() {
	modelPath := flag.String("model", os.Getenv("LLM_MODEL"), "path to local .gguf model")
	promptFlag := flag.String("prompt", "", "optional prompt (leave empty to type in terminal)")
	topK := flag.Int("top", 5, "number of top candidates to display")
	flag.Parse()

	model, err := llm.LoadModel(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	prompt := llm.ReadPrompt(*promptFlag)

	// 1. Tokenize and run the prompt through the model.
	tokens := model.Tokenize(prompt, true)
	if err := model.Forward(tokens); err != nil {
		log.Fatal(err)
	}

	// 2. Read raw scores (logits) from the final layer, one per vocab word.
	logits, err := model.GetLogits()
	if err != nil {
		log.Fatal(err)
	}

	// 3. Apply Softmax in pure Go to get percentages that sum to 100%.
	probs := llm.Softmax(logits, 1.0)
	top := llm.TopK(probs, *topK)

	fmt.Printf("\nPrompt: %q\n", prompt)
	fmt.Printf("Vocab scored: %d candidate tokens\n\n", len(logits))
	fmt.Printf("  %-4s %-16s %-8s %s\n", "RANK", "NEXT TOKEN", "PROB", "BAR")
	fmt.Printf("  %-4s %-16s %-8s %s\n", "----", "----------", "----", "---")
	for i, c := range top {
		barLen := int(c.Prob * 30)
		bar := strings.Repeat("█", max(1, barLen))
		fmt.Printf("  #%-3d %-16q %5.1f%%   %s\n", i+1, model.Piece(c.ID), c.Prob*100, bar)
	}
}
