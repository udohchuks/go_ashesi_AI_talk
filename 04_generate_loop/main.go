// Demo 4 (AFTER Slide 7 — Sampling & The Go for-Loop):
// The complete autoregressive loop. Compare --temp=0.0 (deterministic) vs --temp=1.2 (creative).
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
	chatMode := flag.Bool("chat", true, "wrap prompt in chat format so the model replies like ChatGPT")
	temp := flag.Float64("temp", 0.0, "sampling temperature (0.0 = greedy, 1.2 = creative)")
	topP := flag.Float64("top-p", 0.9, "nucleus sampling threshold")
	maxTokens := flag.Int("max-tokens", 80, "maximum tokens to generate")
	slowMo := flag.Duration("slow-mo", 100*time.Millisecond, "pause between tokens so the audience can watch")
	flag.Parse()

	model, err := llm.LoadModel(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	prompt := llm.ReadPrompt(*promptFlag)

	// 1. Tokenize prompt and run it through the model once.
	var tokens []llm.Token
	if *chatMode {
		tokens = model.TokenizeChat(prompt)
	} else {
		tokens = model.Tokenize(prompt, true)
	}
	if err := model.Forward(tokens); err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\n[temp=%.1f, top_p=%.1f]\n", *temp, *topP)
	if !*chatMode {
		fmt.Print(prompt)
	}

	// 2. The Token Loop: score -> sample -> print -> feed back in -> repeat.
	for i := 0; i < *maxTokens; i++ {
		logits, err := model.GetLogits()
		if err != nil {
			log.Fatal(err)
		}

		next := llm.Sample(logits, *temp, *topP)
		if model.IsEnd(next) {
			break
		}

		fmt.Print(model.Piece(next))
		if *slowMo > 0 {
			time.Sleep(*slowMo)
		}

		// Feed ONLY the new token back in for the next iteration.
		if err := model.Forward([]llm.Token{next}); err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println()
}
