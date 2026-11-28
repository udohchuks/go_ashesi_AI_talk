// Demo 0 (BEFORE the breakdown — Slide 2):
// Runs a small language model locally and streams the completion to stdout.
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
	maxTokens := flag.Int("max-tokens", 80, "maximum tokens to generate")
	flag.Parse()

	// Load the model first so it is already warmed up when you switch to the terminal.
	model, err := llm.LoadModel(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	fmt.Println("Model ready!")
	prompt := llm.ReadPrompt(*promptFlag)

	// Feed the prompt into the model.
	var tokens []llm.Token
	if *chatMode {
		tokens = model.TokenizeChat(prompt)
		fmt.Println()
	} else {
		tokens = model.Tokenize(prompt, true)
		fmt.Print("\n" + prompt)
	}
	if err := model.Forward(tokens); err != nil {
		log.Fatal(err)
	}

	// Stream generated words one token at a time.
	for i := 0; i < *maxTokens; i++ {
		logits, err := model.GetLogits()
		if err != nil {
			log.Fatal(err)
		}

		next := llm.Sample(logits, 0.0, 0.9)
		if model.IsEnd(next) {
			break
		}

		fmt.Print(model.Piece(next))
		time.Sleep(40 * time.Millisecond)

		if err := model.Forward([]llm.Token{next}); err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println()
}
