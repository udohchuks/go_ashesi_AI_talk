package llm

import (
	"bufio"
	"fmt"
	"os"
	"strings"
)

const DefaultPrompt = "In Go, concurrency is not"

// ReadPrompt returns flagValue if provided; otherwise it prompts you to type in the terminal.
// Pressing Enter on an empty line falls back to DefaultPrompt (handy safety net on stage).
func ReadPrompt(flagValue string) string {
	if strings.TrimSpace(flagValue) != "" {
		return flagValue
	}

	fmt.Printf("Prompt (Enter for %q): ", DefaultPrompt)
	scanner := bufio.NewScanner(os.Stdin)
	if scanner.Scan() {
		if text := strings.TrimSpace(scanner.Text()); text != "" {
			return text
		}
	}
	return DefaultPrompt
}
