package llm

import (
	"fmt"
	"os"

	"github.com/hybridgroup/yzma/pkg/llama"
)

// Token is an integer ID pointing to one entry in the model's vocabulary.
type Token = llama.Token

// Model wraps a local LLM so each demo script stays short and readable.
type Model struct {
	model llama.Model
	ctx   llama.Context
	vocab llama.Vocab
}

// LoadModel loads the llama.cpp library and a local model file into memory.
// Set YZMA_LIB to the folder containing llama.dll / libllama.dylib / libllama.so.
func LoadModel(modelPath string) (*Model, error) {
	libPath := os.Getenv("YZMA_LIB")
	if libPath == "" {
		return nil, fmt.Errorf("YZMA_LIB is not set (point it to the folder with llama.dll / libllama.so)")
	}

	if err := llama.Load(libPath); err != nil {
		return nil, fmt.Errorf("load llama library: %w", err)
	}
	llama.LogSet(llama.LogSilent()) // Keep terminal output clean for live demos
	llama.Init()

	m, err := llama.ModelLoadFromFile(modelPath, llama.ModelDefaultParams())
	if err != nil {
		return nil, fmt.Errorf("load model file %q: %w", modelPath, err)
	}

	c, err := llama.InitFromModel(m, llama.ContextDefaultParams())
	if err != nil {
		llama.ModelFree(m)
		return nil, fmt.Errorf("create model context: %w", err)
	}

	return &Model{
		model: m,
		ctx:   c,
		vocab: llama.ModelGetVocab(m),
	}, nil
}

// Close releases native model memory.
func (m *Model) Close() {
	llama.Free(m.ctx)
	llama.ModelFree(m.model)
	llama.Close()
}

// VocabSize returns how many unique tokens the model knows (e.g. 32k–128k).
func (m *Model) VocabSize() int {
	return int(llama.VocabNTokens(m.vocab))
}

// Layers returns the number of transformer layers inside the model.
func (m *Model) Layers() int {
	return int(llama.ModelNLayer(m.model))
}

// Tokenize converts plain text into integer token IDs.
func (m *Model) Tokenize(text string, addBOS bool) []Token {
	return llama.Tokenize(m.vocab, text, addBOS, false)
}

// TokenizeChat wraps a user prompt in Qwen3's chat format and parses special control tokens
// so the model replies as an assistant instead of continuing the prompt text.
func (m *Model) TokenizeChat(prompt string) []Token {
	formatted := "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	return llama.Tokenize(m.vocab, formatted, false, true)
}

// Piece converts one token ID back into its text fragment.
func (m *Model) Piece(id Token) string {
	buf := make([]byte, 64)
	n := llama.TokenToPiece(m.vocab, id, buf, 0, true)
	if n <= 0 {
		return ""
	}
	return string(buf[:n])
}

// IsEnd reports whether the model emitted a stop / end-of-generation token.
func (m *Model) IsEnd(id Token) bool {
	return llama.VocabIsEOG(m.vocab, id)
}

// Forward passes one or more tokens through the model's weights and attention layers.
func (m *Model) Forward(tokens []Token) error {
	batch := llama.BatchGetOne(tokens)
	_, err := llama.Decode(m.ctx, batch)
	return err
}

// GetLogits returns the final layer's raw score for every token in the vocabulary.
func (m *Model) GetLogits() ([]float32, error) {
	// -1 means: give me the scores produced for the last token we just fed in.
	return llama.GetLogitsIth(m.ctx, -1, m.VocabSize())
}
