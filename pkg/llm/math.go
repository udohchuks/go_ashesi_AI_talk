package llm

import (
	"math"
	"math/rand"
	"sort"
)

// Candidate pairs a token ID with its Softmax probability (0.0 to 1.0).
type Candidate struct {
	ID   Token
	Prob float64
}

// Softmax turns raw model scores (logits) into probabilities that sum to 1.0.
func Softmax(logits []float32, temp float64) []float64 {
	if temp <= 0 {
		temp = 1.0
	}

	// Subtract max logit first for numerical stability (prevents overflow in math.Exp).
	maxVal := float64(logits[0])
	for _, v := range logits[1:] {
		if float64(v) > maxVal {
			maxVal = float64(v)
		}
	}

	probs := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp((float64(v) - maxVal) / temp)
		probs[i] = e
		sum += e
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

// TopK returns the k highest-probability next-token candidates.
func TopK(probs []float64, k int) []Candidate {
	all := make([]Candidate, len(probs))
	for i, p := range probs {
		all[i] = Candidate{ID: Token(i), Prob: p}
	}
	sort.Slice(all, func(i, j int) bool {
		return all[i].Prob > all[j].Prob
	})
	if k > len(all) {
		k = len(all)
	}
	return all[:k]
}

// Sample picks one next token from raw logits.
//   - temp == 0: Greedy (always picks the #1 highest-scoring token).
//   - temp > 0:  Weighted dice roll across the top-p probability mass.
func Sample(logits []float32, temp float64, topP float64) Token {
	// Greedy decoding: deterministic argmax.
	if temp <= 0 {
		bestID := Token(0)
		bestScore := logits[0]
		for i, score := range logits[1:] {
			if score > bestScore {
				bestScore = score
				bestID = Token(i + 1)
			}
		}
		return bestID
	}

	// Temperature + Top-P (nucleus) sampling.
	probs := Softmax(logits, temp)
	ranked := TopK(probs, 50)

	// Keep only the top candidates whose cumulative probability reaches topP.
	var cutoff []Candidate
	var total float64
	for _, c := range ranked {
		cutoff = append(cutoff, c)
		total += c.Prob
		if total >= topP {
			break
		}
	}

	// Roll weighted dice across the kept candidates.
	r := rand.Float64() * total
	for _, c := range cutoff {
		r -= c.Prob
		if r <= 0 {
			return c.ID
		}
	}
	return cutoff[0].ID
}
