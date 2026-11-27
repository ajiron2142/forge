package tools

import (
	"fmt"
	"strings"
)

// Diff renders a compact line diff (LCS-based) for approval prompts.
func Diff(oldS, newS string) string {
	a, b := splitLines(oldS), splitLines(newS)
	if len(a)*len(b) > 4_000_000 {
		return fmt.Sprintf("(large change: %d → %d lines; diff omitted)", len(a), len(b))
	}
	n, m := len(a), len(b)
	dp := make([][]int32, n+1)
	for i := range dp {
		dp[i] = make([]int32, m+1)
	}
	for i := n - 1; i >= 0; i-- {
		for j := m - 1; j >= 0; j-- {
			if a[i] == b[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}
	type op struct {
		kind byte
		text string
	}
	var ops []op
	i, j := 0, 0
	for i < n && j < m {
		switch {
		case a[i] == b[j]:
			ops = append(ops, op{' ', a[i]})
			i++
			j++
		case dp[i+1][j] >= dp[i][j+1]:
			ops = append(ops, op{'-', a[i]})
			i++
		default:
			ops = append(ops, op{'+', b[j]})
			j++
		}
	}
	for ; i < n; i++ {
		ops = append(ops, op{'-', a[i]})
	}
	for ; j < m; j++ {
		ops = append(ops, op{'+', b[j]})
	}

	const ctx = 3
	var sb strings.Builder
	changed := false
	for k := 0; k < len(ops); {
		if ops[k].kind != ' ' {
			changed = true
			fmt.Fprintf(&sb, "%c %s\n", ops[k].kind, ops[k].text)
			k++
			continue
		}
		start := k
		for k < len(ops) && ops[k].kind == ' ' {
			k++
		}
		run := ops[start:k]
		leading, trailing := start == 0, k == len(ops)
		if !leading && !trailing && len(run) <= 2*ctx {
			for _, o := range run {
				fmt.Fprintf(&sb, "  %s\n", o.text)
			}
			continue
		}
		head, tail := 0, 0
		if !leading {
			head = min(ctx, len(run)) // context after the previous change
		}
		if !trailing {
			tail = min(ctx, len(run)-head) // context before the next change
		}
		for _, o := range run[:head] {
			fmt.Fprintf(&sb, "  %s\n", o.text)
		}
		if hidden := len(run) - head - tail; hidden > 0 {
			fmt.Fprintf(&sb, "  ⋮ (%d unchanged)\n", hidden)
		}
		for _, o := range run[len(run)-tail:] {
			fmt.Fprintf(&sb, "  %s\n", o.text)
		}
	}
	if !changed {
		return "(no changes)"
	}
	return sb.String()
}

func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	return strings.Split(strings.TrimSuffix(s, "\n"), "\n")
}
