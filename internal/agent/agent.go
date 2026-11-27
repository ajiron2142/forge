// Package agent runs the model ↔ tools loop with permissions, approvals,
// prompt caching, budgets and an audit trail.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/ajiron2142/forge/internal/llm"
	"github.com/ajiron2142/forge/internal/tools"
)

// Approver is asked before an "ask" tool runs. preview is a diff or command.
type Approver func(tool, preview string) bool

// ErrBudget is returned when the token budget is spent.
var ErrBudget = errors.New("token budget exhausted")

// Agent holds one session's settings and running totals.
type Agent struct {
	Client      *llm.Client
	Model       string
	MaxTokens   int
	System      string
	Tools       []tools.Spec
	Perms       map[string]string // tool -> allow|ask|deny
	Approve     Approver
	MaxSteps    int
	TokenBudget int
	Cache       bool
	Audit       *Audit
	Out         io.Writer

	Usage llm.Usage
}

func (a *Agent) perm(t tools.Spec) string {
	if p, ok := a.Perms[t.Name]; ok {
		return p
	}
	if t.Mutating {
		return "ask"
	}
	return "allow"
}

// Offered returns the tools the model is told about. Denied tools are never
// offered, so the model can't even try them.
func (a *Agent) Offered() []tools.Spec {
	var out []tools.Spec
	for _, t := range a.Tools {
		if a.perm(t) != "deny" {
			out = append(out, t)
		}
	}
	return out
}

// Run sends prompt after history and loops until the model stops calling
// tools. It returns the full updated history so chat can continue.
func (a *Agent) Run(ctx context.Context, history []llm.Message, prompt string) ([]llm.Message, error) {
	msgs := append(history, llm.Message{Role: "user", Content: []json.RawMessage{llm.TextBlock(prompt)}})
	a.Audit.Log("prompt", map[string]any{"model": a.Model, "text": clip(prompt, 4000)})

	offered := a.Offered()
	byName := map[string]tools.Spec{}
	defs := make([]llm.Tool, 0, len(offered))
	for _, t := range offered {
		byName[t.Name] = t
		defs = append(defs, llm.Tool{Name: t.Name, Description: t.Description, InputSchema: t.Schema})
	}
	if a.Cache && len(defs) > 0 {
		defs[len(defs)-1].CacheControl = llm.Ephemeral
	}

	for step := 1; step <= a.MaxSteps; step++ {
		req := llm.Request{Model: a.Model, MaxTokens: a.MaxTokens, Messages: msgs, Tools: defs}
		if a.System != "" {
			sys := llm.Block{Type: "text", Text: a.System}
			if a.Cache {
				sys.CacheControl = llm.Ephemeral
			}
			req.System = []llm.Block{sys}
		}
		if a.Cache {
			req.Messages = withCacheOnLast(msgs)
		}

		resp, err := a.Client.Create(ctx, req)
		if err != nil {
			a.Audit.Log("error", map[string]any{"step": step, "error": err.Error()})
			return msgs, err
		}
		a.Usage.Add(resp.Usage)
		a.Audit.Log("response", map[string]any{"step": step, "stop_reason": resp.StopReason, "usage": resp.Usage})

		if len(resp.Content) > 0 {
			msgs = append(msgs, llm.Message{Role: "assistant", Content: resp.Content})
		}
		blocks, err := resp.Blocks()
		if err != nil {
			return msgs, err
		}

		var results []json.RawMessage
		for _, b := range blocks {
			switch b.Type {
			case "text":
				if strings.TrimSpace(b.Text) != "" {
					fmt.Fprintln(a.Out, b.Text)
				}
			case "tool_use":
				results = append(results, a.callTool(ctx, b, byName))
			}
		}
		if len(results) == 0 {
			if resp.StopReason == "max_tokens" {
				fmt.Fprintln(a.Out, "(response hit max_tokens)")
			}
			return msgs, nil
		}
		msgs = append(msgs, llm.Message{Role: "user", Content: results})

		if a.TokenBudget > 0 && a.Usage.Total() >= a.TokenBudget {
			a.Audit.Log("budget", map[string]any{"used": a.Usage.Total(), "budget": a.TokenBudget})
			return msgs, fmt.Errorf("%w (%d of %d tokens)", ErrBudget, a.Usage.Total(), a.TokenBudget)
		}
	}
	return msgs, fmt.Errorf("stopped after %d steps (max_steps)", a.MaxSteps)
}

func (a *Agent) callTool(ctx context.Context, b llm.Block, byName map[string]tools.Spec) json.RawMessage {
	fail := func(msg string) json.RawMessage {
		fmt.Fprintf(a.Out, "  ✗ %s: %s\n", b.Name, msg)
		a.Audit.Log("tool_error", map[string]any{"tool": b.Name, "input": clip(string(b.Input), 4000), "error": msg})
		return llm.ToolResultBlock(b.ID, "error: "+msg, true)
	}
	spec, ok := byName[b.Name]
	if !ok {
		return fail("unknown or disabled tool")
	}
	input := b.Input
	if len(input) == 0 {
		input = json.RawMessage(`{}`)
	}

	approved := "auto"
	if a.perm(spec) == "ask" {
		preview := spec.Name + " " + clip(string(input), 500)
		if spec.Preview != nil {
			p, err := spec.Preview(input)
			if err != nil {
				return fail(err.Error())
			}
			preview = p
		}
		if a.Approve == nil || !a.Approve(spec.Name, preview) {
			a.Audit.Log("denied", map[string]any{"tool": spec.Name, "input": clip(string(input), 4000)})
			return llm.ToolResultBlock(b.ID, "error: the user declined this action. Ask what they want instead.", true)
		}
		approved = "user"
	}

	fmt.Fprintf(a.Out, "  → %s %s\n", spec.Name, clip(oneLine(string(input)), 120))
	out, err := spec.Run(ctx, input)
	if err != nil {
		return fail(err.Error())
	}
	a.Audit.Log("tool", map[string]any{"tool": spec.Name, "approved": approved, "input": clip(string(input), 4000), "output": clip(out, 4000)})
	return llm.ToolResultBlock(b.ID, clip(out, 50000), false)
}

// withCacheOnLast returns a copy of msgs with a cache breakpoint on the last
// block, so each step re-reads the conversation so far from cache.
func withCacheOnLast(msgs []llm.Message) []llm.Message {
	if len(msgs) == 0 {
		return msgs
	}
	out := make([]llm.Message, len(msgs))
	copy(out, msgs)
	last := out[len(out)-1]
	if len(last.Content) == 0 {
		return out
	}
	content := make([]json.RawMessage, len(last.Content))
	copy(content, last.Content)
	var m map[string]any
	if err := json.Unmarshal(content[len(content)-1], &m); err != nil {
		return out
	}
	m["cache_control"] = llm.Ephemeral
	b, err := json.Marshal(m)
	if err != nil {
		return out
	}
	content[len(content)-1] = b
	out[len(out)-1] = llm.Message{Role: last.Role, Content: content}
	return out
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func oneLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
