package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"sort"
	"strings"
	"time"

	"github.com/ajiron2142/forge/internal/config"
	"github.com/ajiron2142/forge/internal/llm"
)

type doctorOpts struct {
	cache    bool // test caching even if the profile has it off
	features bool // probe optional API features
}

// checker prints results and counts failures. Only "fail" affects the exit code.
type checker struct {
	out    io.Writer
	failed int
	warned int
}

func (c *checker) section(s string)        { fmt.Fprintf(c.out, "\n%s\n", s) }
func (c *checker) ok(f string, a ...any)   { fmt.Fprintf(c.out, "  ✓ "+f+"\n", a...) }
func (c *checker) info(f string, a ...any) { fmt.Fprintf(c.out, "  – "+f+"\n", a...) }
func (c *checker) warn(f string, a ...any) {
	c.warned++
	fmt.Fprintf(c.out, "  ! "+f+"\n", a...)
}
func (c *checker) fail(f string, a ...any) {
	c.failed++
	fmt.Fprintf(c.out, "  ✗ "+f+"\n", a...)
}

// errLine renders an error plus an actionable hint.
func errLine(err error) string {
	msg := err.Error()
	if len(msg) > 220 {
		msg = msg[:220] + "…"
	}
	if h := hint(err); h != "" {
		return msg + "\n      → " + h
	}
	return msg
}

func hint(err error) string {
	var ae *llm.APIError
	if errors.As(err, &ae) {
		body := strings.ToLower(ae.Body)
		switch {
		case ae.Status == 401 || ae.Status == 403:
			return "key rejected: check the key env var and auth mode (x-api-key for Anthropic, bearer for LiteLLM)"
		case ae.Status == 404:
			return "endpoint not found: base_url should be the API root; for LiteLLM, make sure its Anthropic-compatible /v1/messages endpoint is enabled"
		case strings.Contains(body, "credit") || strings.Contains(body, "billing"):
			return "out of API credit or billing not set up"
		case ae.Status == 400 && strings.Contains(body, "model"):
			return "model not recognized: check the profile's models map against the backend's model names"
		case ae.Status == 429:
			return "rate limited: try again shortly"
		}
		return ""
	}
	if errors.Is(err, llm.ErrEgressBlocked) {
		return "blocked by forge's host guard (the server tried to redirect elsewhere)"
	}
	var ne net.Error
	if errors.As(err, &ne) || strings.Contains(err.Error(), "no such host") || strings.Contains(err.Error(), "connection refused") {
		return "can't reach the host: check VPN, proxy settings, DNS, or base_url"
	}
	return ""
}

// cmdDoctor checks every profile with every check. -p limits it to one.
// A profile whose key isn't set is skipped when checking all profiles (you
// might only have home keys at home), but fails when you ask for it by name.
func cmdDoctor(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("doctor", flag.ContinueOnError)
	only := fs.String("p", "", "check only this profile")
	cfgPath := fs.String("config", config.DefaultPath(), "config path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cfg, err := config.Load(*cfgPath)
	if err != nil {
		return err
	}
	names := cfg.Names()
	if *only != "" {
		if _, _, err := cfg.Profile(*only); err != nil {
			return err
		}
		names = []string{*only}
	}

	var failedProfiles, skipped []string
	checked := 0
	for i, name := range names {
		prof := cfg.Profiles[name]
		if i > 0 {
			fmt.Println("\n" + strings.Repeat("─", 60))
		}
		fmt.Printf("profile %s → %s (auth: %s)\n", name, prof.BaseURL, prof.Auth)
		c := &checker{out: os.Stdout}

		c.section("setup")
		setupChecks(c, prof)
		key := os.Getenv(prof.APIKeyEnv)
		if key == "" {
			if *only == "" {
				c.info("$%s is not set: skipping this profile's backend checks", prof.APIKeyEnv)
				skipped = append(skipped, name)
				if c.failed > 0 {
					failedProfiles = append(failedProfiles, name)
				}
				continue
			}
			c.fail("$%s is not set", prof.APIKeyEnv)
			failedProfiles = append(failedProfiles, name)
			continue
		}
		c.ok("$%s is set", prof.APIKeyEnv)

		client, err := llm.New(prof.BaseURL, key, prof.Auth == "bearer")
		if err != nil {
			return err
		}
		client.MaxRetries = 0
		runDoctor(ctx, c, prof, client, doctorOpts{cache: true, features: true})
		checked++
		if c.failed > 0 {
			failedProfiles = append(failedProfiles, name)
		}
	}

	fmt.Println("\n" + strings.Repeat("─", 60))
	if len(skipped) > 0 {
		fmt.Printf("skipped (no key set): %s\n", strings.Join(skipped, ", "))
	}
	switch {
	case len(failedProfiles) > 0:
		return fmt.Errorf("problems in: %s", strings.Join(failedProfiles, ", "))
	case checked == 0:
		return fmt.Errorf("no profile could be checked: set at least one profile's key")
	}
	fmt.Println("all required checks passed")
	return nil
}

func setupChecks(c *checker, prof config.Profile) {
	dir := prof.AuditDir
	if dir == "" {
		dir = defaultAuditDir()
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		c.fail("audit dir %s: %v", dir, err)
	} else if f, err := os.CreateTemp(dir, ".doctor-*"); err != nil {
		c.fail("audit dir %s is not writable: %v", dir, err)
	} else {
		f.Close()
		os.Remove(f.Name())
		c.ok("audit dir writable (%s)", dir)
	}

	if _, ok := prof.Models[prof.DefaultModel]; !ok {
		c.warn("default_model %q is not an alias in models; it will be sent as a raw model ID", prof.DefaultModel)
	}

	switch prof.Shell {
	case "off":
		c.info("shell off: run_command is disabled")
	case "full":
		if _, err := exec.LookPath("sh"); err != nil {
			c.fail("shell is full but sh was not found")
		} else {
			c.ok("shell full: sh found")
		}
	case "allowlist":
		if len(prof.ShellAllowlist) == 0 {
			c.warn("shell is allowlist but shell_allowlist is empty: no command can run")
		}
		seen := map[string]bool{}
		for _, e := range prof.ShellAllowlist {
			f := strings.Fields(e)
			if len(f) == 0 || seen[f[0]] {
				continue
			}
			seen[f[0]] = true
			if _, err := exec.LookPath(f[0]); err != nil {
				c.warn("allowlisted command %q is not on PATH", f[0])
			} else {
				c.ok("allowlisted command %q found", f[0])
			}
		}
	}
}

var echoTool = llm.Tool{
	Name:        "doctor_echo",
	Description: "Health check. Echoes a value back.",
	InputSchema: json.RawMessage(`{"type":"object","properties":{"value":{"type":"string"}},"required":["value"]}`),
}

func userText(s string) llm.Message {
	return llm.Message{Role: "user", Content: []json.RawMessage{llm.TextBlock(s)}}
}

func firstToolUse(r *llm.Response) (llm.Block, bool) {
	blocks, _ := r.Blocks()
	for _, b := range blocks {
		if b.Type == "tool_use" {
			return b, true
		}
	}
	return llm.Block{}, false
}

// runDoctor runs the backend checks. Required checks call fail; feature probes
// only report, because forge doesn't depend on them yet.
func runDoctor(ctx context.Context, c *checker, prof config.Profile, client *llm.Client, o doctorOpts) {
	defModel := prof.ResolveModel("")

	c.section("backend (required)")

	// 1. Every model alias answers.
	aliases := make([]string, 0, len(prof.Models))
	for a := range prof.Models {
		aliases = append(aliases, a)
	}
	sort.Strings(aliases)
	var defUsage *llm.Usage
	for _, alias := range aliases {
		id := prof.Models[alias]
		start := time.Now()
		r, err := client.Create(ctx, llm.Request{Model: id, MaxTokens: 16, Messages: []llm.Message{userText("Reply with: OK")}})
		if err != nil {
			c.fail("model %-9s %s: %s", alias, id, errLine(err))
			continue
		}
		c.ok("model %-9s %s (%s)", alias, id, time.Since(start).Round(time.Millisecond))
		if id == defModel {
			u := r.Usage
			defUsage = &u
		}
	}
	if defUsage == nil && len(aliases) > 0 {
		if _, ok := prof.Models[prof.DefaultModel]; !ok {
			r, err := client.Create(ctx, llm.Request{Model: defModel, MaxTokens: 16, Messages: []llm.Message{userText("Reply with: OK")}})
			if err != nil {
				c.fail("default model %s: %s", defModel, errLine(err))
			} else {
				u := r.Usage
				defUsage = &u
			}
		}
	}

	// 2. Usage is reported, or budgets and cost tracking silently do nothing.
	if defUsage != nil {
		if defUsage.InputTokens+defUsage.OutputTokens == 0 {
			c.fail("backend reports no token usage: token_budget and cost tracking won't work")
		} else {
			c.ok("token usage reported (in=%d out=%d)", defUsage.InputTokens, defUsage.OutputTokens)
		}
	}

	// 3. Full tool round trip: tool_use → tool_result → final answer. This is
	// the agent loop's core; proxies sometimes mangle tool_result blocks.
	toolRoundTrip(ctx, c, client, defModel)

	// 4. Prompt caching, with breakpoints placed exactly where the agent puts them.
	if prof.PromptCaching || o.cache {
		cacheCheck(ctx, c, client, defModel, prof.PromptCaching)
	} else {
		c.info("prompt caching not tested")
	}

	if !o.features {
		c.section("features")
		c.info("skipped")
		return
	}
	c.section("features (optional; forge doesn't rely on these yet)")
	probeStreaming(ctx, c, client, defModel)
	probeThinking(ctx, c, client, defModel)
	probeCountTokens(ctx, c, client, defModel)
	probeModels(ctx, c, client, prof)
	probeVision(ctx, c, client, defModel)
	probeWebSearch(ctx, c, client, defModel)
}

func toolRoundTrip(ctx context.Context, c *checker, client *llm.Client, model string) {
	first := userText("Call doctor_echo with value=forge.")
	r1, err := client.Create(ctx, llm.Request{
		Model: model, MaxTokens: 256, Tools: []llm.Tool{echoTool},
		ToolChoice: &llm.ToolChoice{Type: "tool", Name: "doctor_echo"},
		Messages:   []llm.Message{first},
	})
	if err != nil {
		c.fail("tool use: %s", errLine(err))
		return
	}
	tu, ok := firstToolUse(r1)
	if !ok {
		c.fail("tool use: no tool_use block returned (stop_reason=%q)", r1.StopReason)
		return
	}
	r2, err := client.Create(ctx, llm.Request{
		Model: model, MaxTokens: 256, Tools: []llm.Tool{echoTool},
		Messages: []llm.Message{
			first,
			{Role: "assistant", Content: r1.Content},
			{Role: "user", Content: []json.RawMessage{llm.ToolResultBlock(tu.ID, "echo: forge-ok", false)}},
		},
	})
	if err != nil {
		c.fail("tool result round trip: %s", errLine(err))
		return
	}
	blocks, _ := r2.Blocks()
	for _, b := range blocks {
		if b.Type == "text" && strings.TrimSpace(b.Text) != "" {
			c.ok("tool round trip (tool_use → tool_result → answer)")
			return
		}
	}
	c.warn("tool round trip completed but the final reply had no text (stop_reason=%q)", r2.StopReason)
}

func cacheCheck(ctx context.Context, c *checker, client *llm.Client, model string, enabled bool) {
	filler := strings.Repeat("forge doctor cache probe: this paragraph exists only to exceed the minimum cacheable prompt length. ", 400)
	tool := echoTool
	tool.CacheControl = llm.Ephemeral
	msg := llm.Message{Role: "user", Content: []json.RawMessage{mustJSON(llm.Block{Type: "text", Text: "Reply with: OK", CacheControl: llm.Ephemeral})}}
	req := llm.Request{
		Model: model, MaxTokens: 8,
		System:   []llm.Block{{Type: "text", Text: filler, CacheControl: llm.Ephemeral}},
		Tools:    []llm.Tool{tool},
		Messages: []llm.Message{msg},
	}
	report := c.fail
	if !enabled {
		report = c.info
	}
	var last llm.Usage
	for i := 0; i < 2; i++ {
		r, err := client.Create(ctx, req)
		if err != nil {
			report("prompt caching: request with cache_control rejected: %s\n      → set prompt_caching: false", errLine(err))
			return
		}
		last = r.Usage
	}
	switch {
	case last.CacheReadInputTokens > 0 && enabled:
		c.ok("prompt caching works (cache_read=%d)", last.CacheReadInputTokens)
	case last.CacheReadInputTokens > 0:
		c.info("prompt caching works (cache_read=%d): you can set prompt_caching: true", last.CacheReadInputTokens)
	default:
		report("prompt caching: accepted but no cache reads on the second call; set prompt_caching: false")
	}
}

func mustJSON(v any) json.RawMessage {
	b, _ := json.Marshal(v)
	return b
}

func probeStreaming(ctx context.Context, c *checker, client *llm.Client, model string) {
	status, ctype, body, err := client.Raw(ctx, "POST", "/messages", map[string]any{
		"model": model, "max_tokens": 16, "stream": true,
		"messages": []map[string]any{{"role": "user", "content": "Reply with: OK"}},
	})
	switch {
	case err != nil:
		c.info("streaming: %s", errLine(err))
	case status != 200:
		c.info("streaming: HTTP %d", status)
	case strings.Contains(ctype, "text/event-stream") && strings.Contains(string(body), "message_start"):
		c.ok("streaming (SSE) works")
	default:
		c.info("streaming: unexpected response (content-type %q)", ctype)
	}
}

func probeThinking(ctx context.Context, c *checker, client *llm.Client, model string) {
	ask := userText("What is 17*23? Answer with just the number.")
	var r *llm.Response
	var err error
	var mode *llm.Thinking
	for _, t := range []*llm.Thinking{{Type: "enabled", BudgetTokens: 1024}, {Type: "adaptive"}} {
		r, err = client.Create(ctx, llm.Request{Model: model, MaxTokens: 2048, Thinking: t, Messages: []llm.Message{ask}})
		if err == nil {
			mode = t
			break
		}
	}
	if err != nil {
		c.info("extended thinking: not available: %s", errLine(err))
		return
	}
	blocks, _ := r.Blocks()
	var raw map[string]any
	hasSig := false
	for i, b := range blocks {
		if b.Type == "thinking" || b.Type == "redacted_thinking" {
			json.Unmarshal(r.Content[i], &raw)
			_, hasSig = raw["signature"]
			hasSig = hasSig || b.Type == "redacted_thinking"
		}
	}
	if !hasSig {
		c.info("extended thinking (%s): accepted, but no signed thinking block came back", mode.Type)
		return
	}
	c.ok("extended thinking (%s) returns signed thinking blocks", mode.Type)

	// Thinking + tools: signatures must survive being sent back unchanged.
	first := userText("Call doctor_echo with value=forge, then reply done.")
	r1, err := client.Create(ctx, llm.Request{Model: model, MaxTokens: 2048, Thinking: mode, Tools: []llm.Tool{echoTool}, Messages: []llm.Message{first}})
	if err != nil {
		c.info("thinking + tools: %s", errLine(err))
		return
	}
	tu, ok := firstToolUse(r1)
	if !ok {
		c.info("thinking + tools: model didn't call the tool; round trip not verified")
		return
	}
	_, err = client.Create(ctx, llm.Request{Model: model, MaxTokens: 2048, Thinking: mode, Tools: []llm.Tool{echoTool}, Messages: []llm.Message{
		first,
		{Role: "assistant", Content: r1.Content},
		{Role: "user", Content: []json.RawMessage{llm.ToolResultBlock(tu.ID, "echo: forge-ok", false)}},
	}})
	if err != nil {
		c.info("thinking + tools: round trip rejected (signatures may be altered by the backend): %s", errLine(err))
		return
	}
	c.ok("thinking signatures survive a tool round trip")
}

func probeCountTokens(ctx context.Context, c *checker, client *llm.Client, model string) {
	status, _, body, err := client.Raw(ctx, "POST", "/messages/count_tokens", map[string]any{
		"model": model, "messages": []map[string]any{{"role": "user", "content": "Hello, world"}},
	})
	if err != nil {
		c.info("token counting: %s", errLine(err))
		return
	}
	var out struct {
		InputTokens int `json:"input_tokens"`
	}
	if status == 200 && json.Unmarshal(body, &out) == nil && out.InputTokens > 0 {
		c.ok("token counting endpoint works (%d tokens)", out.InputTokens)
		return
	}
	c.info("token counting: not available (HTTP %d)", status)
}

func probeModels(ctx context.Context, c *checker, client *llm.Client, prof config.Profile) {
	status, _, body, err := client.Raw(ctx, "GET", "/models", nil)
	if err != nil {
		c.info("model list: %s", errLine(err))
		return
	}
	var out struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if status != 200 || json.Unmarshal(body, &out) != nil || len(out.Data) == 0 {
		c.info("model list: not available (HTTP %d)", status)
		return
	}
	have := map[string]bool{}
	for _, m := range out.Data {
		have[m.ID] = true
	}
	var missing []string
	for _, id := range prof.Models {
		if !have[id] {
			missing = append(missing, id)
		}
	}
	sort.Strings(missing)
	if len(missing) > 0 {
		c.info("model list: %d models listed; not listed (may be aliases): %s", len(out.Data), strings.Join(missing, ", "))
		return
	}
	c.ok("model list: %d models; all configured models present", len(out.Data))
}

// 1×1 transparent PNG.
const tinyPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

func probeVision(ctx context.Context, c *checker, client *llm.Client, model string) {
	img := json.RawMessage(`{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + tinyPNG + `"}}`)
	_, err := client.Create(ctx, llm.Request{Model: model, MaxTokens: 16, Messages: []llm.Message{{
		Role: "user", Content: []json.RawMessage{img, llm.TextBlock("Reply with: OK")},
	}}})
	if err != nil {
		c.info("image input: %s", errLine(err))
		return
	}
	c.ok("image input works")
}

func probeWebSearch(ctx context.Context, c *checker, client *llm.Client, model string) {
	status, _, body, err := client.Raw(ctx, "POST", "/messages", map[string]any{
		"model": model, "max_tokens": 512,
		"tools":    []map[string]any{{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}},
		"messages": []map[string]any{{"role": "user", "content": "Search the web once for 'Go programming language' and reply in five words."}},
	})
	switch {
	case err != nil:
		c.info("server web search: %s", errLine(err))
	case status != 200:
		msg := string(body)
		if len(msg) > 160 {
			msg = msg[:160] + "…"
		}
		c.info("server web search: not available (HTTP %d) %s", status, msg)
	case strings.Contains(string(body), "web_search_tool_result"):
		c.ok("server web search works (billed per search)")
	default:
		c.info("server web search: accepted, but the model didn't search")
	}
}
