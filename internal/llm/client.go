// Package llm is a minimal, dependency-free client for the Anthropic Messages
// API (POST /v1/messages). The same wire format is served by api.anthropic.com
// and by LiteLLM's Anthropic-compatible endpoint, so one client covers both.
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const anthropicVersion = "2023-06-01"

// CacheControl marks a prompt-caching breakpoint.
type CacheControl struct {
	Type string `json:"type"`
}

// Ephemeral is the standard cache breakpoint.
var Ephemeral = &CacheControl{Type: "ephemeral"}

// Block is a decoded content block. Assistant content is kept as raw JSON in
// Message so unknown block types (thinking, signatures, server tools) are sent
// back to the API byte-for-byte; Block is only used for inspection and for
// building our own blocks.
type Block struct {
	Type         string          `json:"type"`
	Text         string          `json:"text,omitempty"`
	ID           string          `json:"id,omitempty"`
	Name         string          `json:"name,omitempty"`
	Input        json.RawMessage `json:"input,omitempty"`
	ToolUseID    string          `json:"tool_use_id,omitempty"`
	Content      string          `json:"content,omitempty"`
	IsError      bool            `json:"is_error,omitempty"`
	CacheControl *CacheControl   `json:"cache_control,omitempty"`
}

// Message is one conversation turn.
type Message struct {
	Role    string            `json:"role"`
	Content []json.RawMessage `json:"content"`
}

// Tool is a tool definition offered to the model.
type Tool struct {
	Name         string          `json:"name"`
	Description  string          `json:"description"`
	InputSchema  json.RawMessage `json:"input_schema"`
	CacheControl *CacheControl   `json:"cache_control,omitempty"`
}

// ToolChoice forces or restricts tool use.
type ToolChoice struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"`
}

// Thinking enables extended thinking. Type is "enabled" (with BudgetTokens)
// or "adaptive" on models that choose their own budget.
type Thinking struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty"`
}

// Request is a Messages API request.
type Request struct {
	Model      string      `json:"model"`
	MaxTokens  int         `json:"max_tokens"`
	System     []Block     `json:"system,omitempty"`
	Messages   []Message   `json:"messages"`
	Tools      []Tool      `json:"tools,omitempty"`
	ToolChoice *ToolChoice `json:"tool_choice,omitempty"`
	Thinking   *Thinking   `json:"thinking,omitempty"`
}

// Usage is token accounting for one or more calls.
type Usage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
}

// Add accumulates o into u.
func (u *Usage) Add(o Usage) {
	u.InputTokens += o.InputTokens
	u.OutputTokens += o.OutputTokens
	u.CacheCreationInputTokens += o.CacheCreationInputTokens
	u.CacheReadInputTokens += o.CacheReadInputTokens
}

// Total is every token billed in any form.
func (u Usage) Total() int {
	return u.InputTokens + u.OutputTokens + u.CacheCreationInputTokens + u.CacheReadInputTokens
}

// Response is a Messages API response.
type Response struct {
	ID         string            `json:"id"`
	Model      string            `json:"model"`
	StopReason string            `json:"stop_reason"`
	Content    []json.RawMessage `json:"content"`
	Usage      Usage             `json:"usage"`
}

// Blocks decodes the response content for inspection.
func (r *Response) Blocks() ([]Block, error) {
	out := make([]Block, 0, len(r.Content))
	for _, raw := range r.Content {
		var b Block
		if err := json.Unmarshal(raw, &b); err != nil {
			return nil, fmt.Errorf("decode content block: %w", err)
		}
		out = append(out, b)
	}
	return out, nil
}

// TextBlock builds a user text block.
func TextBlock(s string) json.RawMessage {
	return mustMarshal(Block{Type: "text", Text: s})
}

// ToolResultBlock builds a tool_result block.
func ToolResultBlock(toolUseID, content string, isError bool) json.RawMessage {
	if content == "" {
		content = "(no output)"
	}
	return mustMarshal(Block{Type: "tool_result", ToolUseID: toolUseID, Content: content, IsError: isError})
}

func mustMarshal(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}

// APIError is a non-2xx response from the server.
type APIError struct {
	Status int
	Body   string
}

func (e *APIError) Error() string {
	return fmt.Sprintf("api error %d: %s", e.Status, e.Body)
}

// ErrEgressBlocked is returned when something tries to reach a host other than
// the configured base URL.
var ErrEgressBlocked = errors.New("egress blocked")

// Client talks to exactly one host: the configured base URL.
type Client struct {
	endpoint   string
	key        string
	bearer     bool
	http       *http.Client
	MaxRetries int
}

// New builds a client. bearer=true sends "Authorization: Bearer <key>"
// (LiteLLM virtual keys); false sends "x-api-key" (Anthropic Console keys).
func New(baseURL, key string, bearer bool) (*Client, error) {
	u, err := url.Parse(baseURL)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("invalid base_url %q", baseURL)
	}
	base := strings.TrimRight(baseURL, "/")
	endpoint := base + "/v1/messages"
	if strings.HasSuffix(base, "/v1") {
		endpoint = base + "/messages"
	}
	tr := http.DefaultTransport.(*http.Transport).Clone()
	return &Client{
		endpoint: endpoint,
		key:      key,
		bearer:   bearer,
		http: &http.Client{
			Timeout:   10 * time.Minute,
			Transport: &hostGuard{allowed: u.Host, next: tr},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		MaxRetries: 3,
	}, nil
}

// hostGuard refuses any request not addressed to the allowed host, so the
// harness can never be pointed somewhere else by redirects or bugs.
type hostGuard struct {
	allowed string
	next    http.RoundTripper
}

func (g *hostGuard) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Host != g.allowed {
		return nil, fmt.Errorf("%w: %q is not the configured host %q", ErrEgressBlocked, r.URL.Host, g.allowed)
	}
	return g.next.RoundTrip(r)
}

// Create sends one Messages request, retrying on 429/5xx/529.
func (c *Client) Create(ctx context.Context, req Request) (*Response, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	backoff := time.Second
	for attempt := 0; ; attempt++ {
		hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		hreq.Header.Set("content-type", "application/json")
		hreq.Header.Set("anthropic-version", anthropicVersion)
		if c.bearer {
			hreq.Header.Set("authorization", "Bearer "+c.key)
		} else {
			hreq.Header.Set("x-api-key", c.key)
		}

		resp, err := c.http.Do(hreq)
		if err != nil {
			if errors.Is(err, ErrEgressBlocked) || ctx.Err() != nil || attempt >= c.MaxRetries {
				return nil, err
			}
			if !sleep(ctx, backoff) {
				return nil, ctx.Err()
			}
			backoff *= 2
			continue
		}
		data, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
		resp.Body.Close()
		if err != nil {
			return nil, err
		}
		if resp.StatusCode == http.StatusOK {
			var out Response
			if err := json.Unmarshal(data, &out); err != nil {
				return nil, fmt.Errorf("decode response: %w", err)
			}
			return &out, nil
		}
		if retryable(resp.StatusCode) && attempt < c.MaxRetries {
			if !sleep(ctx, backoff) {
				return nil, ctx.Err()
			}
			backoff *= 2
			continue
		}
		return nil, &APIError{Status: resp.StatusCode, Body: truncate(string(data), 2000)}
	}
}

// Raw sends one request to path under the API's /v1 root (e.g. "/models",
// "/messages/count_tokens") with the same auth and host guard, no retries.
// body may be nil. It returns the status, content type and body.
func (c *Client) Raw(ctx context.Context, method, path string, body any) (int, string, []byte, error) {
	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return 0, "", nil, err
		}
		rd = bytes.NewReader(b)
	}
	root := strings.TrimSuffix(c.endpoint, "/messages")
	hreq, err := http.NewRequestWithContext(ctx, method, root+path, rd)
	if err != nil {
		return 0, "", nil, err
	}
	if body != nil {
		hreq.Header.Set("content-type", "application/json")
	}
	hreq.Header.Set("anthropic-version", anthropicVersion)
	if c.bearer {
		hreq.Header.Set("authorization", "Bearer "+c.key)
	} else {
		hreq.Header.Set("x-api-key", c.key)
	}
	resp, err := c.http.Do(hreq)
	if err != nil {
		return 0, "", nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	return resp.StatusCode, resp.Header.Get("content-type"), data, err
}

func retryable(code int) bool {
	return code == 429 || code == 529 || code >= 500
}

func sleep(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
