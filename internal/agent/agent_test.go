package agent

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ajiron2142/forge/internal/llm"
	"github.com/ajiron2142/forge/internal/tools"
)

// mockAPI scripts responses and records requests.
type mockAPI struct {
	mu       sync.Mutex
	replies  []string
	requests []map[string]any
	headers  []http.Header
}

func (m *mockAPI) handler(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if r.URL.Path != "/v1/messages" {
		http.Error(w, "wrong path "+r.URL.Path, 404)
		return
	}
	body, _ := io.ReadAll(r.Body)
	var req map[string]any
	json.Unmarshal(body, &req)
	m.requests = append(m.requests, req)
	m.headers = append(m.headers, r.Header.Clone())
	if len(m.replies) == 0 {
		http.Error(w, "no more scripted replies", 500)
		return
	}
	reply := m.replies[0]
	m.replies = m.replies[1:]
	w.Header().Set("content-type", "application/json")
	io.WriteString(w, reply)
}

func toolUse(id, name, input string) string {
	return `{"id":"msg","model":"m","stop_reason":"tool_use","usage":{"input_tokens":100,"output_tokens":10},
	"content":[{"type":"thinking","thinking":"plan","signature":"sig123"},{"type":"tool_use","id":"` + id + `","name":"` + name + `","input":` + input + `}]}`
}

const done = `{"id":"msg","model":"m","stop_reason":"end_turn","usage":{"input_tokens":50,"output_tokens":5,"cache_read_input_tokens":40},"content":[{"type":"text","text":"Done."}]}`

func setup(t *testing.T, m *mockAPI, bearer bool, perms map[string]string, approve Approver) (*Agent, *tools.Workspace) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(m.handler))
	t.Cleanup(srv.Close)
	client, err := llm.New(srv.URL, "test-key", bearer)
	if err != nil {
		t.Fatal(err)
	}
	client.MaxRetries = 0
	ws, err := tools.NewWorkspace(t.TempDir(), "off", nil, time.Second, nil)
	if err != nil {
		t.Fatal(err)
	}
	return &Agent{
		Client: client, Model: "m", MaxTokens: 100, System: "sys",
		Tools: ws.Specs(), Perms: perms, Approve: approve,
		MaxSteps: 10, Cache: true, Out: io.Discard,
	}, ws
}

func TestLoopRunsToolsAndPreservesThinking(t *testing.T) {
	m := &mockAPI{}
	a, ws := setup(t, m, false, nil, nil)
	os.WriteFile(filepath.Join(ws.Root, "hello.txt"), []byte("hi there"), 0o644)
	m.replies = []string{toolUse("t1", "read_file", `{"path":"hello.txt"}`), done}

	msgs, err := a.Run(context.Background(), nil, "read hello.txt")
	if err != nil {
		t.Fatal(err)
	}
	if len(m.requests) != 2 {
		t.Fatalf("want 2 requests, got %d", len(m.requests))
	}
	if got := m.headers[0].Get("x-api-key"); got != "test-key" {
		t.Fatalf("x-api-key = %q", got)
	}
	second, _ := json.Marshal(m.requests[1])
	s := string(second)
	if !strings.Contains(s, `"tool_use_id":"t1"`) || !strings.Contains(s, "hi there") {
		t.Fatalf("tool result not sent back: %s", s)
	}
	if !strings.Contains(s, `"signature":"sig123"`) {
		t.Fatal("thinking block signature was not preserved verbatim")
	}
	if !strings.Contains(s, `"cache_control"`) {
		t.Fatal("expected cache breakpoints when caching is on")
	}
	if len(msgs) != 4 { // user, assistant(tool_use), user(tool_result), assistant(text)
		t.Fatalf("want 4 messages, got %d", len(msgs))
	}
	if a.Usage.CacheReadInputTokens != 40 || a.Usage.InputTokens != 150 {
		t.Fatalf("usage not accumulated: %+v", a.Usage)
	}
}

func TestBearerAuth(t *testing.T) {
	m := &mockAPI{replies: []string{done}}
	a, _ := setup(t, m, true, nil, nil)
	if _, err := a.Run(context.Background(), nil, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := m.headers[0].Get("authorization"); got != "Bearer test-key" {
		t.Fatalf("authorization = %q", got)
	}
	if m.headers[0].Get("x-api-key") != "" {
		t.Fatal("x-api-key should not be sent in bearer mode")
	}
}

func TestDeniedApprovalDoesNotWrite(t *testing.T) {
	m := &mockAPI{}
	var asked string
	a, ws := setup(t, m, false, nil, func(tool, preview string) bool { asked = preview; return false })
	m.replies = []string{toolUse("t1", "write_file", `{"path":"x.txt","content":"pwned"}`), done}
	if _, err := a.Run(context.Background(), nil, "write"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(ws.Root, "x.txt")); err == nil {
		t.Fatal("file written despite denial")
	}
	if !strings.Contains(asked, "+ pwned") {
		t.Fatalf("approval preview should show a diff, got %q", asked)
	}
	second, _ := json.Marshal(m.requests[1])
	if !strings.Contains(string(second), "declined") {
		t.Fatal("model was not told the action was declined")
	}
}

func TestDenyRemovesToolFromOffer(t *testing.T) {
	m := &mockAPI{replies: []string{done}}
	a, _ := setup(t, m, false, map[string]string{"write_file": "deny", "edit_file": "deny"}, nil)
	a.Run(context.Background(), nil, "hi")
	b, _ := json.Marshal(m.requests[0]["tools"])
	if strings.Contains(string(b), "write_file") || strings.Contains(string(b), "edit_file") {
		t.Fatalf("denied tools were offered: %s", b)
	}
}

func TestBudgetStops(t *testing.T) {
	m := &mockAPI{}
	a, ws := setup(t, m, false, nil, nil)
	os.WriteFile(filepath.Join(ws.Root, "f"), []byte("x"), 0o644)
	a.TokenBudget = 50
	m.replies = []string{toolUse("t1", "read_file", `{"path":"f"}`), done}
	_, err := a.Run(context.Background(), nil, "go")
	if !errors.Is(err, ErrBudget) {
		t.Fatalf("want ErrBudget, got %v", err)
	}
}

func TestEgressGuard(t *testing.T) {
	// A server that redirects elsewhere must not cause a request to another host.
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("request reached a non-configured host")
	}))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+"/v1/messages", http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	c, _ := llm.New(srv.URL, "k", false)
	c.MaxRetries = 0
	_, err := c.Create(context.Background(), llm.Request{Model: "m", MaxTokens: 1})
	if err == nil {
		t.Fatal("expected an error from the redirect")
	}
}
