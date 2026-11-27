package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/ajiron2142/forge/internal/config"
	"github.com/ajiron2142/forge/internal/llm"
)

// fakeBackend imitates the Messages API, with switches to break pieces of it.
type fakeBackend struct {
	status   int  // force this HTTP status on /v1/messages
	noUsage  bool // omit usage
	noCache  bool // never report cache reads
	noTools  bool // ignore tools (never return tool_use)
	features bool // support streaming, thinking, count_tokens, models, web search
}

func (f *fakeBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var req map[string]any
	json.Unmarshal(body, &req)
	w.Header().Set("content-type", "application/json")
	usage := `"usage":{"input_tokens":12,"output_tokens":3}`
	if f.noUsage {
		usage = `"usage":{"input_tokens":0,"output_tokens":0}`
	}

	switch r.URL.Path {
	case "/v1/models":
		if !f.features {
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, `{"data":[{"id":"m-fast"},{"id":"m-std"}]}`)
		return
	case "/v1/messages/count_tokens":
		if !f.features {
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, `{"input_tokens":4}`)
		return
	case "/v1/messages":
	default:
		http.NotFound(w, r)
		return
	}
	if f.status != 0 {
		w.WriteHeader(f.status)
		io.WriteString(w, `{"type":"error","error":{"message":"nope"}}`)
		return
	}
	if req["stream"] == true {
		if !f.features {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"message":"stream unsupported"}}`)
			return
		}
		w.Header().Set("content-type", "text/event-stream")
		io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\"}\n\n")
		return
	}
	raw := string(body)
	tools, _ := req["tools"].([]any)
	msgs, _ := req["messages"].([]any)
	lastIsToolResult := strings.Contains(fmt.Sprint(msgs[len(msgs)-1]), "tool_result")

	reply := func(stop, content string) {
		fmt.Fprintf(w, `{"id":"x","model":"m","stop_reason":%q,%s,"content":[%s]}`, stop, usage, content)
	}
	switch {
	case strings.Contains(raw, "web_search_20250305"):
		if !f.features {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"message":"unknown tool type"}}`)
			return
		}
		reply("end_turn", `{"type":"server_tool_use","id":"s1","name":"web_search","input":{}},{"type":"web_search_tool_result","tool_use_id":"s1","content":[]},{"type":"text","text":"Go is a language."}`)
	case req["thinking"] != nil:
		if !f.features {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"message":"thinking unsupported"}}`)
			return
		}
		th := `{"type":"thinking","thinking":"hmm","signature":"sig"}`
		switch {
		case lastIsToolResult:
			if !strings.Contains(raw, `"signature":"sig"`) {
				w.WriteHeader(400)
				io.WriteString(w, `{"error":{"message":"invalid signature"}}`)
				return
			}
			reply("end_turn", `{"type":"text","text":"done"}`)
		case len(tools) > 0:
			reply("tool_use", th+`,{"type":"tool_use","id":"t9","name":"doctor_echo","input":{"value":"forge"}}`)
		default:
			reply("end_turn", th+`,{"type":"text","text":"391"}`)
		}
	case lastIsToolResult:
		reply("end_turn", `{"type":"text","text":"got forge-ok"}`)
	case len(tools) > 0 && !f.noTools && req["system"] == nil:
		reply("tool_use", `{"type":"tool_use","id":"t1","name":"doctor_echo","input":{"value":"forge"}}`)
	case req["system"] != nil && !f.noCache:
		fmt.Fprintf(w, `{"id":"x","model":"m","stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1,"cache_read_input_tokens":4000},"content":[{"type":"text","text":"OK"}]}`)
	default:
		reply("end_turn", `{"type":"text","text":"OK"}`)
	}
}

func doctorAgainst(t *testing.T, fb *fakeBackend, caching bool, o doctorOpts) (*checker, string) {
	t.Helper()
	srv := httptest.NewServer(fb)
	t.Cleanup(srv.Close)
	client, err := llm.New(srv.URL, "k", false)
	if err != nil {
		t.Fatal(err)
	}
	client.MaxRetries = 0
	prof := config.Profile{
		BaseURL: srv.URL, Models: map[string]string{"fast": "m-fast", "standard": "m-std"},
		DefaultModel: "standard", PromptCaching: caching,
	}
	var buf bytes.Buffer
	c := &checker{out: &buf}
	runDoctor(context.Background(), c, prof, client, o)
	return c, buf.String()
}

func TestDoctorHealthyBackend(t *testing.T) {
	c, out := doctorAgainst(t, &fakeBackend{features: true}, true, doctorOpts{features: true})
	if c.failed != 0 {
		t.Fatalf("expected no failures:\n%s", out)
	}
	for _, want := range []string{
		"tool round trip", "token usage reported", "prompt caching works",
		"streaming (SSE) works", "signed thinking blocks", "thinking signatures survive",
		"token counting endpoint works", "all configured models present",
		"image input works", "server web search works",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in output:\n%s", want, out)
		}
	}
}

func TestDoctorMinimalBackendPassesRequired(t *testing.T) {
	// A LiteLLM-like backend with no optional features still passes required checks.
	c, out := doctorAgainst(t, &fakeBackend{}, false, doctorOpts{features: true})
	if c.failed != 0 {
		t.Fatalf("optional features must not fail the run:\n%s", out)
	}
	if !strings.Contains(out, "streaming: HTTP 400") || !strings.Contains(out, "extended thinking: not available") {
		t.Fatalf("expected feature probes to report unavailability:\n%s", out)
	}
}

func TestDoctorCatchesFailures(t *testing.T) {
	cases := []struct {
		name    string
		fb      *fakeBackend
		caching bool
		want    string
	}{
		{"endpoint missing", &fakeBackend{status: 404}, false, "endpoint not found"},
		{"bad key", &fakeBackend{status: 401}, false, "key rejected"},
		{"no usage", &fakeBackend{noUsage: true}, false, "reports no token usage"},
		{"tools ignored", &fakeBackend{noTools: true}, false, "no tool_use block"},
		{"caching on but broken", &fakeBackend{noCache: true}, true, "no cache reads"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, out := doctorAgainst(t, tc.fb, tc.caching, doctorOpts{})
			if c.failed == 0 {
				t.Fatalf("expected a failure:\n%s", out)
			}
			if !strings.Contains(out, tc.want) {
				t.Fatalf("expected %q in output:\n%s", tc.want, out)
			}
		})
	}
}

func TestDoctorCacheOffIsInfoOnly(t *testing.T) {
	c, out := doctorAgainst(t, &fakeBackend{noCache: true}, false, doctorOpts{cache: true})
	if c.failed != 0 {
		t.Fatalf("caching off in profile: -cache result should be informational:\n%s", out)
	}
}

func TestDoctorCommandChecksAllProfiles(t *testing.T) {
	srv := httptest.NewServer(&fakeBackend{features: true})
	defer srv.Close()
	cfg := fmt.Sprintf(`{"default_profile":"a","profiles":{
	  "a":{"base_url":%q,"api_key_env":"FORGE_T_KEY_A","models":{"standard":"m-std"},"default_model":"standard","prompt_caching":true,"audit_dir":%q},
	  "b":{"base_url":%q,"api_key_env":"FORGE_T_KEY_B","auth":"bearer","models":{"standard":"m-std"},"default_model":"standard","audit_dir":%q}}}`,
		srv.URL, t.TempDir(), srv.URL, t.TempDir())
	path := t.TempDir() + "/config.json"
	if err := os.WriteFile(path, []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("FORGE_T_KEY_A", "k")
	os.Unsetenv("FORGE_T_KEY_B")

	// No flags: checks everything, skips b (no key), passes.
	if err := cmdDoctor(context.Background(), []string{"-config", path}); err != nil {
		t.Fatalf("plain doctor should pass with one usable profile: %v", err)
	}
	// Asking for b by name must fail loudly.
	if err := cmdDoctor(context.Background(), []string{"-config", path, "-p", "b"}); err == nil {
		t.Fatal("doctor -p b should fail when b's key is missing")
	}
	// No usable profile at all must fail.
	os.Unsetenv("FORGE_T_KEY_A")
	if err := cmdDoctor(context.Background(), []string{"-config", path}); err == nil {
		t.Fatal("doctor should fail when no profile has a key")
	}
}
