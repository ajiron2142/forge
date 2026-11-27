package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newWS(t *testing.T, shell string, allow ...string) *Workspace {
	t.Helper()
	dir := t.TempDir()
	w, err := NewWorkspace(dir, shell, allow, 10*time.Second, nil)
	if err != nil {
		t.Fatal(err)
	}
	return w
}

func run(t *testing.T, w *Workspace, name string, in string) (string, error) {
	t.Helper()
	for _, s := range w.Specs() {
		if s.Name == name {
			return s.Run(context.Background(), json.RawMessage(in))
		}
	}
	t.Fatalf("no tool %s", name)
	return "", nil
}

func TestResolveBlocksEscapes(t *testing.T) {
	w := newWS(t, "off")
	outside := t.TempDir()
	os.WriteFile(filepath.Join(outside, "secret"), []byte("x"), 0o644)
	os.Symlink(outside, filepath.Join(w.Root, "link"))

	for _, p := range []string{"../x", "/etc/passwd", filepath.Join(outside, "secret"), "link/secret", "link/new-file", "a/../../x"} {
		if _, err := w.Resolve(p); err == nil {
			t.Errorf("Resolve(%q) should fail", p)
		}
	}
	for _, p := range []string{".", "a/b/new.txt", filepath.Join(w.Root, "ok.txt")} {
		if _, err := w.Resolve(p); err != nil {
			t.Errorf("Resolve(%q) should pass: %v", p, err)
		}
	}
}

func TestNoWritesIntoGit(t *testing.T) {
	w := newWS(t, "off")
	if _, err := run(t, w, "write_file", `{"path":".git/hooks/pre-commit","content":"x"}`); err == nil {
		t.Fatal("expected .git write to be refused")
	}
}

func TestWriteReadEdit(t *testing.T) {
	w := newWS(t, "off")
	if _, err := run(t, w, "write_file", `{"path":"src/a.go","content":"package a\nfunc A() int { return 1 }\n"}`); err != nil {
		t.Fatal(err)
	}
	out, err := run(t, w, "read_file", `{"path":"src/a.go"}`)
	if err != nil || !strings.Contains(out, "return 1") {
		t.Fatalf("read: %q %v", out, err)
	}
	if _, err := run(t, w, "edit_file", `{"path":"src/a.go","old_string":"return 1","new_string":"return 2"}`); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(filepath.Join(w.Root, "src/a.go"))
	if !strings.Contains(string(data), "return 2") {
		t.Fatalf("edit not applied: %s", data)
	}
	// ambiguous edit
	os.WriteFile(filepath.Join(w.Root, "dup.txt"), []byte("x\nx\n"), 0o644)
	if _, err := run(t, w, "edit_file", `{"path":"dup.txt","old_string":"x","new_string":"y"}`); err == nil {
		t.Fatal("expected ambiguity error")
	}
	if _, err := run(t, w, "edit_file", `{"path":"dup.txt","old_string":"x","new_string":"y","replace_all":true}`); err != nil {
		t.Fatal(err)
	}
}

func TestSearch(t *testing.T) {
	w := newWS(t, "off")
	os.MkdirAll(filepath.Join(w.Root, "node_modules"), 0o755)
	os.WriteFile(filepath.Join(w.Root, "node_modules", "x.js"), []byte("needle"), 0o644)
	os.WriteFile(filepath.Join(w.Root, "main.go"), []byte("a\nneedle here\n"), 0o644)
	out, err := run(t, w, "search", `{"pattern":"needle"}`)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "main.go:2:") || strings.Contains(out, "node_modules") {
		t.Fatalf("unexpected search output: %q", out)
	}
}

func TestCommandModes(t *testing.T) {
	off := newWS(t, "off")
	for _, s := range off.Specs() {
		if s.Name == "run_command" {
			t.Fatal("run_command must not exist when shell=off")
		}
	}

	w := newWS(t, "allowlist", "echo hello", "go version")
	if out, err := run(t, w, "run_command", `{"command":"echo hello world"}`); err != nil || !strings.Contains(out, "hello world") {
		t.Fatalf("allowed command failed: %q %v", out, err)
	}
	for _, c := range []string{"echo hi", "rm -rf /", "echo hello; rm x", "echo hello | sh", "echo hello $HOME", "echo hello && id"} {
		if _, err := run(t, w, "run_command", `{"command":`+quote(c)+`}`); err == nil {
			t.Errorf("command %q should be refused", c)
		}
	}
}

func TestFullShellScrubsKeys(t *testing.T) {
	t.Setenv("FORGE_TEST_KEY", "sekrit")
	dir := t.TempDir()
	w, _ := NewWorkspace(dir, "full", nil, 10*time.Second, []string{"FORGE_TEST_KEY"})
	out, err := run(t, w, "run_command", `{"command":"echo key=$FORGE_TEST_KEY"}`)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "sekrit") {
		t.Fatalf("api key leaked into command env: %q", out)
	}
}

func TestDiff(t *testing.T) {
	d := Diff("a\nb\nc\n", "a\nB\nc\n")
	if !strings.Contains(d, "- b") || !strings.Contains(d, "+ B") || !strings.Contains(d, "  a") {
		t.Fatalf("bad diff:\n%s", d)
	}
	if Diff("x\n", "x\n") != "(no changes)" {
		t.Fatal("expected no changes")
	}
}

func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
