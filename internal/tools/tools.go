package tools

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
)

// Spec is one tool. Mutating tools default to "ask" permission.
type Spec struct {
	Name        string
	Description string
	Schema      json.RawMessage
	Mutating    bool
	// Preview renders what the call will do (e.g. a diff) for approval.
	Preview func(json.RawMessage) (string, error)
	Run     func(context.Context, json.RawMessage) (string, error)
}

const (
	maxReadBytes   = 10 << 20
	maxOutputChars = 30000
)

// Specs returns the tool set for a workspace. run_command is only included
// when the shell mode is not "off".
func (w *Workspace) Specs() []Spec {
	specs := []Spec{
		{
			Name:        "read_file",
			Description: "Read a text file in the workspace. Returns numbered lines. Use offset/limit for large files.",
			Schema:      schema(`{"path":{"type":"string"},"offset":{"type":"integer","description":"1-based start line"},"limit":{"type":"integer"}}`, "path"),
			Run:         w.readFile,
		},
		{
			Name:        "list_dir",
			Description: "List entries of a directory in the workspace. Directories end with /.",
			Schema:      schema(`{"path":{"type":"string","description":"defaults to workspace root"}}`),
			Run:         w.listDir,
		},
		{
			Name:        "search",
			Description: "Regex search across files in the workspace (skips .git, node_modules, binaries). Returns path:line: text.",
			Schema:      schema(`{"pattern":{"type":"string","description":"Go regexp"},"path":{"type":"string"},"glob":{"type":"string","description":"file name glob, e.g. *.go"}}`, "pattern"),
			Run:         w.search,
		},
		{
			Name:        "write_file",
			Description: "Create or overwrite a file with the full given content.",
			Schema:      schema(`{"path":{"type":"string"},"content":{"type":"string"}}`, "path", "content"),
			Mutating:    true,
			Preview:     w.previewWrite,
			Run:         w.writeFile,
		},
		{
			Name:        "edit_file",
			Description: "Replace an exact string in a file. old_string must match exactly once unless replace_all is true. Prefer this over write_file for small changes.",
			Schema:      schema(`{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean"}}`, "path", "old_string", "new_string"),
			Mutating:    true,
			Preview:     w.previewEdit,
			Run:         w.editFile,
		},
	}
	if w.Shell != "off" {
		desc := "Run a command in the workspace root and return its output."
		if w.Shell == "allowlist" {
			desc += " Runs WITHOUT a shell (no pipes, redirects, or &&). Only these command prefixes are allowed: " + strings.Join(w.ShellAllowlist, "; ")
		}
		specs = append(specs, Spec{
			Name:        "run_command",
			Description: desc,
			Schema:      schema(`{"command":{"type":"string"}}`, "command"),
			Mutating:    true,
			Preview: func(in json.RawMessage) (string, error) {
				var a struct{ Command string }
				if err := json.Unmarshal(in, &a); err != nil {
					return "", err
				}
				if err := w.checkCommand(a.Command); err != nil {
					return "", err
				}
				return "$ " + a.Command, nil
			},
			Run: w.runCommand,
		})
	}
	return specs
}

func schema(props string, required ...string) json.RawMessage {
	req, _ := json.Marshal(required)
	if len(required) == 0 {
		req = []byte("[]")
	}
	return json.RawMessage(fmt.Sprintf(`{"type":"object","properties":%s,"required":%s}`, props, req))
}

func decode[T any](in json.RawMessage) (T, error) {
	var v T
	if err := json.Unmarshal(in, &v); err != nil {
		return v, fmt.Errorf("invalid input: %w", err)
	}
	return v, nil
}

func isBinary(b []byte) bool {
	if len(b) > 8000 {
		b = b[:8000]
	}
	return bytes.IndexByte(b, 0) >= 0
}

func (w *Workspace) readFile(_ context.Context, in json.RawMessage) (string, error) {
	a, err := decode[struct {
		Path   string `json:"path"`
		Offset int    `json:"offset"`
		Limit  int    `json:"limit"`
	}](in)
	if err != nil {
		return "", err
	}
	p, err := w.Resolve(a.Path)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(p)
	if err != nil {
		return "", err
	}
	if st.IsDir() {
		return "", fmt.Errorf("%s is a directory; use list_dir", a.Path)
	}
	if st.Size() > maxReadBytes {
		return "", fmt.Errorf("%s is %d bytes; too large", a.Path, st.Size())
	}
	data, err := os.ReadFile(p)
	if err != nil {
		return "", err
	}
	if isBinary(data) {
		return fmt.Sprintf("(binary file, %d bytes)", len(data)), nil
	}
	lines := splitLines(string(data))
	start := max(a.Offset, 1)
	limit := a.Limit
	if limit <= 0 {
		limit = 2000
	}
	if start > len(lines) {
		return fmt.Sprintf("(file has %d lines)", len(lines)), nil
	}
	end := min(start-1+limit, len(lines))
	var sb strings.Builder
	for i := start - 1; i < end; i++ {
		line := lines[i]
		if len(line) > 2000 {
			line = line[:2000] + "…"
		}
		fmt.Fprintf(&sb, "%6d\t%s\n", i+1, line)
	}
	if end < len(lines) {
		fmt.Fprintf(&sb, "… (%d more lines; use offset=%d)\n", len(lines)-end, end+1)
	}
	return sb.String(), nil
}

func (w *Workspace) listDir(_ context.Context, in json.RawMessage) (string, error) {
	a, err := decode[struct {
		Path string `json:"path"`
	}](in)
	if err != nil {
		return "", err
	}
	p, err := w.Resolve(a.Path)
	if err != nil {
		return "", err
	}
	entries, err := os.ReadDir(p)
	if err != nil {
		return "", err
	}
	var sb strings.Builder
	for i, e := range entries {
		if i == 1000 {
			fmt.Fprintf(&sb, "… (%d more)\n", len(entries)-1000)
			break
		}
		name := e.Name()
		if e.IsDir() {
			name += "/"
		}
		sb.WriteString(name + "\n")
	}
	if sb.Len() == 0 {
		return "(empty directory)", nil
	}
	return sb.String(), nil
}

var errStopWalk = errors.New("stop")

func (w *Workspace) search(ctx context.Context, in json.RawMessage) (string, error) {
	a, err := decode[struct {
		Pattern string `json:"pattern"`
		Path    string `json:"path"`
		Glob    string `json:"glob"`
	}](in)
	if err != nil {
		return "", err
	}
	re, err := regexp.Compile(a.Pattern)
	if err != nil {
		return "", fmt.Errorf("bad pattern: %w", err)
	}
	root, err := w.Resolve(a.Path)
	if err != nil {
		return "", err
	}
	const maxMatches = 200
	var sb strings.Builder
	count := 0
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "node_modules", ".venv", "__pycache__":
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		if a.Glob != "" {
			if ok, _ := filepath.Match(a.Glob, d.Name()); !ok {
				return nil
			}
		}
		if info, err := d.Info(); err != nil || info.Size() > 2<<20 {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil || isBinary(data) {
			return nil
		}
		sc := bufio.NewScanner(bytes.NewReader(data))
		sc.Buffer(make([]byte, 64*1024), 1<<20)
		for n := 1; sc.Scan(); n++ {
			if re.MatchString(sc.Text()) {
				line := sc.Text()
				if len(line) > 300 {
					line = line[:300] + "…"
				}
				fmt.Fprintf(&sb, "%s:%d: %s\n", w.Rel(path), n, line)
				count++
				if count >= maxMatches {
					return errStopWalk
				}
			}
		}
		return nil
	})
	if err != nil && !errors.Is(err, errStopWalk) {
		return "", err
	}
	if count == 0 {
		return "(no matches)", nil
	}
	if count >= maxMatches {
		sb.WriteString("… (match limit reached; narrow the search)\n")
	}
	return sb.String(), nil
}

type writeArgs struct {
	Path    string `json:"path"`
	Content string `json:"content"`
}

func (w *Workspace) previewWrite(in json.RawMessage) (string, error) {
	a, err := decode[writeArgs](in)
	if err != nil {
		return "", err
	}
	p, err := w.ResolveWritable(a.Path)
	if err != nil {
		return "", err
	}
	old, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Sprintf("new file %s (%d lines)\n%s", w.Rel(p), len(splitLines(a.Content)), Diff("", a.Content)), nil
	}
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("overwrite %s\n%s", w.Rel(p), Diff(string(old), a.Content)), nil
}

func (w *Workspace) writeFile(_ context.Context, in json.RawMessage) (string, error) {
	a, err := decode[writeArgs](in)
	if err != nil {
		return "", err
	}
	p, err := w.ResolveWritable(a.Path)
	if err != nil {
		return "", err
	}
	mode := os.FileMode(0o644)
	if st, err := os.Stat(p); err == nil {
		mode = st.Mode().Perm()
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(p, []byte(a.Content), mode); err != nil {
		return "", err
	}
	return fmt.Sprintf("wrote %s (%d bytes)", w.Rel(p), len(a.Content)), nil
}

type editArgs struct {
	Path       string `json:"path"`
	OldString  string `json:"old_string"`
	NewString  string `json:"new_string"`
	ReplaceAll bool   `json:"replace_all"`
}

func (w *Workspace) applyEdit(a editArgs) (path, before, after string, err error) {
	p, err := w.ResolveWritable(a.Path)
	if err != nil {
		return "", "", "", err
	}
	data, err := os.ReadFile(p)
	if err != nil {
		return "", "", "", err
	}
	if a.OldString == "" {
		return "", "", "", fmt.Errorf("old_string must not be empty")
	}
	s := string(data)
	n := strings.Count(s, a.OldString)
	switch {
	case n == 0:
		return "", "", "", fmt.Errorf("old_string not found in %s", a.Path)
	case n > 1 && !a.ReplaceAll:
		return "", "", "", fmt.Errorf("old_string matches %d times in %s; add context or set replace_all", n, a.Path)
	}
	if a.ReplaceAll {
		return p, s, strings.ReplaceAll(s, a.OldString, a.NewString), nil
	}
	return p, s, strings.Replace(s, a.OldString, a.NewString, 1), nil
}

func (w *Workspace) previewEdit(in json.RawMessage) (string, error) {
	a, err := decode[editArgs](in)
	if err != nil {
		return "", err
	}
	p, before, after, err := w.applyEdit(a)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("edit %s\n%s", w.Rel(p), Diff(before, after)), nil
}

func (w *Workspace) editFile(_ context.Context, in json.RawMessage) (string, error) {
	a, err := decode[editArgs](in)
	if err != nil {
		return "", err
	}
	p, _, after, err := w.applyEdit(a)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(p)
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(p, []byte(after), st.Mode().Perm()); err != nil {
		return "", err
	}
	return "edited " + w.Rel(p), nil
}

// checkCommand enforces the shell mode before anything runs.
func (w *Workspace) checkCommand(cmd string) error {
	cmd = strings.TrimSpace(cmd)
	if cmd == "" {
		return fmt.Errorf("empty command")
	}
	switch w.Shell {
	case "off":
		return fmt.Errorf("commands are disabled in this profile")
	case "full":
		return nil
	}
	if strings.ContainsAny(cmd, ";|&$><`\\\n") {
		return fmt.Errorf("allowlist mode runs without a shell: pipes, redirects, chaining and variables are not supported")
	}
	fields := strings.Fields(cmd)
	for _, entry := range w.ShellAllowlist {
		ef := strings.Fields(entry)
		if len(ef) == 0 || len(fields) < len(ef) {
			continue
		}
		match := true
		for i := range ef {
			if fields[i] != ef[i] {
				match = false
				break
			}
		}
		if match {
			return nil
		}
	}
	return fmt.Errorf("command not in allowlist: %q", cmd)
}

func (w *Workspace) runCommand(ctx context.Context, in json.RawMessage) (string, error) {
	a, err := decode[struct {
		Command string `json:"command"`
	}](in)
	if err != nil {
		return "", err
	}
	if err := w.checkCommand(a.Command); err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(ctx, w.CommandTimeout)
	defer cancel()

	var cmd *exec.Cmd
	if w.Shell == "full" {
		cmd = exec.CommandContext(ctx, "sh", "-c", a.Command)
		cmd.Env = scrubEnv(os.Environ(), w.ScrubEnv)
	} else {
		fields := strings.Fields(a.Command)
		cmd = exec.CommandContext(ctx, fields[0], fields[1:]...)
		// Minimal environment: no tokens or credentials leak into tools.
		cmd.Env = minimalEnv()
	}
	cmd.Dir = w.Root
	out, err := cmd.CombinedOutput()
	text := string(out)
	if len(text) > maxOutputChars {
		text = text[:maxOutputChars/2] + "\n… (output truncated) …\n" + text[len(text)-maxOutputChars/2:]
	}
	if ctx.Err() == context.DeadlineExceeded {
		return text + fmt.Sprintf("\n(timed out after %s)", w.CommandTimeout), nil
	}
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return text + fmt.Sprintf("\n(exit code %d)", ee.ExitCode()), nil
		}
		return "", err
	}
	return text + "\n(exit code 0)", nil
}

func scrubEnv(env, remove []string) []string {
	drop := map[string]bool{}
	for _, k := range remove {
		drop[k] = true
	}
	out := env[:0:0]
	for _, kv := range env {
		k, _, _ := strings.Cut(kv, "=")
		if !drop[k] {
			out = append(out, kv)
		}
	}
	return out
}

func minimalEnv() []string {
	var env []string
	for _, k := range []string{"PATH", "HOME", "LANG", "TERM", "TMPDIR", "GOPATH", "GOCACHE", "GOMODCACHE"} {
		if v, ok := os.LookupEnv(k); ok {
			env = append(env, k+"="+v)
		}
	}
	return env
}
