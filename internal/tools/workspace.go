// Package tools implements the agent's tools. Every path is resolved inside a
// single workspace root (symlinks included), so the model cannot read or write
// outside the directory you started forge in.
package tools

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Workspace scopes all tool access.
type Workspace struct {
	Root           string // absolute, symlink-resolved
	Shell          string // off | allowlist | full
	ShellAllowlist []string
	CommandTimeout time.Duration
	ScrubEnv       []string // env vars removed before running commands
}

// NewWorkspace resolves root and returns a workspace.
func NewWorkspace(root, shell string, allowlist []string, timeout time.Duration, scrub []string) (*Workspace, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	real, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, err
	}
	st, err := os.Stat(real)
	if err != nil {
		return nil, err
	}
	if !st.IsDir() {
		return nil, fmt.Errorf("workspace %s is not a directory", real)
	}
	return &Workspace{Root: real, Shell: shell, ShellAllowlist: allowlist, CommandTimeout: timeout, ScrubEnv: scrub}, nil
}

// Resolve maps a user/model path to an absolute path inside the workspace.
func (w *Workspace) Resolve(p string) (string, error) {
	if p == "" {
		p = "."
	}
	var abs string
	if filepath.IsAbs(p) {
		abs = filepath.Clean(p)
	} else {
		abs = filepath.Join(w.Root, p)
	}
	real, err := resolveExisting(abs)
	if err != nil {
		return "", err
	}
	if !within(w.Root, real) {
		return "", fmt.Errorf("path %q is outside the workspace", p)
	}
	return real, nil
}

// ResolveWritable is Resolve plus a refusal to touch .git internals.
func (w *Workspace) ResolveWritable(p string) (string, error) {
	real, err := w.Resolve(p)
	if err != nil {
		return "", err
	}
	rel, _ := filepath.Rel(w.Root, real)
	for _, part := range strings.Split(rel, string(filepath.Separator)) {
		if part == ".git" {
			return "", fmt.Errorf("writing inside .git is not allowed")
		}
	}
	return real, nil
}

// Rel renders a path relative to the root for display.
func (w *Workspace) Rel(p string) string {
	rel, err := filepath.Rel(w.Root, p)
	if err != nil {
		return p
	}
	return rel
}

// resolveExisting evaluates symlinks on the longest existing prefix of p and
// re-appends the missing tail, so new files are checked against their real
// parent directory.
func resolveExisting(p string) (string, error) {
	cur := p
	var tail []string
	for {
		real, err := filepath.EvalSymlinks(cur)
		if err == nil {
			for i := len(tail) - 1; i >= 0; i-- {
				real = filepath.Join(real, tail[i])
			}
			return real, nil
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", err
		}
		tail = append(tail, filepath.Base(cur))
		cur = parent
	}
}

func within(root, p string) bool {
	rel, err := filepath.Rel(root, p)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}
