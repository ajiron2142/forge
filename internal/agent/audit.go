package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Audit appends one JSON object per event to a daily file. A nil *Audit is a
// no-op, which keeps tests and callers simple.
type Audit struct {
	mu      sync.Mutex
	f       *os.File
	profile string
	session string
}

// OpenAudit opens <dir>/audit-YYYY-MM-DD.jsonl (0600) for appending.
func OpenAudit(dir, profile string) (*Audit, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	name := filepath.Join(dir, "audit-"+time.Now().Format("2006-01-02")+".jsonl")
	f, err := os.OpenFile(name, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return nil, err
	}
	return &Audit{f: f, profile: profile, session: time.Now().Format("20060102T150405")}, nil
}

// Log writes an event.
func (a *Audit) Log(event string, fields map[string]any) {
	if a == nil {
		return
	}
	rec := map[string]any{"ts": time.Now().Format(time.RFC3339), "session": a.session, "profile": a.profile, "event": event}
	for k, v := range fields {
		rec[k] = v
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.f.Write(append(b, '\n'))
}

// Path is the audit file location.
func (a *Audit) Path() string {
	if a == nil {
		return ""
	}
	return a.f.Name()
}

// Close closes the file.
func (a *Audit) Close() error {
	if a == nil {
		return nil
	}
	return a.f.Close()
}
