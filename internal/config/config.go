// Package config loads forge's profiles. A profile bundles where requests go
// (Anthropic or LiteLLM), which models the aliases map to, and how much the
// agent is allowed to do on its own.
package config

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sort"
)

// Price is USD per million tokens, for cost estimates.
type Price struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cache_read"`
	CacheWrite float64 `json:"cache_write"`
}

// Profile is one environment (home, work, ...).
type Profile struct {
	BaseURL          string            `json:"base_url"`
	APIKeyEnv        string            `json:"api_key_env"`
	Auth             string            `json:"auth"` // "x-api-key" or "bearer"
	Models           map[string]string `json:"models"`
	DefaultModel     string            `json:"default_model"`
	MaxTokens        int               `json:"max_tokens"`
	PromptCaching    bool              `json:"prompt_caching"`
	Shell            string            `json:"shell"` // "off", "allowlist", "full"
	ShellAllowlist   []string          `json:"shell_allowlist"`
	CommandTimeout   int               `json:"command_timeout_seconds"`
	Permissions      map[string]string `json:"permissions"` // tool -> allow|ask|deny
	AllowAutoApprove bool              `json:"allow_auto_approve"`
	MaxSteps         int               `json:"max_steps"`
	TokenBudget      int               `json:"token_budget"`
	AuditDir         string            `json:"audit_dir"`
	Prices           map[string]Price  `json:"prices"`
}

// Config is the whole file.
type Config struct {
	DefaultProfile string             `json:"default_profile"`
	Profiles       map[string]Profile `json:"profiles"`
}

// DefaultPath is $FORGE_CONFIG or <user config dir>/forge/config.json.
func DefaultPath() string {
	if p := os.Getenv("FORGE_CONFIG"); p != "" {
		return p
	}
	dir, err := os.UserConfigDir()
	if err != nil {
		return "forge.json"
	}
	return filepath.Join(dir, "forge", "config.json")
}

// Load reads and validates the config.
func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config %s: %w (run `forge init` to create one)", path, err)
	}
	var c Config
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	if len(c.Profiles) == 0 {
		return nil, fmt.Errorf("config %s has no profiles", path)
	}
	for name, p := range c.Profiles {
		p.applyDefaults()
		if err := p.validate(); err != nil {
			return nil, fmt.Errorf("profile %q: %w", name, err)
		}
		c.Profiles[name] = p
	}
	return &c, nil
}

// Profile returns the named profile, or the default when name is empty.
func (c *Config) Profile(name string) (string, Profile, error) {
	if name == "" {
		name = c.DefaultProfile
	}
	p, ok := c.Profiles[name]
	if !ok {
		return "", Profile{}, fmt.Errorf("unknown profile %q (have: %v)", name, c.Names())
	}
	return name, p, nil
}

// Names lists profile names, sorted.
func (c *Config) Names() []string {
	out := make([]string, 0, len(c.Profiles))
	for n := range c.Profiles {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// ResolveModel maps an alias (or a raw model ID) to a model ID.
func (p Profile) ResolveModel(alias string) string {
	if alias == "" {
		alias = p.DefaultModel
	}
	if id, ok := p.Models[alias]; ok {
		return id
	}
	return alias
}

func (p *Profile) applyDefaults() {
	if p.Auth == "" {
		p.Auth = "x-api-key"
	}
	if p.MaxTokens == 0 {
		p.MaxTokens = 8192
	}
	if p.Shell == "" {
		p.Shell = "off"
	}
	if p.CommandTimeout == 0 {
		p.CommandTimeout = 120
	}
	if p.MaxSteps == 0 {
		p.MaxSteps = 40
	}
	if p.Permissions == nil {
		p.Permissions = map[string]string{}
	}
}

func (p Profile) validate() error {
	u, err := url.Parse(p.BaseURL)
	if err != nil || u.Host == "" {
		return fmt.Errorf("invalid base_url %q", p.BaseURL)
	}
	local := u.Hostname() == "localhost" || u.Hostname() == "127.0.0.1"
	if u.Scheme != "https" && !(u.Scheme == "http" && local) {
		return fmt.Errorf("base_url must be https (http only allowed for localhost)")
	}
	if p.APIKeyEnv == "" {
		return fmt.Errorf("api_key_env is required")
	}
	if p.Auth != "x-api-key" && p.Auth != "bearer" {
		return fmt.Errorf("auth must be x-api-key or bearer, got %q", p.Auth)
	}
	switch p.Shell {
	case "off", "allowlist", "full":
	default:
		return fmt.Errorf("shell must be off, allowlist or full, got %q", p.Shell)
	}
	for tool, mode := range p.Permissions {
		if mode != "allow" && mode != "ask" && mode != "deny" {
			return fmt.Errorf("permission for %s must be allow, ask or deny, got %q", tool, mode)
		}
	}
	if p.DefaultModel == "" {
		return fmt.Errorf("default_model is required")
	}
	return nil
}

// Example is the config written by `forge init`.
const Example = `{
  "default_profile": "anthropic",
  "profiles": {
    "anthropic": {
      "base_url": "https://api.anthropic.com",
      "api_key_env": "FORGE_ANTHROPIC_KEY",
      "auth": "x-api-key",
      "models": {
        "fast": "claude-haiku-5-5",
        "standard": "claude-sonnet-5-5",
        "strong": "claude-opus-5-5"
      },
      "default_model": "standard",
      "max_tokens": 8192,
      "prompt_caching": true,
      "shell": "full",
      "permissions": { "write_file": "allow", "edit_file": "allow", "run_command": "ask" },
      "allow_auto_approve": true,
      "max_steps": 60,
      "token_budget": 2000000
    },
    "litellm": {
      "base_url": "https://litellm.example.com",
      "api_key_env": "FORGE_LITELLM_KEY",
      "auth": "bearer",
      "models": {
        "fast": "REPLACE-with-litellm-model-name",
        "standard": "REPLACE-with-litellm-model-name",
        "strong": "REPLACE-with-litellm-model-name"
      },
      "default_model": "standard",
      "max_tokens": 8192,
      "prompt_caching": false,
      "shell": "allowlist",
      "shell_allowlist": ["git status", "git diff", "git log", "go build", "go test", "go vet"],
      "permissions": { "write_file": "ask", "edit_file": "ask", "run_command": "ask" },
      "allow_auto_approve": false,
      "max_steps": 30,
      "token_budget": 500000
    }
  }
}
`
