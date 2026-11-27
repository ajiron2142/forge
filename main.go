// Command forge is a small, policy-first coding agent for the Anthropic
// Messages API, usable directly against api.anthropic.com or through a
// LiteLLM proxy. Profiles decide both the backend and how much the agent may do.
package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/ajiron2142/forge/internal/agent"
	"github.com/ajiron2142/forge/internal/config"
	"github.com/ajiron2142/forge/internal/llm"
	"github.com/ajiron2142/forge/internal/tools"
)

const usage = `forge — a policy-first coding agent

usage:
  forge init                      write an example config
  forge profiles                  list profiles
  forge doctor  [-p profile]      check every profile (or just one)
  forge run     [flags] "task"    one-shot task
  forge chat    [flags]           interactive session

flags (run/chat):
  -p profile   profile name (default: config default_profile)
  -m model     model alias or ID (default: profile default_model)
  -C dir       workspace root (default: current directory)
  -yes         auto-approve "ask" tools (only if the profile allows it)
  -config f    config path (default: $FORGE_CONFIG or ~/.config/forge/config.json)
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	var err error
	switch cmd, args := os.Args[1], os.Args[2:]; cmd {
	case "init":
		err = cmdInit(args)
	case "profiles":
		err = cmdProfiles(args)
	case "doctor":
		err = cmdDoctor(ctx, args)
	case "run":
		err = cmdRun(ctx, args)
	case "chat":
		err = cmdChat(ctx, args)
	case "help", "-h", "--help":
		fmt.Print(usage)
	default:
		err = fmt.Errorf("unknown command %q\n\n%s", cmd, usage)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "forge:", err)
		os.Exit(1)
	}
}

type opts struct {
	profile, model, dir, config string
	yes                         bool
}

func parse(name string, args []string) (*opts, []string, error) {
	o := &opts{}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.StringVar(&o.profile, "p", "", "profile")
	fs.StringVar(&o.model, "m", "", "model alias or ID")
	fs.StringVar(&o.dir, "C", ".", "workspace root")
	fs.StringVar(&o.config, "config", config.DefaultPath(), "config path")
	fs.BoolVar(&o.yes, "yes", false, "auto-approve")
	if err := fs.Parse(args); err != nil {
		return nil, nil, err
	}
	return o, fs.Args(), nil
}

func cmdInit(args []string) error {
	o, _, err := parse("init", args)
	if err != nil {
		return err
	}
	if _, err := os.Stat(o.config); err == nil {
		return fmt.Errorf("%s already exists", o.config)
	}
	if err := os.MkdirAll(filepath.Dir(o.config), 0o700); err != nil {
		return err
	}
	if err := os.WriteFile(o.config, []byte(config.Example), 0o600); err != nil {
		return err
	}
	fmt.Println("wrote", o.config)
	fmt.Println("next: set your keys (e.g. export FORGE_ANTHROPIC_KEY=...), edit the litellm profile's base_url and model names (or delete it), then run `forge doctor`.")
	return nil
}

func cmdProfiles(args []string) error {
	o, _, err := parse("profiles", args)
	if err != nil {
		return err
	}
	cfg, err := config.Load(o.config)
	if err != nil {
		return err
	}
	for _, n := range cfg.Names() {
		p := cfg.Profiles[n]
		mark := " "
		if n == cfg.DefaultProfile {
			mark = "*"
		}
		fmt.Printf("%s %-8s %-40s shell=%-9s caching=%-5v model=%s\n", mark, n, p.BaseURL, p.Shell, p.PromptCaching, p.ResolveModel(""))
	}
	return nil
}

type session struct {
	name    string
	prof    config.Profile
	client  *llm.Client
	ws      *tools.Workspace
	agent   *agent.Agent
	audit   *agent.Audit
	stdin   *bufio.Reader
	modelID string
}

func newClient(prof config.Profile) (*llm.Client, error) {
	key := os.Getenv(prof.APIKeyEnv)
	if key == "" {
		return nil, fmt.Errorf("environment variable %s is not set", prof.APIKeyEnv)
	}
	return llm.New(prof.BaseURL, key, prof.Auth == "bearer")
}

func setup(o *opts) (*session, error) {
	cfg, err := config.Load(o.config)
	if err != nil {
		return nil, err
	}
	name, prof, err := cfg.Profile(o.profile)
	if err != nil {
		return nil, err
	}
	if o.yes && !prof.AllowAutoApprove {
		return nil, fmt.Errorf("profile %q does not allow -yes", name)
	}
	client, err := newClient(prof)
	if err != nil {
		return nil, err
	}
	ws, err := tools.NewWorkspace(o.dir, prof.Shell, prof.ShellAllowlist,
		time.Duration(prof.CommandTimeout)*time.Second, scrubList(cfg))
	if err != nil {
		return nil, err
	}
	auditDir := prof.AuditDir
	if auditDir == "" {
		auditDir = defaultAuditDir()
	}
	audit, err := agent.OpenAudit(auditDir, name)
	if err != nil {
		return nil, fmt.Errorf("open audit log: %w", err)
	}
	s := &session{name: name, prof: prof, client: client, ws: ws, audit: audit, stdin: bufio.NewReader(os.Stdin)}
	s.modelID = prof.ResolveModel(o.model)

	approve := s.askUser
	if o.yes {
		approve = func(tool, preview string) bool {
			fmt.Printf("  [auto-approved %s]\n", tool)
			return true
		}
	}
	s.agent = &agent.Agent{
		Client:      client,
		Model:       s.modelID,
		MaxTokens:   prof.MaxTokens,
		System:      systemPrompt(name, prof, ws),
		Tools:       ws.Specs(),
		Perms:       prof.Permissions,
		Approve:     approve,
		MaxSteps:    prof.MaxSteps,
		TokenBudget: prof.TokenBudget,
		Cache:       prof.PromptCaching,
		Audit:       audit,
		Out:         os.Stdout,
	}
	return s, nil
}

// scrubList is every API key env var named in the config, so no profile's key
// is ever visible to commands the agent runs.
func scrubList(cfg *config.Config) []string {
	var out []string
	for _, p := range cfg.Profiles {
		out = append(out, p.APIKeyEnv)
	}
	return append(out, "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
}

func defaultAuditDir() string {
	if d := os.Getenv("XDG_STATE_HOME"); d != "" {
		return filepath.Join(d, "forge")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ".forge"
	}
	return filepath.Join(home, ".local", "state", "forge")
}

func (s *session) askUser(tool, preview string) bool {
	fmt.Printf("\n┌ %s wants to run:\n%s└ approve? [y/N] ", tool, indent(preview))
	line, err := s.stdin.ReadString('\n')
	if err != nil {
		return false
	}
	ans := strings.ToLower(strings.TrimSpace(line))
	return ans == "y" || ans == "yes"
}

func indent(s string) string {
	var sb strings.Builder
	for _, l := range strings.Split(strings.TrimRight(s, "\n"), "\n") {
		sb.WriteString("│ " + l + "\n")
	}
	return sb.String()
}

func systemPrompt(name string, prof config.Profile, ws *tools.Workspace) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "You are forge, a careful coding agent. Workspace root: %s (all paths are relative to it). Profile: %s.\n", ws.Root, name)
	sb.WriteString("Inspect before changing: list, search and read first. Prefer edit_file for small changes. Keep replies short and say what you changed.\n")
	switch prof.Shell {
	case "off":
		sb.WriteString("You cannot run commands in this profile.\n")
	case "allowlist":
		sb.WriteString("Commands run without a shell and only from an allowlist; if you need something else, ask the user to run it.\n")
	}
	for _, f := range []string{"FORGE.md", "CLAUDE.md", "AGENTS.md"} {
		data, err := os.ReadFile(filepath.Join(ws.Root, f))
		if err == nil {
			fmt.Fprintf(&sb, "\nProject rules from %s:\n%s\n", f, data)
			break
		}
	}
	return sb.String()
}

func (s *session) summary() {
	u := s.agent.Usage
	fmt.Printf("\n[%s · %s] tokens in=%d out=%d cache_write=%d cache_read=%d", s.name, s.modelID,
		u.InputTokens, u.OutputTokens, u.CacheCreationInputTokens, u.CacheReadInputTokens)
	if p, ok := s.prof.Prices[s.modelID]; ok {
		cost := (float64(u.InputTokens)*p.Input + float64(u.OutputTokens)*p.Output +
			float64(u.CacheReadInputTokens)*p.CacheRead + float64(u.CacheCreationInputTokens)*p.CacheWrite) / 1e6
		fmt.Printf(" ≈ $%.4f", cost)
	}
	fmt.Printf("\n[audit] %s\n", s.audit.Path())
}

func cmdRun(ctx context.Context, args []string) error {
	o, rest, err := parse("run", args)
	if err != nil {
		return err
	}
	if len(rest) == 0 {
		return errors.New(`run needs a task, e.g. forge run "explain this repo"`)
	}
	s, err := setup(o)
	if err != nil {
		return err
	}
	defer s.audit.Close()
	_, err = s.agent.Run(ctx, nil, strings.Join(rest, " "))
	s.summary()
	return err
}

func cmdChat(ctx context.Context, args []string) error {
	o, _, err := parse("chat", args)
	if err != nil {
		return err
	}
	s, err := setup(o)
	if err != nil {
		return err
	}
	defer s.audit.Close()
	fmt.Printf("forge chat · profile %s · model %s · %s\ncommands: /model <alias>, /usage, /clear, /exit\n", s.name, s.modelID, s.ws.Root)

	var history []llm.Message
	for {
		fmt.Print("\n> ")
		line, err := s.stdin.ReadString('\n')
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		line = strings.TrimSpace(line)
		switch {
		case line == "":
			continue
		case line == "/exit" || line == "/quit":
			s.summary()
			return nil
		case line == "/usage":
			s.summary()
			continue
		case line == "/clear":
			history = nil
			fmt.Println("(history cleared)")
			continue
		case strings.HasPrefix(line, "/model"):
			alias := strings.TrimSpace(strings.TrimPrefix(line, "/model"))
			s.modelID = s.prof.ResolveModel(alias)
			s.agent.Model = s.modelID
			fmt.Println("model:", s.modelID)
			continue
		}
		turnCtx, cancel := context.WithCancel(ctx)
		history, err = s.agent.Run(turnCtx, history, line)
		cancel()
		if err != nil {
			fmt.Println("error:", err)
			if errors.Is(err, agent.ErrBudget) {
				s.summary()
				return err
			}
		}
	}
	s.summary()
	return nil
}
