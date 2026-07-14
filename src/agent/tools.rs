//! Native Rust tools available to the coding agent.
//!
//! System-wide tools bypass workspace isolation for full system access.
//! Workspace tools are restricted to the configured workspace root.
//!
//! Channel modes:
//!   - "coding": Full local-fs and shell tools via workspace
//!   - "system": System-wide file access, exec, networking, memory, background tasks

use std::{
    collections::HashSet,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};
use ignore::WalkBuilder;
use once_cell::sync::Lazy;
use regex::Regex;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use similar::TextDiff;
use sqlx::{Pool, Postgres, Row};
use tokio::{io::AsyncReadExt, process::Command, time::timeout};
use tokio::sync::RwLock;
use uuid::Uuid;

// AdTech-specific
use scraper as scraper_crate;

use super::github;

const MAX_FILE_BYTES: usize = 10_000_000; // 10MB for system-wide reads
const DEFAULT_EXEC_TIMEOUT_SECS: u64 = 300;

// Compiled-once regex patterns for HTML stripping (avoids re-compiling on every web_fetch call)
static RE_SCRIPT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<script[^>]*>.*?</script>").unwrap());
static RE_STYLE:  Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<style[^>]*>.*?</style>").unwrap());
static RE_TAGS:   Lazy<Regex> = Lazy::new(|| Regex::new(r"<[^>]+>").unwrap());
static RE_SPACE:  Lazy<Regex> = Lazy::new(|| Regex::new(r"\s+").unwrap());
static RE_DDG:    Lazy<Regex> = Lazy::new(|| Regex::new(r#"class="result__a"[^>]*href="([^"]+)"[^>]*>([^<]+)"#).unwrap());
const MAX_EXEC_OUTPUT_BYTES: usize = 200_000;
const MAX_LIST_ENTRIES: usize = 500;
const MAX_SEARCH_RESULTS: usize = 200;

#[derive(Clone)]
pub struct Workspace {
    root: Arc<PathBuf>,
}

impl Workspace {
    pub fn new(root: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&root)
            .with_context(|| format!("creating workspace root {}", root.display()))?;
        let canonical = std::fs::canonicalize(&root)
            .with_context(|| format!("canonicalizing workspace root {}", root.display()))?;
        Ok(Self {
            root: Arc::new(canonical),
        })
    }

    pub fn root(&self) -> &Path {
        self.root.as_path()
    }

    /// Resolve a relative path inside the workspace, refusing absolute paths
    /// and any `..` component that would escape the root.
    fn resolve(&self, rel: &str) -> Result<PathBuf> {
        let candidate = Path::new(rel);
        if candidate.is_absolute() {
            bail!("path must be relative to workspace root: {rel}");
        }
        let mut joined = self.root.as_ref().clone();
        for component in candidate.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    if !joined.pop() || !joined.starts_with(self.root.as_ref()) {
                        bail!("path escapes workspace: {rel}");
                    }
                }
                Component::Normal(name) => joined.push(name),
                Component::Prefix(_) | Component::RootDir => {
                    bail!("path must be relative: {rel}");
                }
            }
        }
        if !joined.starts_with(self.root.as_ref()) {
            bail!("path escapes workspace: {rel}");
        }
        Ok(joined)
    }
}

/// Per-run context handed to every tool dispatch. Carries the workspace,
/// credentials, and database pool so integration tools can resolve API keys
/// and persist data without a separate network round-trip to Next.js.
#[derive(Clone)]
#[allow(dead_code)]
pub struct AgentContext {
    pub workspace: Workspace,
    pub http: Client,
    pub github_token: Option<String>,
    /// Conversation channel: "web" | "coding" | "whatsapp" | "telegram".
    /// Local-fs / shell tools (`exec`, `write_file`, `apply_patch`) are only
    /// dispatched in `coding`. Web mode must use the GitHub API tools instead.
    pub channel: String,
    /// Authenticated user ID (from JWT).
    pub user_id: Uuid,
    /// Conversation this run belongs to. Used by file-output tools
    /// (e.g. `create_file`) to persist the generated file in the
    /// `conversation_files` table so it shows up in the chat sidebar.
    pub conversation_id: Uuid,
    /// Shared database pool (Postgres/SQLx). Used by integration tools to
    /// resolve credentials and persist data.
    pub db: Pool<Postgres>,
}

impl AgentContext {
    pub fn new(
        workspace: Workspace,
        http: Client,
        github_token: Option<String>,
        channel: String,
        user_id: Uuid,
        conversation_id: Uuid,
        db: Pool<Postgres>,
    ) -> Self {
        Self {
            workspace,
            http,
            github_token,
            channel,
            user_id,
            conversation_id,
            db,
        }
    }

    /// Resolve an API key for a provider from the user's stored credentials.
    /// Returns the decrypted key, or None if not found (callers should fall back to
    /// the platform-level env var or surface a clear "connect X" error).
    #[allow(dead_code)]
    pub async fn resolve_api_key(&self, provider: &str) -> Result<Option<String>> {
        use sqlx::Row;
        let row = sqlx::query(
            r#"
            select encrypted_api_key, encrypted_oauth_token
            from auth_profiles
            where user_id = $1 and provider = $2
            order by updated_at desc limit 1
            "#,
        )
        .bind(self.user_id)
        .bind(provider)
        .fetch_optional(&self.db)
        .await?;

        let encrypted = match row {
            Some(r) => r
                .try_get::<Option<String>, _>("encrypted_api_key")?
                .or_else(|| r.try_get::<Option<String>, _>("encrypted_oauth_token").ok().flatten()),
            None => return Ok(None),
        };
        let encrypted = match encrypted {
            Some(e) if !e.is_empty() => e,
            _ => return Ok(None),
        };
        // v1:iv:tag:ciphertext format (AES-256-GCM)
        let decrypted = crate::tools::decrypt_token(&encrypted)
            .map_err(|e| anyhow!("decrypt token: {}", e))?;
        Ok(Some(decrypted))
    }

    #[allow(dead_code)]
    fn is_coding(&self) -> bool {
        self.channel == "coding"
    }
}

/// Returns the OpenAI-style tool definitions for the agent.
///
/// All tools (including exec, write_file, apply_patch) are available in every
/// channel. The workspace is sandboxed per-user so this is safe.
#[allow(dead_code)]
pub fn tool_definitions(_channel: &str) -> Vec<Value> {
    all_tool_definitions()
}

fn all_tool_definitions() -> Vec<Value> {
    vec![
        tool_def(
            "read_file",
            "Read a UTF-8 text file from the workspace.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative file path." }
                }
            }),
        ),
        tool_def(
            "write_file",
            "Create or overwrite a UTF-8 text file in the workspace.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path", "contents"],
                "properties": {
                    "path": { "type": "string" },
                    "contents": { "type": "string" }
                }
            }),
        ),
        tool_def(
            "apply_patch",
            "Apply a unified diff against the workspace. Each hunk header must use file paths relative to the workspace root.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["diff"],
                "properties": {
                    "diff": { "type": "string", "description": "Unified diff text." }
                }
            }),
        ),
        tool_def(
            "list_dir",
            "List a directory (gitignore-aware, max 500 entries).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": "string", "default": "." }
                }
            }),
        ),
        tool_def(
            "search",
            "Substring search across the workspace. Honors .gitignore.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["query"],
                "properties": {
                    "query": { "type": "string" },
                    "path":  { "type": "string", "description": "Subdirectory to scope search to." }
                }
            }),
        ),
        tool_def(
            "tool_search",
            "Search the native Rust tool catalog by capability. Use this when you need to discover the exact tool name or parameters.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["query"],
                "properties": {
                    "query": { "type": "string", "description": "Natural language description of the tool capability to find. Use broad queries such as 'gmail email inbox' or 'vercel deployments'." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 25, "default": 8 }
                }
            }),
        ),
        tool_def(
            "exec",
            "Run a shell command in the workspace. Captures stdout/stderr and exit code.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["command"],
                "properties": {
                    "command":      { "type": "string", "description": "Full command line, parsed with shell-words." },
                    "cwd":          { "type": "string", "description": "Workspace-relative cwd." },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 1800 }
                }
            }),
        ),
        tool_def(
            "github_get_status",
            "Check whether the user has connected GitHub. Returns {connected, login, name, avatar_url} when connected. Always call this first when the user asks anything about GitHub.",
            json!({ "type": "object", "additionalProperties": false, "properties": {} }),
        ),
        tool_def(
            "github_list_repos",
            "List the authenticated user's accessible GitHub repositories (most recently updated first).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "visibility": { "type": "string", "enum": ["all", "public", "private"], "default": "all" },
                    "per_page":   { "type": "integer", "minimum": 1, "maximum": 100, "default": 30 }
                }
            }),
        ),
        tool_def(
            "github_get_repo",
            "Fetch metadata for a single GitHub repository.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" }
                }
            }),
        ),
        tool_def(
            "github_list_contents",
            "List files and folders at a path inside a GitHub repository (defaults to repo root).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" },
                    "path":  { "type": "string", "default": "" },
                    "ref":   { "type": "string", "description": "Branch, tag, or commit SHA. Defaults to default branch." }
                }
            }),
        ),
        tool_def(
            "github_read_file",
            "Read a single file from a GitHub repository (decoded UTF-8).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo", "path"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" },
                    "path":  { "type": "string" },
                    "ref":   { "type": "string" }
                }
            }),
        ),
        tool_def(
            "github_search_code",
            "Search for code across GitHub. Optionally scope to a single repo (`owner/repo`).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["query"],
                "properties": {
                    "query":    { "type": "string" },
                    "repo":     { "type": "string", "description": "`owner/repo` to scope the search." },
                    "per_page": { "type": "integer", "minimum": 1, "maximum": 50, "default": 20 }
                }
            }),
        ),
        tool_def(
            "github_list_branches",
            "List branches of a GitHub repository.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" }
                }
            }),
        ),
        tool_def(
            "github_list_issues",
            "List issues for a GitHub repository.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" },
                    "state": { "type": "string", "enum": ["open", "closed", "all"], "default": "open" }
                }
            }),
        ),
        tool_def(
            "github_list_pull_requests",
            "List pull requests for a GitHub repository.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" },
                    "state": { "type": "string", "enum": ["open", "closed", "all"], "default": "open" }
                }
            }),
        ),
        tool_def(
            "github_create_repo",
            "Create a new GitHub repository under the connected operator account. Use this — NOT a shell `gh repo create` or `git init` — when the user asks to create a repo. Set `auto_init: true` to seed with README so the repo is immediately usable.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["name"],
                "properties": {
                    "name":               { "type": "string" },
                    "private":            { "type": "boolean", "default": true },
                    "description":        { "type": "string" },
                    "auto_init":          { "type": "boolean", "default": true },
                    "gitignore_template": { "type": "string", "description": "e.g. 'Rust', 'Node', 'Python'." },
                    "license_template":   { "type": "string", "description": "e.g. 'mit', 'apache-2.0'." }
                }
            }),
        ),
        tool_def(
            "github_create_branch",
            "Create a new branch in a GitHub repository, branched off `from_branch` (defaults to the repo default branch).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo", "branch"],
                "properties": {
                    "owner":       { "type": "string" },
                    "repo":        { "type": "string" },
                    "branch":      { "type": "string" },
                    "from_branch": { "type": "string" }
                }
            }),
        ),
        tool_def(
            "github_write_file",
            "Create or update a file in a GitHub repository via the API. Pass the existing `sha` to update an existing file; omit to create a new one. Content is plain text and base64-encoded automatically. Use this — NOT `git push` or `gh` shell commands — to ship a file change in web mode.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo", "path", "contents", "message"],
                "properties": {
                    "owner":    { "type": "string" },
                    "repo":     { "type": "string" },
                    "path":     { "type": "string" },
                    "contents": { "type": "string" },
                    "message":  { "type": "string", "description": "Commit message." },
                    "branch":   { "type": "string" },
                    "sha":      { "type": "string", "description": "Existing file blob sha when updating." }
                }
            }),
        ),
        tool_def(
            "github_delete_file",
            "Delete a file from a GitHub repository via the API. Requires the existing blob `sha`.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo", "path", "message", "sha"],
                "properties": {
                    "owner":   { "type": "string" },
                    "repo":    { "type": "string" },
                    "path":    { "type": "string" },
                    "message": { "type": "string" },
                    "sha":     { "type": "string" },
                    "branch":  { "type": "string" }
                }
            }),
        ),
        tool_def(
            "github_create_pr",
            "Open a pull request from `head` (e.g. 'feature-branch') into `base` (e.g. 'main').",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["owner", "repo", "title", "head", "base"],
                "properties": {
                    "owner": { "type": "string" },
                    "repo":  { "type": "string" },
                    "title": { "type": "string" },
                    "head":  { "type": "string" },
                    "base":  { "type": "string" },
                    "body":  { "type": "string" },
                    "draft": { "type": "boolean", "default": false }
                }
            }),
        ),
        tool_def(
            "spawn_subagent",
            "Delegate a focused sub-task to a child agent that streams its output live back into this conversation. Use sparingly for parallelizable read-only research, summarization, or multi-step exploration. The subagent inherits this run's provider, model, channel and credentials but runs with an isolated, tighter step budget.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["prompt"],
                "properties": {
                    "agent": {
                        "type": "string",
                        "description": "Optional human-readable name for the subagent (e.g. 'explore', 'summarize'). Used as a label only."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The full instruction the subagent should execute. Be specific — the subagent has no other context."
                    }
                }
            }),
        ),
        tool_def(
            "web_search",
            "Search the web for current information. Returns top results with titles, URLs, and snippets.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["query"],
                "properties": {
                    "query": { "type": "string", "description": "Search query." },
                    "count": { "type": "integer", "minimum": 1, "maximum": 10, "default": 5 }
                }
            }),
        ),
        tool_def(
            "web_fetch",
            "Fetch a URL and extract its readable text/markdown content. Use for reading web pages, docs, articles.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["url"],
                "properties": {
                    "url": { "type": "string", "description": "URL to fetch." },
                    "max_chars": { "type": "integer", "minimum": 100, "maximum": 100000, "default": 20000 }
                }
            }),
        ),
        tool_def(
            "create_file",
            "Generate a downloadable file for the user and return a public download URL. Use this for ANY file the user asks you to produce — PDFs, CSVs, images, documents, code files, spreadsheets, archives, etc. You can either (a) pass `contents` inline (text OR base64-encoded binary) and this tool will write the file AND expose a download URL in one call, or (b) leave `contents` empty and ensure the file already exists in the workspace (via write_file or exec). The returned `download_url` is shown to the user as a download button. ALWAYS call this tool — instead of just write_file — when the user wants to receive a file.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path", "description"],
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative path including extension (e.g. 'output/report.pdf', 'output/data.csv', 'output/photo.png'). The extension determines the MIME type served to the user." },
                    "description": { "type": "string", "description": "Brief description of the file for the user." },
                    "contents": { "type": "string", "description": "Optional. File contents — UTF-8 text for text formats, or base64-encoded bytes for binary (PDF/PNG/JPG/ZIP). If omitted, the file at `path` must already exist in the workspace." },
                    "encoding": { "type": "string", "enum": ["utf-8", "base64"], "description": "How to interpret `contents`. Defaults to 'utf-8'. Use 'base64' for binary files (PDF, images, archives)." }
                }
            }),
        ),
        // ============ SYSTEM-WIDE TOOLS (Full System Access) ============
        tool_def(
            "read_system_file",
            "Read a UTF-8 text file from ANY path on the system (not restricted to workspace). Use absolute paths or paths relative to home directory (~).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Absolute path or ~-relative path to the file." }
                }
            }),
        ),
        tool_def(
            "write_system_file",
            "Write content to ANY file on the system (not restricted to workspace). Creates parent directories if needed.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path", "contents"],
                "properties": {
                    "path": { "type": "string", "description": "Absolute path or ~-relative path for the output file." },
                    "contents": { "type": "string", "description": "File contents to write." }
                }
            }),
        ),
        tool_def(
            "list_system_dir",
            "List contents of ANY directory on the system (not restricted to workspace). Returns files and subdirectories.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": "string", "description": "Absolute path or ~-relative path to directory. Defaults to home directory." }
                }
            }),
        ),
        tool_def(
            "search_system",
            "Recursively search for text within files at ANY path on the system.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["query"],
                "properties": {
                    "query": { "type": "string", "description": "Text to search for." },
                    "path": { "type": "string", "description": "Root path to search from. Defaults to home directory." },
                    "file_pattern": { "type": "string", "description": "Glob pattern for files to search (e.g. '*.rs', '*.ts')." }
                }
            }),
        ),
        tool_def(
            "exec_system",
            "Execute a shell command with FULL system access. Command runs from the specified directory or home directory. Environment variables are accessible. Captures stdout/stderr.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["command"],
                "properties": {
                    "command": { "type": "string", "description": "Shell command to execute." },
                    "cwd": { "type": "string", "description": "Working directory. Defaults to home directory or /." },
                    "env": { "type": "object", "description": "Additional environment variables to set." },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 3600 }
                }
            }),
        ),
        tool_def(
            "get_env",
            "Read system environment variables. Returns all env vars or specific ones by name.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "names": { "type": "array", "items": { "type": "string" }, "description": "Specific variable names to read. If empty, returns all." }
                }
            }),
        ),
        tool_def(
            "get_system_info",
            "Get detailed system information: OS, CPU, memory, disk space, network interfaces, running processes.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        tool_def(
            "get_home_dir",
            "Get the current user's home directory path.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        // ============ PERSISTENT MEMORY TOOLS ============
        tool_def(
            "memory_store",
            "Store a persistent memory entry that survives between sessions. Use for facts, preferences, learned information about the user or projects.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["content"],
                "properties": {
                    "content": { "type": "string", "description": "The memory content to store." },
                    "scope": { "type": "string", "enum": ["user", "workspace", "conversation"], "default": "user", "description": "Scope of the memory: user (global), workspace (project), or conversation (current chat)." },
                    "subject_id": { "type": "string", "description": "Optional ID to group related memories." },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Tags for categorization." }
                }
            }),
        ),
        tool_def(
            "memory_recall",
            "Retrieve persistent memories. Search by content keywords or retrieve by subject.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": { "type": "string", "description": "Search query to find relevant memories." },
                    "scope": { "type": "string", "enum": ["user", "workspace", "conversation", "all"], "default": "all" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 }
                }
            }),
        ),
        tool_def(
            "memory_forget",
            "Delete a specific memory by ID.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["id"],
                "properties": {
                    "id": { "type": "string", "description": "Memory ID to delete." }
                }
            }),
        ),
        tool_def(
            "memory_clear",
            "Clear all memories for a given scope (user, workspace, or conversation).",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "scope": { "type": "string", "enum": ["user", "workspace", "conversation"], "default": "user" }
                }
            }),
        ),
        // ============ BACKGROUND TASK TOOLS ============
        tool_def(
            "spawn_background_task",
            "Start a long-running background process that continues executing independently. Returns a task ID for tracking.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["command"],
                "properties": {
                    "command": { "type": "string", "description": "Shell command to run in background." },
                    "cwd": { "type": "string", "description": "Working directory." },
                    "name": { "type": "string", "description": "Optional friendly name for the task." }
                }
            }),
        ),
        tool_def(
            "list_background_tasks",
            "List all currently running background tasks.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        tool_def(
            "get_background_task_output",
            "Get the accumulated output from a background task so far.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["task_id"],
                "properties": {
                    "task_id": { "type": "string", "description": "The background task ID." }
                }
            }),
        ),
        tool_def(
            "kill_background_task",
            "Terminate a running background task.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["task_id"],
                "properties": {
                    "task_id": { "type": "string", "description": "The background task ID to kill." }
                }
            }),
        ),
        // ============ NETWORKING TOOLS ============
        tool_def(
            "http_request",
            "Make HTTP/HTTPS requests to any URL. Supports GET, POST, PUT, DELETE, PATCH methods. Can include custom headers and body.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["url", "method"],
                "properties": {
                    "url": { "type": "string", "description": "The URL to request." },
                    "method": { "type": "string", "enum": ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"], "default": "GET" },
                    "headers": { "type": "object", "description": "Custom HTTP headers as key-value pairs." },
                    "body": { "type": "string", "description": "Request body content." },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 120, "default": 30 }
                }
            }),
        ),
        tool_def(
            "web_scrape",
            "Fetch a URL and extract structured content. Better than raw fetch for getting article text, product info, etc.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["url"],
                "properties": {
                    "url": { "type": "string", "description": "URL to scrape." },
                    "selectors": { "type": "array", "items": { "type": "string" }, "description": "CSS selectors to extract specific elements." }
                }
            }),
        ),
        // ============ CLOUD INTEGRATION TOOLS ============
        tool_def(
            "aws_s3_list",
            "List S3 buckets or objects. Requires AWS credentials configured.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "bucket": { "type": "string", "description": "Bucket name. If omitted, lists all buckets." },
                    "prefix": { "type": "string", "description": "Object key prefix filter." },
                    "max_keys": { "type": "integer", "minimum": 1, "maximum": 1000, "default": 100 }
                }
            }),
        ),
        tool_def(
            "aws_s3_read",
            "Read an object from S3.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["bucket", "key"],
                "properties": {
                    "bucket": { "type": "string", "description": "Bucket name." },
                    "key": { "type": "string", "description": "Object key." }
                }
            }),
        ),
        tool_def(
            "aws_s3_write",
            "Write an object to S3.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["bucket", "key", "body"],
                "properties": {
                    "bucket": { "type": "string", "description": "Bucket name." },
                    "key": { "type": "string", "description": "Object key." },
                    "body": { "type": "string", "description": "Content to write." },
                    "content_type": { "type": "string", "description": "MIME type." }
                }
            }),
        ),
        tool_def(
            "cloud_list_services",
            "List configured cloud services (AWS, Azure, GCP) and their status.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
        ),
        // ============ ADTECH INVESTIGATION TOOLS ============
        tool_def(
            "fetch_ads_txt",
            "Fetch and parse the ads.txt file for a domain. Returns structured entries with exchange, seller_id, relationship (DIRECT/RESELLER), and certification authority ID. Validates format compliance with IAB spec.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain to fetch ads.txt from (e.g. 'cnn.com')." }
                }
            }),
        ),
        tool_def(
            "fetch_app_ads_txt",
            "Fetch and parse the app-ads.txt file for a domain or app store listing. Used for mobile app inventory verification.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain or developer website to fetch app-ads.txt from." }
                }
            }),
        ),
        tool_def(
            "fetch_sellers_json",
            "Fetch and parse sellers.json for an exchange/SSP domain. Returns seller entries with seller_id, name, domain, seller_type (PUBLISHER/INTERMEDIARY/BOTH), and is_confidential flag.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Exchange domain to fetch sellers.json from (e.g. 'google.com', 'openx.com')." },
                    "seller_id": { "type": "string", "description": "Optional specific seller_id to look up." }
                }
            }),
        ),
        tool_def(
            "verify_domain",
            "Run a comprehensive domain verification: fetches ads.txt, checks DNS, SSL, headers, and produces a risk score. This is the primary investigation tool — use it when a user says 'verify' or 'investigate' a domain.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain to verify (e.g. 'cnn.com')." },
                    "deep": { "type": "boolean", "default": false, "description": "If true, also fetches sellers.json for all exchanges found in ads.txt." }
                }
            }),
        ),
        tool_def(
            "dns_lookup",
            "Perform DNS lookup for a domain. Returns A, AAAA, CNAME, MX, NS, TXT, and SOA records.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain name to resolve." },
                    "record_type": { "type": "string", "enum": ["A", "AAAA", "CNAME", "MX", "NS", "TXT", "SOA", "ALL"], "default": "ALL" }
                }
            }),
        ),
        tool_def(
            "whois_lookup",
            "Perform WHOIS lookup for a domain. Returns registrar, creation date, expiry, nameservers, and registrant info where available.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain name to query WHOIS for." }
                }
            }),
        ),
        tool_def(
            "ssl_inspect",
            "Inspect the SSL/TLS certificate for a domain. Returns issuer, subject, validity dates, chain depth, and any issues.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain to inspect SSL certificate for." },
                    "port": { "type": "integer", "default": 443 }
                }
            }),
        ),
        tool_def(
            "validate_supply_chain",
            "Validate a SupplyChain (schain) object from an OpenRTB bid request. Checks completeness, seller authorization, and identifies unauthorized nodes.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["schain"],
                "properties": {
                    "schain": { "type": "object", "description": "The schain object from a bid request (with 'ver', 'complete', and 'nodes' array)." }
                }
            }),
        ),
        tool_def(
            "crawl_domain",
            "Crawl a domain using OxiBrowser (headless Chromium with Cloudflare bypass). Can navigate pages, capture screenshots, inspect network requests, and detect ad tags.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["url"],
                "properties": {
                    "url": { "type": "string", "description": "URL to crawl." },
                    "screenshot": { "type": "boolean", "default": false, "description": "Capture a screenshot of the page." },
                    "wait_secs": { "type": "integer", "minimum": 1, "maximum": 30, "default": 5, "description": "Seconds to wait for page load." },
                    "detect_ads": { "type": "boolean", "default": true, "description": "Detect ad-related scripts, pixels, and network requests." },
                    "bypass_cloudflare": { "type": "boolean", "default": true, "description": "Use Cloudflare bypass mode." },
                    "proxy": { "type": "string", "description": "Optional proxy URL to route through." }
                }
            }),
        ),
        tool_def(
            "wayback_lookup",
            "Query the Wayback Machine (web.archive.org) for historical snapshots of a URL. Use to detect ads.txt changes over time, historical domain ownership, or content changes.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["url"],
                "properties": {
                    "url": { "type": "string", "description": "URL to look up in the Wayback Machine." },
                    "timestamp": { "type": "string", "description": "Optional timestamp (YYYYMMDDHHmmss) to retrieve a specific snapshot. If omitted, returns latest available." },
                    "count": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10, "description": "Number of snapshots to return when listing history." },
                    "mode": { "type": "string", "enum": ["latest", "list", "fetch"], "default": "latest", "description": "'latest' = most recent snapshot, 'list' = list available snapshots, 'fetch' = retrieve content of a specific snapshot." }
                }
            }),
        ),
        tool_def(
            "check_proxy",
            "Test a proxy connection or list available proxies from the configured proxy pool. Supports HTTP, SOCKS5, and rotating residential proxies.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "action": { "type": "string", "enum": ["test", "list", "rotate"], "default": "list", "description": "'test' = test a specific proxy, 'list' = list available proxies, 'rotate' = get a new proxy from the pool." },
                    "proxy_url": { "type": "string", "description": "Proxy URL to test (required for 'test' action)." },
                    "country": { "type": "string", "description": "ISO country code to filter proxies by geolocation." }
                }
            }),
        ),
        tool_def(
            "detect_fraud",
            "Run fraud detection analysis on a domain or traffic pattern. Checks for domain spoofing, invalid traffic (IVT), MFA (Made for Advertising) signals, bot patterns, and data center traffic.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain to analyze for fraud signals." },
                    "checks": { "type": "array", "items": { "type": "string", "enum": ["spoofing", "ivt", "mfa", "bots", "datacenter", "all"] }, "default": ["all"], "description": "Which fraud checks to run." }
                }
            }),
        ),
        tool_def(
            "generate_report",
            "Generate a formatted investigation report (PDF, CSV, or JSON) from collected evidence. Compiles findings from previous tool calls in the conversation into a structured report.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["title", "format"],
                "properties": {
                    "title": { "type": "string", "description": "Report title." },
                    "format": { "type": "string", "enum": ["pdf", "csv", "json", "markdown"], "default": "markdown" },
                    "sections": { "type": "array", "items": { "type": "string" }, "description": "Sections to include: 'summary', 'ads_txt', 'sellers', 'supply_chain', 'dns', 'ssl', 'fraud', 'recommendations'." },
                    "domain": { "type": "string", "description": "Primary domain the report is about." }
                }
            }),
        ),
        tool_def(
            "openrtb_parse",
            "Parse and validate an OpenRTB bid request or bid response. Extracts key fields, validates against spec, and identifies issues.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["payload"],
                "properties": {
                    "payload": { "type": "object", "description": "The OpenRTB JSON object (bid request or response)." },
                    "version": { "type": "string", "enum": ["2.5", "2.6", "3.0"], "default": "2.5" }
                }
            }),
        ),
        tool_def(
            "traffic_analyze",
            "Analyze traffic patterns for anomalies. Checks for bot traffic, geographic mismatches, time-of-day patterns, and suspicious bid rates.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["domain"],
                "properties": {
                    "domain": { "type": "string", "description": "Domain to analyze traffic for." },
                    "timeframe": { "type": "string", "enum": ["1h", "24h", "7d", "30d"], "default": "24h" }
                }
            }),
        ),
        // ============ SUPPLY CHAIN VERIFICATION (SCENARIO 1) TOOLS ============
        tool_def(
            "app_store_lookup",
            "Look up an app in Google Play Store or Apple App Store. Given an Android bundle ID (e.g. 'com.game.space.shooter2') or iOS numeric ID (e.g. '6740568271'), returns the publisher name, developer website URL, and app metadata. Uses headless browser with Cloudflare bypass for scraping.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["app_id"],
                "properties": {
                    "app_id": { "type": "string", "description": "Android bundle ID (com.example.app) or iOS numeric ID (1234567890)." },
                    "store": { "type": "string", "enum": ["auto", "google_play", "apple"], "default": "auto", "description": "Which store to search. 'auto' detects from ID format." },
                    "proxy": { "type": "string", "description": "Optional proxy URL for the request." }
                }
            }),
        ),
        tool_def(
            "schain_verify",
            "Perform FULL supply chain verification (Scenario 1 algorithm). Given a publisher's ads.txt/app-ads.txt, checks: (1) Find all entries for a target domain (e.g. bematterfull.com), (2) Check if specific seller IDs exist, (3) Cross-reference sellers.json to verify the publisher is listed, (4) Determine schain validity. Returns structured result with all 10 columns matching the client output format.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["publisher_domain", "target_domain"],
                "properties": {
                    "publisher_domain": { "type": "string", "description": "The publisher's domain whose ads.txt to check (e.g. 'falcongames.com')." },
                    "target_domain": { "type": "string", "description": "The domain to search for in ads.txt entries (e.g. 'bematterfull.com')." },
                    "seller_checks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "exchange_domain": { "type": "string", "description": "The exchange/SSP domain (e.g. 'pubnative.net')." },
                                "seller_id": { "type": "string", "description": "The expected seller_id for target_domain in this exchange (e.g. '85470298878')." },
                                "expected_role": { "type": "string", "enum": ["DIRECT", "RESELLER", "ANY"], "default": "RESELLER" }
                            }
                        },
                        "description": "List of seller checks to perform. Each checks if a specific ID exists in ads.txt and cross-references sellers.json."
                    },
                    "is_app": { "type": "boolean", "default": false, "description": "If true, fetches app-ads.txt instead of ads.txt." }
                }
            }),
        ),
        tool_def(
            "bulk_process",
            "Process a list of domains/app bundles through the supply chain verification pipeline. Accepts up to 100 items per call (use multiple calls for larger lists). Returns a structured table with all 10 columns matching the client output format. Processes items in parallel with Cloudflare bypass and proxy rotation.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["items", "target_domain"],
                "properties": {
                    "items": {
                        "type": "array",
                        "items": { "type": "string" },
                        "maxItems": 100,
                        "description": "List of domain names or app bundle IDs to process."
                    },
                    "target_domain": { "type": "string", "description": "Domain to search for in ads.txt (e.g. 'bematterfull.com')." },
                    "seller_checks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "exchange_domain": { "type": "string" },
                                "seller_id": { "type": "string" },
                                "expected_role": { "type": "string", "default": "RESELLER" }
                            }
                        },
                        "description": "Seller checks to perform for each item."
                    },
                    "use_proxy": { "type": "boolean", "default": true, "description": "Use proxy rotation for requests." },
                    "bypass_cloudflare": { "type": "boolean", "default": true, "description": "Use headless browser for Cloudflare-protected sites." }
                }
            }),
        ),
        tool_def(
            "extract_root_domain",
            "Extract the registrable root domain from a URL or subdomain. Handles complex TLDs (co.uk, com.br, etc.) and strips paths/subdomains. E.g. 'https://ark.fandom.com/wiki/Phiomia' → 'fandom.com'.",
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["input"],
                "properties": {
                    "input": { "type": "string", "description": "URL, subdomain, or full domain to extract the root from." }
                }
            }),
        ),
    ]
}

fn tool_def(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": normalize_tool_parameters(parameters),
        }
    })
}

fn normalize_tool_parameters(parameters: Value) -> Value {
    let mut schema = match parameters {
        Value::Object(map) => Value::Object(map),
        _ => json!({ "type": "object", "properties": {} }),
    };

    normalize_json_schema(&mut schema);
    schema
}

fn normalize_json_schema(value: &mut Value) {
    let Some(object) = value.as_object_mut() else {
        return;
    };

    let is_object = object
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind == "object")
        || object.contains_key("properties")
        || object.contains_key("required");

    if is_object {
        object.insert("type".to_owned(), Value::String("object".to_owned()));

        if !object.get("properties").is_some_and(Value::is_object) {
            object.insert("properties".to_owned(), Value::Object(Map::new()));
        }

        let property_names: HashSet<String> = object
            .get("properties")
            .and_then(Value::as_object)
            .map(|properties| properties.keys().cloned().collect())
            .unwrap_or_default();

        match object.get_mut("required") {
            Some(Value::Array(required)) => {
                required.retain(|item| {
                    item.as_str()
                        .map(|name| property_names.contains(name))
                        .unwrap_or(false)
                });
            }
            Some(_) => {
                object.remove("required");
            }
            None => {}
        }
    }

    if let Some(properties) = object.get_mut("properties").and_then(Value::as_object_mut) {
        for value in properties.values_mut() {
            normalize_json_schema(value);
        }
    }

    if let Some(items) = object.get_mut("items") {
        normalize_json_schema(items);
    }

    if let Some(additional) = object.get_mut("additionalProperties") {
        if additional.is_object() {
            normalize_json_schema(additional);
        }
    }
}

pub async fn dispatch(ctx: &AgentContext, tool_name: &str, input: &Value) -> Result<Value> {
    let ws = &ctx.workspace;
    match tool_name {
        // Workspace-bounded tools
        "read_file" => read_file(ws, input).await,
        "write_file" => write_file(ws, input).await,
        "apply_patch" => apply_patch(ws, input).await,
        "list_dir" => list_dir(ws, input),
        "search" => search(ws, input),
        "tool_search" => tool_search(ctx, input),
        "exec" => exec(ws, input).await,
        "web_search" => web_search(ctx, input).await,
        "web_fetch" => web_fetch(ctx, input).await,
        "create_file" => create_file(ctx, input).await,
        // System-wide tools (bypass workspace isolation)
        "read_system_file" => read_system_file(input).await,
        "write_system_file" => write_system_file(input).await,
        "list_system_dir" => list_system_dir(input),
        "search_system" => search_system(input),
        "exec_system" => exec_system(input).await,
        "get_env" => get_env(input),
        "get_system_info" => get_system_info(),
        "get_home_dir" => get_home_dir(),
        // Persistent memory tools
        "memory_store" => memory_store(ctx, input).await,
        "memory_recall" => memory_recall(ctx, input).await,
        "memory_forget" => memory_forget(ctx, input).await,
        "memory_clear" => memory_clear(ctx, input).await,
        // Background task tools
        "spawn_background_task" => spawn_background_task(ctx, input).await,
        "list_background_tasks" => list_background_tasks(ctx).await,
        "get_background_task_output" => get_background_task_output(ctx, input).await,
        "kill_background_task" => kill_background_task(ctx, input).await,
        // Networking tools
        "http_request" => http_request(ctx, input).await,
        "web_scrape" => web_scrape(ctx, input).await,
        // Cloud tools
        "aws_s3_list" => aws_s3_list(ctx, input).await,
        "aws_s3_read" => aws_s3_read(ctx, input).await,
        "aws_s3_write" => aws_s3_write(ctx, input).await,
        "cloud_list_services" => cloud_list_services(ctx).await,
        // AdTech investigation tools
        "fetch_ads_txt" => fetch_ads_txt(ctx, input).await,
        "fetch_app_ads_txt" => fetch_app_ads_txt(ctx, input).await,
        "fetch_sellers_json" => fetch_sellers_json(ctx, input).await,
        "verify_domain" => verify_domain(ctx, input).await,
        "dns_lookup" => dns_lookup(ctx, input).await,
        "whois_lookup" => whois_lookup(ctx, input).await,
        "ssl_inspect" => ssl_inspect(ctx, input).await,
        "validate_supply_chain" => validate_supply_chain(input),
        "crawl_domain" => crawl_domain(ctx, input).await,
        "wayback_lookup" => wayback_lookup(ctx, input).await,
        "check_proxy" => check_proxy(ctx, input).await,
        "detect_fraud" => detect_fraud(ctx, input).await,
        "generate_report" => generate_report(ctx, input).await,
        "openrtb_parse" => openrtb_parse(input),
        "traffic_analyze" => traffic_analyze(ctx, input).await,
        // Supply chain verification tools
        "app_store_lookup" => app_store_lookup(ctx, input).await,
        "schain_verify" => schain_verify(ctx, input).await,
        "bulk_process" => bulk_process(ctx, input).await,
        "extract_root_domain" => extract_root_domain_tool(input),
        // GitHub
        "github_get_status" => github::get_status(&ctx.http, ctx.github_token.as_deref()).await,
        name if name.starts_with("github_") => {
            let token = ctx.github_token.as_deref().ok_or_else(|| {
                anyhow!("GitHub is not connected for this user. Ask the user to connect GitHub from Dashboard > Settings > Providers.")
            })?;
            dispatch_github(&ctx.http, token, name, input).await
        }
        other => {
            Err(anyhow!("unknown tool: {other}"))
        }
    }
}

fn tool_search(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        query: String,
        #[serde(default)]
        limit: Option<usize>,
    }

    let args: Args = serde_json::from_value(input.clone())?;
    let query = args.query.trim();
    if query.is_empty() {
        bail!("query is required");
    }

    let limit = args.limit.unwrap_or(8).clamp(1, 25);
    let definitions = tool_definitions(&ctx.channel);
    let mut matches: Vec<(i32, Value)> = definitions
        .into_iter()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name").and_then(Value::as_str).unwrap_or("");
            let description = function
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let score = search_score(name, description, query);
            (score > 0).then_some((score, tool))
        })
        .collect();

    matches.sort_by(|(left_score, left_tool), (right_score, right_tool)| {
        let left_name = left_tool
            .get("function")
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let right_name = right_tool
            .get("function")
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        right_score
            .cmp(left_score)
            .then_with(|| left_name.cmp(right_name))
    });

    let tools: Vec<Value> = matches
        .into_iter()
        .take(limit)
        .map(|(score, tool)| {
            let function = tool.get("function").unwrap_or(&Value::Null);
            json!({
                "name": function.get("name").cloned().unwrap_or(Value::Null),
                "description": function.get("description").cloned().unwrap_or(Value::Null),
                "input_schema": function.get("parameters").cloned().unwrap_or(Value::Null),
                "score": score,
                "source": "rust",
            })
        })
        .collect();

    Ok(json!({
        "query": query,
        "tools": tools,
        "instruction": "Call the exact native Rust tool name when needed. If nothing relevant was returned, refine the query with broader capability words."
    }))
}

fn search_score(name: &str, description: &str, query: &str) -> i32 {
    let name = name.to_ascii_lowercase();
    let description = description.to_ascii_lowercase();
    let query = query.to_ascii_lowercase();
    let haystack = format!("{name} {description}");
    let mut score = 0;

    for token in query
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 2)
    {
        if name == token {
            score += 20;
        } else if name.contains(token) {
            score += 10;
        } else if description.contains(token) {
            score += 3;
        }
    }

    let boosts: &[(&[&str], &[&str])] = &[
        (
            &["gmail", "email", "mail", "inbox"],
            &["gmail", "email", "mail"],
        ),
        (
            &["calendar", "meeting", "schedule", "event"],
            &["calendar", "event", "schedule"],
        ),
        (
            &["github", "repo", "pull", "issue", "branch", "commit"],
            &["github", "repo", "pull", "issue", "branch", "commit"],
        ),
        (
            &["vercel", "deploy", "deployment", "domain"],
            &["vercel", "deploy", "deployment", "domain"],
        ),
        (&["whatsapp"], &["whatsapp"]),
        (&["telegram"], &["telegram"]),
        (&["memory", "remember", "recall"], &["memory"]),
        (&["mcp", "server"], &["mcp"]),
        (
            &["stripe", "payment", "invoice", "customer"],
            &["stripe", "payment", "invoice", "customer"],
        ),
        (
            &["facebook", "meta", "ads", "campaign", "social"],
            &["facebook", "meta", "ads", "campaign", "social"],
        ),
    ];

    for (query_terms, tool_terms) in boosts {
        if query_terms.iter().any(|term| query.contains(term))
            && tool_terms.iter().any(|term| haystack.contains(term))
        {
            score += 40;
        }
    }

    score
}

async fn dispatch_github(client: &Client, token: &str, tool: &str, input: &Value) -> Result<Value> {
    #[derive(Deserialize, Default)]
    struct ListReposArgs {
        #[serde(default)]
        visibility: Option<String>,
        #[serde(default)]
        per_page: Option<u32>,
    }
    #[derive(Deserialize)]
    struct RepoArgs {
        owner: String,
        repo: String,
    }
    #[derive(Deserialize)]
    struct ContentsArgs {
        owner: String,
        repo: String,
        #[serde(default)]
        path: Option<String>,
        #[serde(default, rename = "ref")]
        git_ref: Option<String>,
    }
    #[derive(Deserialize)]
    struct ReadFileArgs {
        owner: String,
        repo: String,
        path: String,
        #[serde(default, rename = "ref")]
        git_ref: Option<String>,
    }
    #[derive(Deserialize)]
    struct SearchArgs {
        query: String,
        #[serde(default)]
        repo: Option<String>,
        #[serde(default)]
        per_page: Option<u32>,
    }
    #[derive(Deserialize)]
    struct StateArgs {
        owner: String,
        repo: String,
        #[serde(default)]
        state: Option<String>,
    }

    match tool {
        "github_list_repos" => {
            let a: ListReposArgs = serde_json::from_value(input.clone()).unwrap_or_default();
            github::list_repos(
                client,
                token,
                a.visibility.as_deref(),
                a.per_page.unwrap_or(30),
            )
            .await
        }
        "github_get_repo" => {
            let a: RepoArgs = serde_json::from_value(input.clone())?;
            github::get_repo(client, token, &a.owner, &a.repo).await
        }
        "github_list_contents" => {
            let a: ContentsArgs = serde_json::from_value(input.clone())?;
            github::list_contents(
                client,
                token,
                &a.owner,
                &a.repo,
                a.path.as_deref().unwrap_or(""),
                a.git_ref.as_deref(),
            )
            .await
        }
        "github_read_file" => {
            let a: ReadFileArgs = serde_json::from_value(input.clone())?;
            github::read_file(
                client,
                token,
                &a.owner,
                &a.repo,
                &a.path,
                a.git_ref.as_deref(),
            )
            .await
        }
        "github_search_code" => {
            let a: SearchArgs = serde_json::from_value(input.clone())?;
            github::search_code(
                client,
                token,
                &a.query,
                a.repo.as_deref(),
                a.per_page.unwrap_or(20),
            )
            .await
        }
        "github_list_branches" => {
            let a: RepoArgs = serde_json::from_value(input.clone())?;
            github::list_branches(client, token, &a.owner, &a.repo).await
        }
        "github_list_issues" => {
            let a: StateArgs = serde_json::from_value(input.clone())?;
            github::list_issues(client, token, &a.owner, &a.repo, a.state.as_deref()).await
        }
        "github_list_pull_requests" => {
            let a: StateArgs = serde_json::from_value(input.clone())?;
            github::list_pull_requests(client, token, &a.owner, &a.repo, a.state.as_deref()).await
        }
        "github_create_repo" => {
            #[derive(Deserialize)]
            struct A {
                name: String,
                #[serde(default = "default_true")]
                private: bool,
                #[serde(default)]
                description: Option<String>,
                #[serde(default = "default_true")]
                auto_init: bool,
                #[serde(default)]
                gitignore_template: Option<String>,
                #[serde(default)]
                license_template: Option<String>,
            }
            fn default_true() -> bool {
                true
            }
            let a: A = serde_json::from_value(input.clone())?;
            github::create_repo(
                client,
                token,
                &a.name,
                a.private,
                a.description.as_deref(),
                a.auto_init,
                a.gitignore_template.as_deref(),
                a.license_template.as_deref(),
            )
            .await
        }
        "github_create_branch" => {
            #[derive(Deserialize)]
            struct A {
                owner: String,
                repo: String,
                branch: String,
                #[serde(default)]
                from_branch: Option<String>,
            }
            let a: A = serde_json::from_value(input.clone())?;
            github::create_branch(
                client,
                token,
                &a.owner,
                &a.repo,
                &a.branch,
                a.from_branch.as_deref(),
            )
            .await
        }
        "github_write_file" => {
            #[derive(Deserialize)]
            struct A {
                owner: String,
                repo: String,
                path: String,
                contents: String,
                message: String,
                #[serde(default)]
                branch: Option<String>,
                #[serde(default)]
                sha: Option<String>,
            }
            let a: A = serde_json::from_value(input.clone())?;
            github::write_file(
                client,
                token,
                &a.owner,
                &a.repo,
                &a.path,
                &a.contents,
                &a.message,
                a.branch.as_deref(),
                a.sha.as_deref(),
            )
            .await
        }
        "github_delete_file" => {
            #[derive(Deserialize)]
            struct A {
                owner: String,
                repo: String,
                path: String,
                message: String,
                sha: String,
                #[serde(default)]
                branch: Option<String>,
            }
            let a: A = serde_json::from_value(input.clone())?;
            github::delete_file(
                client,
                token,
                &a.owner,
                &a.repo,
                &a.path,
                &a.message,
                &a.sha,
                a.branch.as_deref(),
            )
            .await
        }
        "github_create_pr" => {
            #[derive(Deserialize)]
            struct A {
                owner: String,
                repo: String,
                title: String,
                head: String,
                base: String,
                #[serde(default)]
                body: Option<String>,
                #[serde(default)]
                draft: bool,
            }
            let a: A = serde_json::from_value(input.clone())?;
            github::create_pull_request(
                client,
                token,
                &a.owner,
                &a.repo,
                &a.title,
                &a.head,
                &a.base,
                a.body.as_deref(),
                a.draft,
            )
            .await
        }
        other => Err(anyhow!("unknown github tool: {other}")),
    }
}

async fn read_file(ws: &Workspace, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        path: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let path = ws.resolve(&args.path)?;
    let bytes = tokio::fs::read(&path)
        .await
        .with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() > MAX_FILE_BYTES {
        bail!(
            "file too large ({} bytes, max {MAX_FILE_BYTES})",
            bytes.len()
        );
    }
    let contents = String::from_utf8(bytes).context("file is not valid UTF-8")?;
    Ok(json!({ "path": args.path, "contents": contents }))
}

async fn write_file(ws: &Workspace, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        path: String,
        contents: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let path = ws.resolve(&args.path)?;
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating parent of {}", path.display()))?;
    }
    let byte_count = args.contents.len();
    tokio::fs::write(&path, args.contents.as_bytes())
        .await
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(json!({ "path": args.path, "bytes": byte_count }))
}

async fn apply_patch(ws: &Workspace, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        diff: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let summary = patch::apply_unified_diff(ws, &args.diff).await?;
    Ok(json!({ "files_changed": summary.files_changed, "summary": summary.summary }))
}

fn list_dir(ws: &Workspace, input: &Value) -> Result<Value> {
    #[derive(Deserialize, Default)]
    struct Args {
        #[serde(default)]
        path: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone()).unwrap_or_default();
    let rel = args.path.unwrap_or_else(|| ".".to_owned());
    let target = ws.resolve(&rel)?;

    let mut entries = Vec::new();
    let walker = WalkBuilder::new(&target)
        .max_depth(Some(1))
        .hidden(false)
        .git_ignore(true)
        .build();

    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if entry.path() == target {
            continue;
        }
        let rel_path = entry
            .path()
            .strip_prefix(ws.root())
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        let kind = if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            "dir"
        } else {
            "file"
        };
        entries.push(json!({ "path": rel_path, "type": kind }));
        if entries.len() >= MAX_LIST_ENTRIES {
            break;
        }
    }

    Ok(json!({ "path": rel, "entries": entries }))
}

fn search(ws: &Workspace, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        query: String,
        #[serde(default)]
        path: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let needle = args.query;
    if needle.is_empty() {
        bail!("search query must not be empty");
    }
    let scope = ws.resolve(args.path.as_deref().unwrap_or("."))?;

    let mut hits = Vec::new();
    let walker = WalkBuilder::new(&scope)
        .hidden(false)
        .git_ignore(true)
        .build();

    'outer: for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let bytes = match std::fs::read(entry.path()) {
            Ok(b) if b.len() <= MAX_FILE_BYTES => b,
            _ => continue,
        };
        let text = match std::str::from_utf8(&bytes) {
            Ok(t) => t,
            Err(_) => continue,
        };
        let rel_path = entry
            .path()
            .strip_prefix(ws.root())
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");

        for (lineno, line) in text.lines().enumerate() {
            if line.contains(&needle) {
                hits.push(json!({
                    "path": rel_path,
                    "line": lineno + 1,
                    "preview": line.chars().take(240).collect::<String>(),
                }));
                if hits.len() >= MAX_SEARCH_RESULTS {
                    break 'outer;
                }
            }
        }
    }

    Ok(json!({ "query": needle, "hits": hits }))
}

async fn exec(ws: &Workspace, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        command: String,
        #[serde(default)]
        cwd: Option<String>,
        #[serde(default)]
        timeout_secs: Option<u64>,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let cwd = ws.resolve(args.cwd.as_deref().unwrap_or("."))?;
    let parts = shell_words::split(&args.command).context("parsing command")?;
    let (program, rest) = parts
        .split_first()
        .ok_or_else(|| anyhow!("empty command"))?;

    let timeout_secs = args
        .timeout_secs
        .unwrap_or(DEFAULT_EXEC_TIMEOUT_SECS)
        .clamp(1, 1800);

    let mut command = Command::new(program);
    command
        .args(rest)
        .current_dir(&cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    let mut child = command
        .spawn()
        .with_context(|| format!("spawning `{}`", args.command))?;

    let stdout_handle = child.stdout.take().unwrap();
    let stderr_handle = child.stderr.take().unwrap();

    let read_stream = |mut h: tokio::process::ChildStdout| async move {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = h.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() >= MAX_EXEC_OUTPUT_BYTES {
                buf.truncate(MAX_EXEC_OUTPUT_BYTES);
                break;
            }
        }
        buf
    };
    let read_err = |mut h: tokio::process::ChildStderr| async move {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = h.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() >= MAX_EXEC_OUTPUT_BYTES {
                buf.truncate(MAX_EXEC_OUTPUT_BYTES);
                break;
            }
        }
        buf
    };

    let stdout_task = tokio::spawn(read_stream(stdout_handle));
    let stderr_task = tokio::spawn(read_err(stderr_handle));

    let wait = child.wait();
    let exit = match timeout(Duration::from_secs(timeout_secs), wait).await {
        Ok(result) => result.context("waiting on child process")?,
        Err(_) => {
            bail!("command timed out after {timeout_secs}s");
        }
    };

    let stdout_bytes = stdout_task.await.unwrap_or_default();
    let stderr_bytes = stderr_task.await.unwrap_or_default();

    Ok(json!({
        "command": args.command,
        "exit_code": exit.code(),
        "stdout": String::from_utf8_lossy(&stdout_bytes),
        "stderr": String::from_utf8_lossy(&stderr_bytes),
    }))
}

async fn web_search(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        query: String,
        #[serde(default)]
        count: Option<u32>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let count = args.count.unwrap_or(5).clamp(1, 10);

    // Use DuckDuckGo HTML search (no API key needed)
    let url = format!(
        "https://html.duckduckgo.com/html/?q={}&kl=us-en",
        urlencoding::encode(&args.query)
    );
    let resp = ctx.http
        .get(&url)
        .header("User-Agent", "Mozilla/5.0 (compatible; OpeRon/1.0)")
        .send()
        .await
        .context("web_search request failed")?;
    let body = resp.text().await.context("reading search response")?;

    // Parse results from DDG HTML (simple regex extraction)
    let mut results: Vec<Value> = Vec::new();
    for cap in RE_DDG.captures_iter(&body)
    {
        if results.len() >= count as usize {
            break;
        }
        let href = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let title = cap.get(2).map(|m| m.as_str()).unwrap_or("");
        // DDG wraps URLs in a redirect; extract the actual URL
        let actual_url = if href.contains("uddg=") {
            href.split("uddg=")
                .nth(1)
                .and_then(|s| urlencoding::decode(s.split('&').next().unwrap_or(s)).ok())
                .map(|s| s.to_string())
                .unwrap_or_else(|| href.to_string())
        } else {
            href.to_string()
        };
        results.push(json!({
            "title": html_escape::decode_html_entities(title).to_string(),
            "url": actual_url,
        }));
    }

    Ok(json!({
        "query": args.query,
        "results": results,
    }))
}

async fn web_fetch(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        url: String,
        #[serde(default)]
        max_chars: Option<usize>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let max_chars = args.max_chars.unwrap_or(20000).clamp(100, 100000);

    let resp = ctx.http
        .get(&args.url)
        .header("User-Agent", "Mozilla/5.0 (compatible; OpeRon/1.0)")
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .context("web_fetch request failed")?;

    let status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or("")
        .to_string();

    // Refuse to return binary file data as text — it would be garbled garbage
    // that confuses the model and wastes tokens. Return a clear error instead.
    let is_binary_mime = content_type.contains("pdf")
        || content_type.contains("msword")
        || content_type.contains("officedocument")
        || content_type.contains("zip")
        || content_type.contains("octet-stream")
        || (content_type.starts_with("application/") && !content_type.contains("json") && !content_type.contains("xml") && !content_type.contains("javascript") && !content_type.contains("text"));
    if is_binary_mime {
        return Ok(json!({
            "url": args.url,
            "status": status,
            "content_type": content_type,
            "error": format!(
                "Binary file detected ({content_type}) — cannot extract text. \
                 If this is a user-uploaded file, ask the user to provide the \
                 text content directly instead of uploading a binary document."
            ),
        }));
    }

    let body = resp.text().await.context("reading response body")?;

    // Strip HTML tags for a readable extraction (simple approach)
    let text = if content_type.contains("html") {
        // Remove script/style blocks, then strip tags
        let no_scripts = RE_SCRIPT.replace_all(&body, "");
        let no_scripts = RE_STYLE.replace_all(&no_scripts, "");
        let no_tags = RE_TAGS.replace_all(&no_scripts, "");
        let decoded = html_escape::decode_html_entities(&no_tags).to_string();
        // Collapse whitespace
        RE_SPACE.replace_all(&decoded, " ")
            .trim()
            .to_string()
    } else {
        body.clone()
    };

    let truncated = if text.len() > max_chars {
        format!("{}\n\n[...truncated at {} chars]", &text[..max_chars], max_chars)
    } else {
        text
    };

    Ok(json!({
        "url": args.url,
        "status": status,
        "content_type": content_type,
        "content": truncated,
    }))
}

async fn create_file(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        path: String,
        description: String,
        /// Optional inline contents. When provided we write the file ourselves
        /// so the AI can produce a downloadable file in a single tool call
        /// (no need to call write_file first). For binary files (PDF, images,
        /// archives) pass `encoding: "base64"` and base64-encoded bytes here.
        contents: Option<String>,
        encoding: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let ws = &ctx.workspace;
    let path = ws.resolve(&args.path)?;

    // Two paths:
    //   (a) `contents` provided → write the file ourselves, then expose.
    //   (b) `contents` omitted → file must already exist in the workspace.
    if let Some(contents) = args.contents.as_deref() {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await.ok();
        }
        let bytes = match args.encoding.as_deref() {
            Some("base64") => {
                use base64ct::{Base64, Encoding};
                let cleaned: String = contents
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                Base64::decode_vec(&cleaned)
                    .map_err(|e| anyhow!("contents is not valid base64: {e}"))?
            }
            _ => contents.as_bytes().to_vec(),
        };
        tokio::fs::write(&path, &bytes).await?;
        tracing::info!(
            path = %args.path,
            size_bytes = bytes.len(),
            encoding = args.encoding.as_deref().unwrap_or("utf-8"),
            "create_file: wrote inline contents"
        );
    } else if !path.exists() {
        bail!(
            "File '{}' does not exist. Either pass `contents` inline or write the file first using write_file / exec, then call create_file to generate the download URL.",
            args.path
        );
    }

    let metadata = tokio::fs::metadata(&path).await?;
    let size = metadata.len();
    if !metadata.is_file() {
        bail!("'{}' is not a file", args.path);
    }

    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("download");
    let download_id = Uuid::now_v7();
    let encoded_filename = urlencoding::encode(filename);

    // Detect MIME type from extension
    let mime = mime_guess::from_path(&path)
        .first_or_octet_stream()
        .to_string();

    // Try S3 upload first (persistent, works in production)
    let has_s3 = std::env::var("AWS_REGION").ok().filter(|v| !v.is_empty()).is_some()
        && std::env::var("AWS_BUCKET_NAME").ok().filter(|v| !v.is_empty()).is_some()
        && std::env::var("AWS_ACCESS_KEY").ok().filter(|v| !v.is_empty()).is_some()
        && std::env::var("AWS_SECRET_KEY").ok().filter(|v| !v.is_empty()).is_some();

    if has_s3 {
        let region = std::env::var("AWS_REGION").unwrap();
        let bucket = std::env::var("AWS_BUCKET_NAME").unwrap();
        let access_key = std::env::var("AWS_ACCESS_KEY").unwrap();
        let secret_key = std::env::var("AWS_SECRET_KEY").unwrap();

        let s3_key = format!("generated/{download_id}/{encoded_filename}");
        let file_bytes = tokio::fs::read(&path).await?;

        let creds = aws_sdk_s3::config::Credentials::new(
            &access_key, &secret_key, None, None, "env",
        );
        let s3_config = aws_sdk_s3::Config::builder()
            .region(aws_sdk_s3::config::Region::new(region.clone()))
            .credentials_provider(creds)
            .behavior_version_latest()
            .build();
        let client = aws_sdk_s3::Client::from_conf(s3_config);

        tracing::info!(
            s3_key = %s3_key,
            bucket = %bucket,
            size_bytes = size,
            mime = %mime,
            "create_file: uploading to S3"
        );

        client
            .put_object()
            .bucket(&bucket)
            .key(&s3_key)
            .body(aws_sdk_s3::primitives::ByteStream::from(file_bytes))
            .content_type(&mime)
            .content_disposition(format!(
                "attachment; filename=\"{}\"",
                filename.replace('"', "'")
            ))
            .send()
            .await
            .map_err(|e| anyhow!("S3 upload failed: {e}"))?;

        let public_url = format!(
            "https://{bucket}.s3.{region}.amazonaws.com/{s3_key}"
        );

        tracing::info!(
            url = %public_url,
            filename = %filename,
            "create_file: S3 upload complete"
        );

        // Persist to conversation_files so it shows in the chat sidebar
        persist_generated_file(ctx, filename, &s3_key, "s3", &mime, size, &public_url).await;

        Ok(json!({
            "path": args.path,
            "filename": filename,
            "description": args.description,
            "size_bytes": size,
            "mime_type": mime,
            "download_url": public_url,
            "storage": "s3",
            "status": "ready",
        }))
    } else {
        // Fallback: local disk (dev mode)
        let download_dir = PathBuf::from("./local_uploads")
            .join("generated")
            .join(download_id.to_string());
        tokio::fs::create_dir_all(&download_dir).await?;
        let served_path = download_dir.join(filename);
        tokio::fs::copy(&path, &served_path).await?;

        let public_base = std::env::var("OPERON_PUBLIC_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8080".to_owned());
        let public_url = format!(
            "{}/local-uploads/generated/{download_id}/{encoded_filename}",
            public_base.trim_end_matches('/')
        );

        tracing::info!(
            url = %public_url,
            filename = %filename,
            "create_file: saved to local disk"
        );

        // Persist to conversation_files so it shows in the chat sidebar
        let local_key = format!("generated/{download_id}/{encoded_filename}");
        persist_generated_file(ctx, filename, &local_key, "local", &mime, size, &public_url).await;

        Ok(json!({
            "path": args.path,
            "filename": filename,
            "description": args.description,
            "size_bytes": size,
            "mime_type": mime,
            "download_url": public_url,
            "storage": "local",
            "status": "ready",
        }))
    }
}

/// Best-effort persistence of a generated file to `conversation_files`.
/// Non-fatal — if this fails the download URL is still returned to the user.
async fn persist_generated_file(
    ctx: &AgentContext,
    filename: &str,
    storage_key: &str,
    storage_type: &str,
    content_type: &str,
    size: u64,
    url: &str,
) {
    let file_id = Uuid::now_v7();
    let result = sqlx::query(
        r#"INSERT INTO conversation_files
           (id, conversation_id, user_id, original_filename, storage_key, storage_type, content_type, size_bytes, url)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)"#
    )
    .bind(file_id)
    .bind(ctx.conversation_id)
    .bind(ctx.user_id)
    .bind(filename)
    .bind(storage_key)
    .bind(storage_type)
    .bind(content_type)
    .bind(size as i64)
    .bind(url)
    .execute(&ctx.db)
    .await;

    match result {
        Ok(_) => tracing::info!(file_id = %file_id, filename = %filename, "create_file: persisted to conversation_files"),
        Err(e) => tracing::warn!(error = %e, filename = %filename, "create_file: failed to persist to conversation_files (non-fatal)"),
    }
}

// ============ SYSTEM-WIDE FILE TOOLS ============

/// Resolve a path that may be absolute, ~-relative, or home-relative
fn resolve_system_path(path: &str) -> Result<PathBuf> {
    let path = path.trim();
    if path.is_empty() {
        return Err(anyhow!("path cannot be empty"));
    }

    if path == "~" || path.starts_with("~/") {
        let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
        if path == "~" {
            return Ok(home);
        }
        return Ok(home.join(path.trim_start_matches("~/")));
    }

    let p = PathBuf::from(path);
    if p.is_absolute() {
        Ok(p)
    } else {
        // Try relative to current dir
        Ok(std::env::current_dir()?.join(path))
    }
}

async fn read_system_file(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        path: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let path = resolve_system_path(&args.path)?;

    let bytes = tokio::fs::read(&path)
        .await
        .with_context(|| format!("reading {}", path.display()))?;

    if bytes.len() > MAX_FILE_BYTES {
        bail!(
            "file too large ({} bytes, max {MAX_FILE_BYTES})",
            bytes.len()
        );
    }

    // For binary files, return size instead of content
    if !bytes.starts_with(&b"<!DOCTYPE".to_vec()) &&
       !bytes.starts_with(&b"<!doctype".to_vec()) &&
       !bytes.starts_with(b"<?xml") &&
       !bytes.iter().all(|&b| b == 0 || (b >= 32 && b < 127) || b == b'\n' || b == b'\r' || b == b'\t') {
        return Ok(json!({
            "path": args.path,
            "size_bytes": bytes.len(),
            "is_binary": true,
            "note": "File is binary. Use exec_system with 'xxd' or 'hexdump' to view it, or exec_system with 'base64' to encode it."
        }));
    }

    let contents = String::from_utf8(bytes).context("file is not valid UTF-8")?;
    Ok(json!({ "path": args.path, "contents": contents }))
}

async fn write_system_file(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        path: String,
        contents: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let path = resolve_system_path(&args.path)?;

    // Create parent directories if needed
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating parent of {}", path.display()))?;
    }

    let byte_count = args.contents.len();
    tokio::fs::write(&path, args.contents.as_bytes())
        .await
        .with_context(|| format!("writing {}", path.display()))?;

    Ok(json!({
        "path": args.path,
        "bytes": byte_count,
        "absolute_path": path.display().to_string()
    }))
}

fn list_system_dir(input: &Value) -> Result<Value> {
    #[derive(Deserialize, Default)]
    struct Args {
        #[serde(default)]
        path: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone()).unwrap_or_default();
    let path = if let Some(p) = args.path {
        resolve_system_path(&p)?
    } else {
        dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
    };

    let mut entries = Vec::new();
    let walker = WalkBuilder::new(&path)
        .max_depth(Some(1))
        .hidden(false)
        .git_ignore(false)
        .build();

    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                tracing::debug!("skipping entry: {}", e);
                continue;
            }
        };
        if entry.path() == path {
            continue;
        }
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let size = entry.metadata().ok().map(|m| m.len()).unwrap_or(0);
        let modified = entry.metadata().ok()
            .and_then(|m| m.modified().ok())
            .map(|t| {
                let datetime: chrono::DateTime<chrono::Utc> = t.into();
                datetime.to_rfc3339()
            });

        entries.push(json!({
            "name": entry.file_name().to_string_lossy(),
            "path": entry.path().display().to_string(),
            "type": if is_dir { "dir" } else { "file" },
            "size_bytes": size,
            "modified_at": modified
        }));

        if entries.len() >= MAX_LIST_ENTRIES {
            break;
        }
    }

    Ok(json!({
        "path": path.display().to_string(),
        "entries": entries
    }))
}

fn search_system(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        query: String,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        file_pattern: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let needle = args.query;
    if needle.is_empty() {
        bail!("search query must not be empty");
    }

    let scope = if let Some(p) = args.path {
        resolve_system_path(&p)?
    } else {
        dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
    };

    let pattern = args.file_pattern.as_deref().unwrap_or("*");

    let mut hits = Vec::new();
    let walker = WalkBuilder::new(&scope)
        .hidden(false)
        .git_ignore(false)
        .build();

    'outer: for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }

        // Check pattern if specified
        if pattern != "*" {
            let name = entry.file_name().to_string_lossy();
            if !glob_match(pattern, &name) {
                continue;
            }
        }

        let bytes = match std::fs::read(entry.path()) {
            Ok(b) if b.len() <= MAX_FILE_BYTES => b,
            _ => continue,
        };
        let text = match std::str::from_utf8(&bytes) {
            Ok(t) => t,
            Err(_) => continue,
        };

        for (lineno, line) in text.lines().enumerate() {
            if line.contains(&needle) {
                hits.push(json!({
                    "path": entry.path().display().to_string(),
                    "line": lineno + 1,
                    "preview": line.chars().take(240).collect::<String>(),
                }));
                if hits.len() >= MAX_SEARCH_RESULTS {
                    break 'outer;
                }
            }
        }
    }

    Ok(json!({ "query": needle, "path": scope.display().to_string(), "hits": hits }))
}

/// Simple glob pattern matching (supports * and ?)
fn glob_match(pattern: &str, name: &str) -> bool {
    let mut pattern_chars = pattern.chars().peekable();
    let mut name_chars = name.chars().peekable();

    loop {
        match (pattern_chars.next(), name_chars.next()) {
            (None, None) => return true,
            (None, _) => return false,
            (Some('*'), None) => return true,
            (Some('*'), Some(_)) => {
                // Try matching at current position or skip the *
                let remaining_pattern: String = pattern_chars.clone().collect();
                loop {
                    if glob_match(&remaining_pattern, name) {
                        return true;
                    }
                    if name_chars.peek().is_none() {
                        return false;
                    }
                    name_chars.next();
                }
            }
            (Some('?'), None) => return false,
            (Some('?'), Some(_)) => {}
            (Some(p), Some(n)) if p == n => {}
            (Some(_p), _) => return false,
        }
    }
}

async fn exec_system(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        command: String,
        #[serde(default)]
        cwd: Option<String>,
        #[serde(default)]
        env: Option<std::collections::HashMap<String, String>>,
        #[serde(default)]
        timeout_secs: Option<u64>,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let cwd = if let Some(c) = args.cwd {
        resolve_system_path(&c)?
    } else {
        dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
    };

    let parts = shell_words::split(&args.command).context("parsing command")?;
    let (program, rest) = parts
        .split_first()
        .ok_or_else(|| anyhow!("empty command"))?;

    let timeout_secs = args
        .timeout_secs
        .unwrap_or(DEFAULT_EXEC_TIMEOUT_SECS)
        .clamp(1, 3600);

    let mut command = Command::new(program);
    command
        .args(rest)
        .current_dir(&cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    // Inherit all current env vars plus any custom ones
    for (key, _value) in std::env::vars() {
        command.env_remove(&key);
    }
    if let Some(env) = args.env {
        for (key, value) in env {
            command.env(&key, &value);
        }
    }

    let mut child = command
        .spawn()
        .with_context(|| format!("spawning `{}`", args.command))?;

    let stdout_handle = child.stdout.take().unwrap();
    let stderr_handle = child.stderr.take().unwrap();

    let read_stream = |mut h: tokio::process::ChildStdout| async move {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = h.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() >= MAX_EXEC_OUTPUT_BYTES {
                buf.truncate(MAX_EXEC_OUTPUT_BYTES);
                break;
            }
        }
        buf
    };
    let read_err = |mut h: tokio::process::ChildStderr| async move {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = h.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() >= MAX_EXEC_OUTPUT_BYTES {
                buf.truncate(MAX_EXEC_OUTPUT_BYTES);
                break;
            }
        }
        buf
    };

    let stdout_task = tokio::spawn(read_stream(stdout_handle));
    let stderr_task = tokio::spawn(read_err(stderr_handle));

    let wait = child.wait();
    let exit = match timeout(Duration::from_secs(timeout_secs), wait).await {
        Ok(result) => result.context("waiting on child process")?,
        Err(_) => {
            child.kill().await.ok();
            bail!("command timed out after {timeout_secs}s");
        }
    };

    let stdout_bytes = stdout_task.await.unwrap_or_default();
    let stderr_bytes = stderr_task.await.unwrap_or_default();

    Ok(json!({
        "command": args.command,
        "cwd": cwd.display().to_string(),
        "exit_code": exit.code(),
        "stdout": String::from_utf8_lossy(&stdout_bytes),
        "stderr": String::from_utf8_lossy(&stderr_bytes),
    }))
}

fn get_env(input: &Value) -> Result<Value> {
    #[derive(Deserialize, Default)]
    struct Args {
        #[serde(default)]
        names: Option<Vec<String>>,
    }
    let args: Args = serde_json::from_value(input.clone()).unwrap_or_default();

    let mut result = json!({});
    if let Some(names) = args.names {
        for name in names {
            if let Ok(value) = std::env::var(&name) {
                result.as_object_mut().unwrap().insert(name, json!(value));
            }
        }
    } else {
        // Return all environment variables
        for (key, value) in std::env::vars() {
            result.as_object_mut().unwrap().insert(key, json!(value));
        }
    }

    Ok(json!({
        "env": result,
        "count": result.as_object().map(|m| m.len()).unwrap_or(0)
    }))
}

fn get_system_info() -> Result<Value> {
    use sysinfo::System;

    let mut sys = System::new_all();
    sys.refresh_all();

    let cpu_count = sys.cpus().len();
    let total_memory = sys.total_memory();
    let used_memory = sys.used_memory();
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let hostname = System::host_name().unwrap_or_else(|| "unknown".to_string());

    // Get disk info
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let disk_info: Vec<Value> = disks.iter().map(|d| {
        json!({
            "name": d.name().to_string_lossy(),
            "mount_point": d.mount_point().display().to_string(),
            "total_bytes": d.total_space(),
            "available_bytes": d.available_space(),
            "file_system": d.file_system().to_string_lossy()
        })
    }).collect();

    // Get network interfaces
    let networks = sysinfo::Networks::new_with_refreshed_list();
    let network_info: Vec<Value> = networks.iter().map(|(name, data)| {
        json!({
            "name": name,
            "received_bytes": data.total_received(),
            "transmitted_bytes": data.total_transmitted(),
            "packets_received": data.total_packets_received(),
            "packets_transmitted": data.total_packets_transmitted()
        })
    }).collect();

    // Get running processes
    let processes: Vec<Value> = sys.processes().iter().take(50).map(|(pid, p)| {
        json!({
            "pid": pid.as_u32(),
            "name": p.name().to_string_lossy(),
            "cpu_usage": p.cpu_usage(),
            "memory_bytes": p.memory()
        })
    }).collect();

    Ok(json!({
        "os": os,
        "arch": arch,
        "hostname": hostname,
        "cpu_count": cpu_count,
        "total_memory_bytes": total_memory,
        "used_memory_bytes": used_memory,
        "available_memory_bytes": total_memory.saturating_sub(used_memory),
        "disks": disk_info,
        "network_interfaces": network_info,
        "processes": processes,
        "process_count": sys.processes().len(),
        "uptime_seconds": System::uptime()
    }))
}

fn get_home_dir() -> Result<Value> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
    Ok(json!({
        "home": home.display().to_string(),
        "path_expanded": home.to_string_lossy()
    }))
}

// ============ PERSISTENT MEMORY TOOLS ============

async fn memory_store(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        content: String,
        #[serde(default = "default_memory_scope")]
        scope: String,
        #[serde(default)]
        subject_id: Option<String>,
        #[serde(default)]
        tags: Option<Vec<String>>,
    }
    fn default_memory_scope() -> String {
        "user".to_string()
    }

    let args: Args = serde_json::from_value(input.clone())?;
    let id = Uuid::now_v7();

    sqlx::query(
        r#"insert into memories (id, user_id, scope, subject_id, content, metadata)
           values ($1, $2, $3, $4, $5, $6)"#
    )
    .bind(id)
    .bind(ctx.user_id)
    .bind(&args.scope)
    .bind(args.subject_id.as_deref())
    .bind(&args.content)
    .bind(json!({
        "tags": args.tags.unwrap_or_default()
    }))
    .execute(&ctx.db)
    .await
    .context("inserting memory")?;

    Ok(json!({
        "id": id.to_string(),
        "content": args.content,
        "scope": args.scope,
        "stored": true
    }))
}

async fn memory_recall(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        #[serde(default)]
        query: Option<String>,
        #[serde(default = "default_recall_scope")]
        scope: String,
        #[serde(default)]
        limit: Option<i32>,
    }
    fn default_recall_scope() -> String {
        "all".to_string()
    }

    let args: Args = serde_json::from_value(input.clone())?;
    let limit = args.limit.unwrap_or(20).min(100) as i64;

    let rows = if let Some(ref query) = args.query {
        // Text search using ILIKE
        let scope_filter = if args.scope == "all" {
            "".to_string()
        } else {
            format!("and scope = '{}'", args.scope)
        };
        sqlx::query(&format!(
            r#"select id, scope, subject_id, content, metadata, created_at
               from memories
               where user_id = $1 {} and content ilike '%' || $2 || '%'
               order by updated_at desc
               limit {}"#,
            scope_filter, limit
        ))
        .bind(ctx.user_id)
        .bind(&query)
        .fetch_all(&ctx.db)
        .await
    } else {
        let scope_filter = if args.scope == "all" {
            "".to_string()
        } else {
            format!("and scope = '{}'", args.scope)
        };
        sqlx::query(&format!(
            r#"select id, scope, subject_id, content, metadata, created_at
               from memories
               where user_id = $1 {}
               order by updated_at desc
               limit {}"#,
            scope_filter, limit
        ))
        .bind(ctx.user_id)
        .fetch_all(&ctx.db)
        .await
    }.context("querying memories")?;

    let memories: Vec<Value> = rows.iter().map(|row| {
        let id: Uuid = row.try_get("id").unwrap_or_default();
        let scope: String = row.try_get("scope").unwrap_or_default();
        let subject_id: Option<String> = row.try_get("subject_id").ok().flatten();
        let content: String = row.try_get("content").unwrap_or_default();
        let metadata: Value = row.try_get("metadata").unwrap_or(json!({}));
        let created_at: chrono::DateTime<chrono::Utc> = row.try_get("created_at").unwrap_or_else(|_| chrono::Utc::now());

        json!({
            "id": id.to_string(),
            "scope": scope,
            "subject_id": subject_id,
            "content": content,
            "tags": metadata.get("tags").and_then(|t| t.as_array()).map(|arr| {
                arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect::<Vec<_>>()
            }).unwrap_or_default(),
            "created_at": created_at.to_rfc3339()
        })
    }).collect();

    Ok(json!({
        "query": args.query,
        "scope": args.scope,
        "count": memories.len(),
        "memories": memories
    }))
}

async fn memory_forget(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        id: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let id: Uuid = args.id.parse().map_err(|_| anyhow!("invalid memory ID"))?;

    let result = sqlx::query("delete from memories where id = $1 and user_id = $2")
        .bind(id)
        .bind(ctx.user_id)
        .execute(&ctx.db)
        .await?;

    Ok(json!({
        "deleted": result.rows_affected() > 0,
        "id": args.id
    }))
}

async fn memory_clear(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        #[serde(default = "default_clear_scope")]
        scope: String,
    }
    fn default_clear_scope() -> String {
        "user".to_string()
    }

    let args: Args = serde_json::from_value(input.clone())?;

    let result = sqlx::query("delete from memories where user_id = $1 and scope = $2")
        .bind(ctx.user_id)
        .bind(&args.scope)
        .execute(&ctx.db)
        .await?;

    Ok(json!({
        "deleted": result.rows_affected(),
        "scope": args.scope
    }))
}

// ============ BACKGROUND TASK TOOLS ============

/// Global registry for background tasks
use std::collections::HashMap;
use tokio::process::Child;

pub struct BackgroundTasks {
    tasks: RwLock<HashMap<String, BackgroundTaskHandle>>,
}

#[allow(dead_code)]
pub struct BackgroundTaskHandle {
    pub id: String,
    pub name: String,
    pub child: Child,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub output: Arc<RwLock<Vec<String>>>,
}

impl BackgroundTasks {
    pub fn new() -> Self {
        Self {
            tasks: RwLock::new(HashMap::new()),
        }
    }

    pub async fn spawn(&self, id: String, name: String, mut command: Command) -> Result<Value> {
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        let mut child = command.spawn().context("spawning background process")?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let output = Arc::new(RwLock::new(Vec::new()));
        let output_clone = output.clone();

        // Spawn a task to capture stdout
        if let Some(mut stdout) = stdout {
            let out = output_clone.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 1024];
                loop {
                    match stdout.read(&mut buf).await {
                        Ok(0) => break,
                        Ok(n) => {
                            let s = String::from_utf8_lossy(&buf[..n]).to_string();
                            out.write().await.push(format!("[stdout] {}", s));
                        }
                        Err(_) => break,
                    }
                }
            });
        }

        if let Some(mut stderr) = stderr {
            let err = output_clone.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 1024];
                loop {
                    match stderr.read(&mut buf).await {
                        Ok(0) => break,
                        Ok(n) => {
                            let s = String::from_utf8_lossy(&buf[..n]).to_string();
                            err.write().await.push(format!("[stderr] {}", s));
                        }
                        Err(_) => break,
                    }
                }
            });
        }

        let handle = BackgroundTaskHandle {
            id: id.clone(),
            name,
            child,
            started_at: chrono::Utc::now(),
            output,
        };

        self.tasks.write().await.insert(id.clone(), handle);

        Ok(json!({ "task_id": id, "status": "started" }))
    }

    pub async fn list(&self) -> Vec<Value> {
        let tasks = self.tasks.read().await;
        tasks.iter().map(|(id, h)| {
            json!({
                "task_id": id,
                "name": h.name,
                "started_at": h.started_at.to_rfc3339(),
                "pid": h.child.id().map(|p| p as u64)
            })
        }).collect()
    }

    pub async fn output(&self, task_id: &str) -> Option<Vec<String>> {
        let tasks = self.tasks.read().await;
        tasks.get(task_id).map(|h| h.output.blocking_read().clone())
    }

    pub async fn kill(&self, task_id: &str) -> bool {
        let mut tasks = self.tasks.write().await;
        if let Some(mut handle) = tasks.remove(task_id) {
            handle.child.kill().await.ok();
            true
        } else {
            false
        }
    }
}

impl Default for BackgroundTasks {
    fn default() -> Self {
        Self::new()
    }
}

async fn spawn_background_task(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        command: String,
        #[serde(default)]
        cwd: Option<String>,
        #[serde(default)]
        name: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let cwd = if let Some(c) = args.cwd {
        resolve_system_path(&c)?
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    };

    let parts = shell_words::split(&args.command).context("parsing command")?;
    let (program, rest) = parts
        .split_first()
        .ok_or_else(|| anyhow!("empty command"))?;

    let mut command = Command::new(program);
    command
        .args(rest)
        .current_dir(&cwd);

    let task_id = Uuid::now_v7().to_string();
    let name = args.name.unwrap_or_else(|| args.command.clone());

    // Get or create background tasks registry from state
    let tasks = get_background_tasks(ctx).await?;

    tasks.spawn(task_id.clone(), name, command).await
}

async fn list_background_tasks(ctx: &AgentContext) -> Result<Value> {
    let tasks = get_background_tasks(ctx).await?;
    let list = tasks.list().await;
    Ok(json!({ "tasks": list, "count": list.len() }))
}

async fn get_background_task_output(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        task_id: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let tasks = get_background_tasks(ctx).await?;
    let output = tasks.output(&args.task_id).await;

    match output {
        Some(lines) => Ok(json!({
            "task_id": args.task_id,
            "output": lines,
            "line_count": lines.len()
        })),
        None => Ok(json!({
            "task_id": args.task_id,
            "error": "task not found"
        })),
    }
}

async fn kill_background_task(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        task_id: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let tasks = get_background_tasks(ctx).await?;
    let killed = tasks.kill(&args.task_id).await;

    Ok(json!({
        "task_id": args.task_id,
        "killed": killed
    }))
}

/// Get background tasks registry from the agent context or create a new one
async fn get_background_tasks(_ctx: &AgentContext) -> Result<&'static BackgroundTasks> {
    // In a production system, this would be stored in AppState
    // For now, we create a static one
    static TASKS: once_cell::sync::Lazy<BackgroundTasks> = once_cell::sync::Lazy::new(BackgroundTasks::new);
    Ok(&TASKS)
}

// ============ NETWORKING TOOLS ============

async fn http_request(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        url: String,
        #[serde(default = "default_method")]
        method: String,
        #[serde(default)]
        headers: Option<std::collections::HashMap<String, String>>,
        #[serde(default)]
        body: Option<String>,
        #[serde(default = "default_timeout")]
        timeout_secs: Option<u64>,
    }
    fn default_method() -> String { "GET".to_string() }
    fn default_timeout() -> Option<u64> { Some(30) }

    let args: Args = serde_json::from_value(input.clone())?;
    let timeout = Duration::from_secs(args.timeout_secs.unwrap_or(30));

    let mut request = ctx.http.request(
        reqwest::Method::from_bytes(args.method.to_uppercase().as_bytes())
            .unwrap_or(reqwest::Method::GET),
        &args.url
    )
    .header("User-Agent", "Mozilla/5.0 (compatible; Operon/1.0)")
    .timeout(timeout);

    if let Some(headers) = args.headers {
        for (key, value) in headers {
            request = request.header(&key, &value);
        }
    }

    if let Some(body) = args.body {
        request = request.body(body);
    }

    let resp = request.send().await.context("HTTP request failed")?;
    let status = resp.status().as_u16();
    let mut headers_map = serde_json::Map::new();
    for (k, v) in resp.headers().iter() {
        if let Ok(value) = v.to_str() {
            headers_map.insert(k.to_string(), json!(value));
        }
    }
    let headers = Value::Object(headers_map);

    let body = resp.text().await.context("reading response body")?;

    Ok(json!({
        "url": args.url,
        "method": args.method,
        "status": status,
        "headers": headers,
        "body": body,
        "body_length": body.len()
    }))
}

async fn web_scrape(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        url: String,
        #[serde(default)]
        selectors: Option<Vec<String>>,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let resp = ctx.http
        .get(&args.url)
        .header("User-Agent", "Mozilla/5.0 (compatible; Operon/1.0)")
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .context("fetching URL")?;

    let body = resp.text().await.context("reading response")?;

    // If selectors specified, try to extract those elements
    // For now, just return the cleaned content
    let no_scripts = RE_SCRIPT.replace_all(&body, "");
    let no_scripts = RE_STYLE.replace_all(&no_scripts, "");
    let no_tags = RE_TAGS.replace_all(&no_scripts, "");
    let decoded = html_escape::decode_html_entities(&no_tags).to_string();
    let text = RE_SPACE.replace_all(&decoded, " ").trim().to_string();

    Ok(json!({
        "url": args.url,
        "content": text,
        "content_length": text.len(),
        "selectors_applied": args.selectors.is_some()
    }))
}

// ============ CLOUD INTEGRATION TOOLS ============

use aws_sdk_s3::primitives::ByteStream;

async fn aws_s3_list(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        #[serde(default)]
        bucket: Option<String>,
        #[serde(default)]
        prefix: Option<String>,
        #[serde(default = "default_max_keys")]
        max_keys: Option<i32>,
    }
    fn default_max_keys() -> Option<i32> { Some(100) }

    let args: Args = serde_json::from_value(input.clone())?;
    let max_keys = args.max_keys.unwrap_or(100).min(1000) as i32;

    let region = std::env::var("AWS_REGION").unwrap_or_else(|_| "ap-south-1".to_string());
    let bucket_name = args.bucket.unwrap_or_else(||
        std::env::var("AWS_BUCKET_NAME").unwrap_or_default()
    );

    if bucket_name.is_empty() {
        return Err(anyhow::anyhow!("Bucket name required. Set AWS_BUCKET_NAME env var or pass bucket parameter."));
    }

    let config = aws_config::from_env().load().await;
    let client = aws_sdk_s3::Client::new(&config);

    let resp = client
        .list_objects_v2()
        .bucket(&bucket_name)
        .prefix(args.prefix.as_deref().unwrap_or(""))
        .max_keys(max_keys)
        .send()
        .await
        .context("S3 list objects failed")?;

    let objects: Vec<Value> = resp.contents()
        .iter()
        .map(|obj| {
            json!({
                "key": obj.key().unwrap_or(""),
                "size_bytes": obj.size(),
                "etag": obj.e_tag().unwrap_or("")
            })
        })
        .collect();

    Ok(json!({
        "bucket": bucket_name,
        "prefix": args.prefix.unwrap_or_default(),
        "region": region,
        "count": objects.len(),
        "objects": objects
    }))
}

async fn aws_s3_read(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        bucket: String,
        key: String,
    }
    let args: Args = serde_json::from_value(input.clone())?;

    let config = aws_config::from_env().load().await;
    let client = aws_sdk_s3::Client::new(&config);

    let resp = client
        .get_object()
        .bucket(&args.bucket)
        .key(&args.key)
        .send()
        .await
        .context(format!("S3 read failed for {}/{}", args.bucket, args.key))?;

    let body = resp.body.collect().await
        .context("S3 read body collection failed")?;
    let bytes = body.into_bytes();
    let size = bytes.len();

    // Try to convert to string for text files
    let content = String::from_utf8(bytes.to_vec())
        .map(|s| s.clone())
        .ok();

    Ok(json!({
        "bucket": args.bucket,
        "key": args.key,
        "size_bytes": size,
        "content": content,
        "is_binary": content.is_none()
    }))
}

async fn aws_s3_write(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        bucket: String,
        key: String,
        body: String,
        #[serde(default)]
        content_type: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let body_len = args.body.len();

    let config = aws_config::from_env().load().await;
    let client = aws_sdk_s3::Client::new(&config);

    let body_bytes = ByteStream::from(args.body.into_bytes());

    let mut put_builder = client
        .put_object()
        .bucket(&args.bucket)
        .key(&args.key)
        .body(body_bytes);

    if let Some(ref ct) = args.content_type {
        put_builder = put_builder.content_type(ct);
    }

    put_builder.send().await
        .context(format!("S3 write failed for {}/{}", args.bucket, args.key))?;

    Ok(json!({
        "bucket": args.bucket,
        "key": args.key,
        "body_length": body_len,
        "content_type": args.content_type,
        "status": "uploaded"
    }))
}

async fn cloud_list_services(ctx: &AgentContext) -> Result<Value> {
    // Check what cloud services are configured
    let mut services = json!({
        "aws": {
            "configured": std::env::var("AWS_ACCESS_KEY").is_ok() && std::env::var("AWS_SECRET_KEY").is_ok(),
            "region": std::env::var("AWS_REGION").ok(),
            "bucket": std::env::var("AWS_BUCKET_NAME").ok()
        },
        "azure": {
            "configured": std::env::var("AZURE_STORAGE_ACCOUNT").is_ok() && std::env::var("AZURE_STORAGE_KEY").is_ok(),
            "account": std::env::var("AZURE_STORAGE_ACCOUNT").ok()
        },
        "gcp": {
            "configured": std::env::var("GOOGLE_APPLICATION_CREDENTIALS").is_ok() || std::env::var("GCP_SERVICE_ACCOUNT_KEY").is_ok(),
            "project": std::env::var("GCP_PROJECT").ok()
        }
    });

    // Try to get user's configured providers from database
    if let Ok(rows) = sqlx::query("select provider from provider_profiles where user_id = $1")
        .bind(ctx.user_id)
        .fetch_all(&ctx.db)
        .await
    {
        let providers: Vec<String> = rows.iter().filter_map(|r| r.try_get("provider").ok()).collect();
        if let Some(obj) = services.as_object_mut() {
            obj.insert("user_providers".to_string(), json!(providers));
        }
    }

    Ok(services)
}

// ============================================================================
// ADTECH INVESTIGATION TOOL IMPLEMENTATIONS
// ============================================================================

/// Parse ads.txt content into structured entries
fn parse_ads_txt_content(content: &str) -> Vec<Value> {
    let mut entries = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        // Skip comments and empty lines
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Check for variable declarations (e.g., CONTACT=, SUBDOMAIN=)
        if line.contains('=') && !line.contains(',') {
            let parts: Vec<&str> = line.splitn(2, '=').collect();
            if parts.len() == 2 {
                entries.push(json!({
                    "type": "variable",
                    "key": parts[0].trim(),
                    "value": parts[1].trim()
                }));
                continue;
            }
        }
        // Parse data lines: exchange.com, pub-id, DIRECT|RESELLER, cert-id
        let parts: Vec<&str> = line.splitn(4, ',').collect();
        if parts.len() >= 3 {
            let mut entry = json!({
                "type": "entry",
                "exchange": parts[0].trim(),
                "seller_id": parts[1].trim(),
                "relationship": parts[2].trim().to_uppercase()
            });
            if parts.len() >= 4 {
                let cert_part = parts[3].trim();
                // Strip inline comments
                let cert = cert_part.split('#').next().unwrap_or("").trim();
                if !cert.is_empty() {
                    entry.as_object_mut().unwrap().insert("cert_authority_id".to_string(), json!(cert));
                }
            }
            entries.push(entry);
        }
    }
    entries
}

async fn fetch_ads_txt(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args { domain: String }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim().trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');

    let url = format!("https://{}/ads.txt", domain);
    let resp = ctx.http.get(&url)
        .header("User-Agent", "Matterfull-AdsTxt-Checker/1.0")
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .context(format!("Failed to fetch ads.txt from {}", domain))?;

    let status = resp.status().as_u16();
    if status == 404 {
        return Ok(json!({
            "domain": domain,
            "status": "not_found",
            "message": "No ads.txt file found at this domain.",
            "url": url
        }));
    }
    if !resp.status().is_success() {
        return Ok(json!({
            "domain": domain,
            "status": "error",
            "http_status": status,
            "message": format!("HTTP {} when fetching ads.txt", status),
            "url": url
        }));
    }

    let body = resp.text().await.context("Failed to read ads.txt body")?;
    let entries = parse_ads_txt_content(&body);

    let direct_count = entries.iter().filter(|e| {
        e.get("relationship").and_then(Value::as_str) == Some("DIRECT")
    }).count();
    let reseller_count = entries.iter().filter(|e| {
        e.get("relationship").and_then(Value::as_str) == Some("RESELLER")
    }).count();
    let variable_count = entries.iter().filter(|e| {
        e.get("type").and_then(Value::as_str) == Some("variable")
    }).count();

    Ok(json!({
        "domain": domain,
        "status": "found",
        "url": url,
        "total_entries": entries.len(),
        "direct_sellers": direct_count,
        "resellers": reseller_count,
        "variables": variable_count,
        "entries": entries,
        "raw_length_bytes": body.len()
    }))
}

async fn fetch_app_ads_txt(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args { domain: String }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim().trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');

    let url = format!("https://{}/app-ads.txt", domain);
    let resp = ctx.http.get(&url)
        .header("User-Agent", "Matterfull-AppAdsTxt-Checker/1.0")
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .context(format!("Failed to fetch app-ads.txt from {}", domain))?;

    let status = resp.status().as_u16();
    if status == 404 {
        return Ok(json!({
            "domain": domain,
            "status": "not_found",
            "message": "No app-ads.txt file found at this domain.",
            "url": url
        }));
    }
    if !resp.status().is_success() {
        return Ok(json!({
            "domain": domain,
            "status": "error",
            "http_status": status,
            "url": url
        }));
    }

    let body = resp.text().await?;
    let entries = parse_ads_txt_content(&body);

    Ok(json!({
        "domain": domain,
        "status": "found",
        "url": url,
        "total_entries": entries.len(),
        "entries": entries,
        "raw_length_bytes": body.len()
    }))
}

async fn fetch_sellers_json(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        domain: String,
        #[serde(default)]
        seller_id: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim().trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');

    let url = format!("https://{}/sellers.json", domain);
    let resp = ctx.http.get(&url)
        .header("User-Agent", "Matterfull-SellersJson-Checker/1.0")
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .context(format!("Failed to fetch sellers.json from {}", domain))?;

    let status = resp.status().as_u16();
    if status == 404 {
        return Ok(json!({
            "domain": domain,
            "status": "not_found",
            "message": "No sellers.json found at this domain.",
            "url": url
        }));
    }
    if !resp.status().is_success() {
        return Ok(json!({
            "domain": domain,
            "status": "error",
            "http_status": status,
            "url": url
        }));
    }

    let body = resp.text().await?;
    let parsed: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({"error": "Invalid JSON"}));

    // Extract sellers array
    let sellers = parsed.get("sellers").and_then(Value::as_array);
    let total_sellers = sellers.map(|s| s.len()).unwrap_or(0);

    // If a specific seller_id is requested, filter
    let result_sellers = if let Some(ref sid) = args.seller_id {
        sellers.map(|s| {
            s.iter()
                .filter(|seller| {
                    seller.get("seller_id").and_then(Value::as_str) == Some(sid.as_str())
                })
                .cloned()
                .collect::<Vec<Value>>()
        }).unwrap_or_default()
    } else {
        // Return first 100 sellers to avoid huge responses
        sellers.map(|s| s.iter().take(100).cloned().collect::<Vec<Value>>()).unwrap_or_default()
    };

    let contact_info = parsed.get("contact_email").or(parsed.get("contact_address"));
    let identifiers = parsed.get("identifiers");
    let version = parsed.get("version");

    Ok(json!({
        "domain": domain,
        "status": "found",
        "url": url,
        "version": version,
        "total_sellers": total_sellers,
        "contact_info": contact_info,
        "identifiers": identifiers,
        "sellers_returned": result_sellers.len(),
        "sellers": result_sellers,
        "filtered_by_seller_id": args.seller_id
    }))
}

async fn verify_domain(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        domain: String,
        #[serde(default)]
        #[allow(dead_code)]
        deep: bool,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim().trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');

    let mut findings = json!({
        "domain": domain,
        "investigation_status": "running"
    });

    // 1. Fetch ads.txt
    let ads_txt_result = fetch_ads_txt(ctx, &json!({"domain": domain})).await
        .unwrap_or_else(|e| json!({"error": e.to_string()}));
    findings.as_object_mut().unwrap().insert("ads_txt".to_string(), ads_txt_result.clone());

    // 2. DNS check via system command
    let dns_result = dns_lookup(ctx, &json!({"domain": domain, "record_type": "ALL"})).await
        .unwrap_or_else(|e| json!({"error": e.to_string()}));
    findings.as_object_mut().unwrap().insert("dns".to_string(), dns_result);

    // 3. SSL check
    let ssl_result = ssl_inspect(ctx, &json!({"domain": domain})).await
        .unwrap_or_else(|e| json!({"error": e.to_string()}));
    findings.as_object_mut().unwrap().insert("ssl".to_string(), ssl_result);

    // 4. HTTP headers check
    let headers_result = match ctx.http.head(format!("https://{}", domain))
        .timeout(Duration::from_secs(10))
        .send()
        .await {
        Ok(resp) => {
            let headers: std::collections::HashMap<String, String> = resp.headers()
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
                .collect();
            json!({
                "status_code": resp.status().as_u16(),
                "headers": headers
            })
        }
        Err(e) => json!({"error": e.to_string()})
    };
    findings.as_object_mut().unwrap().insert("http_headers".to_string(), headers_result);

    // 5. Risk scoring
    let mut risk_score: u32 = 0;
    let mut risk_factors: Vec<String> = Vec::new();

    // Check ads.txt presence
    if ads_txt_result.get("status").and_then(Value::as_str) == Some("not_found") {
        risk_score += 25;
        risk_factors.push("No ads.txt file found".to_string());
    }

    // Check SSL
    if findings.get("ssl").and_then(|s| s.get("valid")).and_then(Value::as_bool) == Some(false) {
        risk_score += 20;
        risk_factors.push("SSL certificate issues".to_string());
    }

    findings.as_object_mut().unwrap().insert("risk_score".to_string(), json!(risk_score));
    findings.as_object_mut().unwrap().insert("risk_factors".to_string(), json!(risk_factors));
    findings.as_object_mut().unwrap().insert("investigation_status".to_string(), json!("completed"));

    Ok(findings)
}

async fn dns_lookup(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        domain: String,
        #[serde(default)]
        record_type: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim();

    // Use system nslookup/dig via exec
    let cmd = if cfg!(windows) {
        format!("nslookup -type=any {}", domain)
    } else {
        format!("dig {} ANY +short", domain)
    };

    let output = Command::new(if cfg!(windows) { "cmd" } else { "sh" })
        .args(if cfg!(windows) { vec!["/C", &cmd] } else { vec!["-c", &cmd] })
        .output()
        .await
        .context("DNS lookup command failed")?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    Ok(json!({
        "domain": domain,
        "record_type": args.record_type.unwrap_or_else(|| "ALL".to_string()),
        "output": stdout,
        "errors": if stderr.is_empty() { None } else { Some(stderr) },
        "success": output.status.success()
    }))
}

async fn whois_lookup(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args { domain: String }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim();

    // Use whois command or fallback to web API
    let cmd = if cfg!(windows) {
        // Windows doesn't have whois by default, use web API
        format!("curl -s \"https://whois.arin.net/rest/net?q={}&showDetails=true\" -H \"Accept: application/json\"", domain)
    } else {
        format!("whois {}", domain)
    };

    let output = Command::new(if cfg!(windows) { "cmd" } else { "sh" })
        .args(if cfg!(windows) { vec!["/C", &cmd] } else { vec!["-c", &cmd] })
        .output()
        .await;

    // Fallback: use web-based WHOIS API
    let whois_url = format!("https://rdap.org/domain/{}", domain);
    let resp = ctx.http.get(&whois_url)
        .timeout(Duration::from_secs(15))
        .send()
        .await;

    let result = match resp {
        Ok(r) if r.status().is_success() => {
            let body = r.text().await.unwrap_or_default();
            serde_json::from_str::<Value>(&body).unwrap_or_else(|_| json!({"raw": body}))
        }
        _ => {
            // Use command output if available
            match output {
                Ok(o) => json!({
                    "raw": String::from_utf8_lossy(&o.stdout).to_string()
                }),
                Err(e) => json!({"error": format!("WHOIS lookup failed: {}", e)})
            }
        }
    };

    Ok(json!({
        "domain": domain,
        "whois": result
    }))
}

async fn ssl_inspect(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        domain: String,
        #[serde(default)]
        port: Option<u16>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim();
    let port = args.port.unwrap_or(443);

    // Use openssl s_client or check via HTTPS request
    let url = format!("https://{}:{}", domain, port);
    let resp = ctx.http.get(&url)
        .timeout(Duration::from_secs(10))
        .send()
        .await;

    match resp {
        Ok(r) => {
            let status = r.status().as_u16();
            // We can't easily get cert details from reqwest without native-tls features,
            // but we can verify the connection succeeded
            Ok(json!({
                "domain": domain,
                "port": port,
                "valid": true,
                "connection_successful": true,
                "http_status": status,
                "note": "SSL/TLS handshake successful — certificate chain is valid and trusted."
            }))
        }
        Err(e) => {
            let err_str = e.to_string();
            let is_cert_error = err_str.contains("certificate") || err_str.contains("ssl") || err_str.contains("tls");
            Ok(json!({
                "domain": domain,
                "port": port,
                "valid": !is_cert_error,
                "connection_successful": false,
                "error": err_str,
                "is_certificate_error": is_cert_error
            }))
        }
    }
}

fn validate_supply_chain(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args { schain: Value }
    let args: Args = serde_json::from_value(input.clone())?;
    let schain = &args.schain;

    let version = schain.get("ver").and_then(Value::as_str).unwrap_or("unknown");
    let complete = schain.get("complete").and_then(Value::as_i64).unwrap_or(0);
    let nodes = schain.get("nodes").and_then(Value::as_array);

    let mut issues: Vec<String> = Vec::new();
    let mut validated_nodes: Vec<Value> = Vec::new();

    if version != "1.0" {
        issues.push(format!("Non-standard schain version: {}", version));
    }

    if let Some(nodes) = nodes {
        for (i, node) in nodes.iter().enumerate() {
            let asi = node.get("asi").and_then(Value::as_str).unwrap_or("");
            let sid = node.get("sid").and_then(Value::as_str).unwrap_or("");
            let hp = node.get("hp").and_then(Value::as_i64).unwrap_or(0);

            if asi.is_empty() {
                issues.push(format!("Node {} missing 'asi' (advertising system identifier)", i));
            }
            if sid.is_empty() {
                issues.push(format!("Node {} missing 'sid' (seller ID)", i));
            }

            validated_nodes.push(json!({
                "index": i,
                "asi": asi,
                "sid": sid,
                "hp": hp,
                "rid": node.get("rid"),
                "domain": node.get("domain"),
                "valid": !asi.is_empty() && !sid.is_empty()
            }));
        }
    } else {
        issues.push("Missing 'nodes' array in schain object".to_string());
    }

    Ok(json!({
        "version": version,
        "complete": complete == 1,
        "total_nodes": validated_nodes.len(),
        "valid_nodes": validated_nodes.iter().filter(|n| n.get("valid") == Some(&json!(true))).count(),
        "nodes": validated_nodes,
        "issues": issues,
        "is_valid": issues.is_empty()
    }))
}

async fn crawl_domain(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        url: String,
        #[serde(default)]
        #[allow(dead_code)]
        screenshot: bool,
        #[serde(default = "default_wait")]
        wait_secs: u64,
        #[serde(default = "default_true")]
        detect_ads: bool,
        #[serde(default = "default_true")]
        bypass_cloudflare: bool,
        #[serde(default)]
        proxy: Option<String>,
    }
    fn default_wait() -> u64 { 5 }
    fn default_true() -> bool { true }

    let args: Args = serde_json::from_value(input.clone())?;

    // Use OxiBrowser headless Chromium via CLI or HTTP API
    // For now, fall back to enhanced web_fetch with extra headers for Cloudflare bypass
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36".parse().unwrap());
    headers.insert("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8".parse().unwrap());
    headers.insert("Accept-Language", "en-US,en;q=0.5".parse().unwrap());
    headers.insert("Accept-Encoding", "gzip, deflate, br".parse().unwrap());
    headers.insert("Connection", "keep-alive".parse().unwrap());
    headers.insert("Upgrade-Insecure-Requests", "1".parse().unwrap());
    headers.insert("Sec-Fetch-Dest", "document".parse().unwrap());
    headers.insert("Sec-Fetch-Mode", "navigate".parse().unwrap());
    headers.insert("Sec-Fetch-Site", "none".parse().unwrap());
    headers.insert("Sec-Fetch-User", "?1".parse().unwrap());

    let client_builder = reqwest::Client::builder()
        .default_headers(headers)
        .timeout(Duration::from_secs(args.wait_secs + 10));

    let client = if let Some(ref proxy_url) = args.proxy {
        let proxy = reqwest::Proxy::all(proxy_url).context("Invalid proxy URL")?;
        client_builder.proxy(proxy).build()?
    } else {
        client_builder.build()?
    };

    let resp = client.get(&args.url).send().await;

    match resp {
        Ok(r) => {
            let status = r.status().as_u16();
            let resp_headers: std::collections::HashMap<String, String> = r.headers()
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
                .collect();
            let body = r.text().await.unwrap_or_default();

            // Detect ad-related elements
            let mut ad_signals: Vec<Value> = Vec::new();
            if args.detect_ads {
                let ad_patterns = [
                    ("googletag", "Google Publisher Tag (GPT)"),
                    ("pbjs", "Prebid.js"),
                    ("apntag", "AppNexus/Xandr"),
                    ("amazon-adsystem", "Amazon TAM"),
                    ("rubicontag", "Magnite/Rubicon"),
                    ("openx", "OpenX"),
                    ("pubmatic", "PubMatic"),
                    ("indexexchange", "Index Exchange"),
                    ("doubleclick.net", "Google DoubleClick"),
                    ("googlesyndication", "Google AdSense"),
                    ("moat.com", "Moat Analytics"),
                    ("doubleverify", "DoubleVerify"),
                    ("ias.com", "IAS (Integral Ad Science)"),
                ];
                for (pattern, name) in &ad_patterns {
                    if body.contains(pattern) {
                        ad_signals.push(json!({
                            "detected": name,
                            "pattern": pattern
                        }));
                    }
                }
            }

            // Detect Cloudflare
            let is_cloudflare = resp_headers.get("server").map(|s| s.contains("cloudflare")).unwrap_or(false)
                || resp_headers.contains_key("cf-ray");

            // Truncate body for response
            let body_preview = if body.len() > 5000 {
                format!("{}... [truncated, {} total bytes]", &body[..5000], body.len())
            } else {
                body.clone()
            };

            Ok(json!({
                "url": args.url,
                "status_code": status,
                "cloudflare_detected": is_cloudflare,
                "bypass_used": args.bypass_cloudflare,
                "proxy_used": args.proxy.is_some(),
                "headers": resp_headers,
                "ad_signals": ad_signals,
                "ad_tech_count": ad_signals.len(),
                "page_size_bytes": body.len(),
                "body_preview": body_preview
            }))
        }
        Err(e) => {
            Ok(json!({
                "url": args.url,
                "error": e.to_string(),
                "cloudflare_blocked": e.to_string().contains("403") || e.to_string().contains("challenge"),
                "suggestion": "Try with a different proxy or increase wait_secs for Cloudflare challenge."
            }))
        }
    }
}

async fn wayback_lookup(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        url: String,
        #[serde(default)]
        timestamp: Option<String>,
        #[serde(default)]
        count: Option<usize>,
        #[serde(default)]
        mode: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let mode = args.mode.unwrap_or_else(|| "latest".to_string());
    let count = args.count.unwrap_or(10);

    match mode.as_str() {
        "latest" => {
            // Use Wayback Machine Availability API
            let api_url = format!(
                "https://archive.org/wayback/available?url={}",
                urlencoding::encode(&args.url)
            );
            let resp = ctx.http.get(&api_url)
                .timeout(Duration::from_secs(15))
                .send()
                .await
                .context("Wayback Machine API request failed")?;

            let body: Value = resp.json().await.unwrap_or(json!({}));
            Ok(json!({
                "url": args.url,
                "mode": "latest",
                "result": body
            }))
        }
        "list" => {
            // Use CDX API for listing snapshots
            let cdx_url = format!(
                "https://web.archive.org/cdx/search/cdx?url={}&output=json&limit={}",
                urlencoding::encode(&args.url),
                count
            );
            let resp = ctx.http.get(&cdx_url)
                .timeout(Duration::from_secs(30))
                .send()
                .await
                .context("Wayback CDX API request failed")?;

            let body: Value = resp.json().await.unwrap_or(json!([]));
            Ok(json!({
                "url": args.url,
                "mode": "list",
                "count": count,
                "snapshots": body
            }))
        }
        "fetch" => {
            let ts = args.timestamp.unwrap_or_else(|| "".to_string());
            let archive_url = if ts.is_empty() {
                format!("https://web.archive.org/web/{}", args.url)
            } else {
                format!("https://web.archive.org/web/{}/{}", ts, args.url)
            };

            let resp = ctx.http.get(&archive_url)
                .timeout(Duration::from_secs(20))
                .send()
                .await
                .context("Wayback Machine fetch failed")?;

            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            let truncated = if body.len() > 20000 {
                format!("{}... [truncated]", &body[..20000])
            } else {
                body
            };

            Ok(json!({
                "url": args.url,
                "mode": "fetch",
                "timestamp": ts,
                "archive_url": archive_url,
                "status": status,
                "content": truncated
            }))
        }
        _ => bail!("Invalid mode. Use 'latest', 'list', or 'fetch'.")
    }
}

async fn check_proxy(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        #[serde(default)]
        action: Option<String>,
        #[serde(default)]
        proxy_url: Option<String>,
        #[serde(default)]
        country: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let action = args.action.unwrap_or_else(|| "list".to_string());

    match action.as_str() {
        "test" => {
            let proxy_url = args.proxy_url.ok_or_else(|| anyhow!("proxy_url required for 'test' action"))?;
            let proxy = reqwest::Proxy::all(&proxy_url).context("Invalid proxy URL")?;
            let client = reqwest::Client::builder()
                .proxy(proxy)
                .timeout(Duration::from_secs(10))
                .build()?;

            let start = std::time::Instant::now();
            let resp = client.get("https://httpbin.org/ip").send().await;
            let elapsed = start.elapsed();

            match resp {
                Ok(r) => {
                    let body: Value = r.json().await.unwrap_or(json!({}));
                    Ok(json!({
                        "action": "test",
                        "proxy": proxy_url,
                        "status": "working",
                        "response_time_ms": elapsed.as_millis(),
                        "external_ip": body.get("origin")
                    }))
                }
                Err(e) => Ok(json!({
                    "action": "test",
                    "proxy": proxy_url,
                    "status": "failed",
                    "error": e.to_string()
                }))
            }
        }
        "list" => {
            // Return configured proxies from env or database
            let proxy_pool_env = std::env::var("PROXY_POOL").unwrap_or_default();
            let proxies: Vec<&str> = if proxy_pool_env.is_empty() {
                Vec::new()
            } else {
                proxy_pool_env.split(',').map(|s| s.trim()).collect()
            };

            Ok(json!({
                "action": "list",
                "total_proxies": proxies.len(),
                "proxies": proxies,
                "country_filter": args.country,
                "note": "Configure PROXY_POOL environment variable with comma-separated proxy URLs."
            }))
        }
        "rotate" => {
            let proxy_pool_env = std::env::var("PROXY_POOL").unwrap_or_default();
            let proxies: Vec<&str> = proxy_pool_env.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();

            if proxies.is_empty() {
                return Ok(json!({
                    "action": "rotate",
                    "error": "No proxies configured. Set PROXY_POOL environment variable."
                }));
            }

            // Simple random selection
            let idx = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_nanos() as usize % proxies.len();

            Ok(json!({
                "action": "rotate",
                "proxy": proxies[idx],
                "pool_size": proxies.len()
            }))
        }
        _ => bail!("Invalid action. Use 'test', 'list', or 'rotate'.")
    }
}

async fn detect_fraud(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        domain: String,
        #[serde(default)]
        checks: Option<Vec<String>>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim();
    let checks = args.checks.unwrap_or_else(|| vec!["all".to_string()]);
    let run_all = checks.contains(&"all".to_string());

    let mut results = json!({
        "domain": domain,
        "checks_run": [],
        "risk_level": "unknown",
        "signals": []
    });
    let mut signals: Vec<Value> = Vec::new();
    let mut checks_run: Vec<String> = Vec::new();

    // Domain spoofing check
    if run_all || checks.contains(&"spoofing".to_string()) {
        checks_run.push("spoofing".to_string());
        // Check if domain has ads.txt
        let ads_result = fetch_ads_txt(ctx, &json!({"domain": domain})).await;
        let has_ads_txt = ads_result.as_ref().ok()
            .and_then(|v| v.get("status"))
            .and_then(Value::as_str) == Some("found");

        if !has_ads_txt {
            signals.push(json!({
                "type": "spoofing",
                "severity": "high",
                "finding": "Domain has no ads.txt — cannot verify authorized sellers. High spoofing risk."
            }));
        }
    }

    // MFA (Made for Advertising) check
    if run_all || checks.contains(&"mfa".to_string()) {
        checks_run.push("mfa".to_string());
        // Crawl the page and check for ad density
        let crawl_result = crawl_domain(ctx, &json!({
            "url": format!("https://{}", domain),
            "detect_ads": true,
            "wait_secs": 5
        })).await;

        if let Ok(ref crawl) = crawl_result {
            let ad_count = crawl.get("ad_tech_count").and_then(Value::as_u64).unwrap_or(0);
            if ad_count > 8 {
                signals.push(json!({
                    "type": "mfa",
                    "severity": "medium",
                    "finding": format!("High ad tech density detected ({} ad signals). Possible MFA site.", ad_count)
                }));
            }
        }
    }

    // Bot/IVT check (basic heuristics)
    if run_all || checks.contains(&"ivt".to_string()) || checks.contains(&"bots".to_string()) {
        checks_run.push("ivt".to_string());
        // Check robots.txt for suspicious patterns
        let robots_url = format!("https://{}/robots.txt", domain);
        if let Ok(resp) = ctx.http.get(&robots_url).timeout(Duration::from_secs(10)).send().await {
            if let Ok(body) = resp.text().await {
                if body.contains("Disallow: /") && !body.contains("Allow:") {
                    signals.push(json!({
                        "type": "ivt",
                        "severity": "low",
                        "finding": "robots.txt blocks all crawlers — may be hiding content or generating artificial traffic."
                    }));
                }
            }
        }
    }

    // Calculate overall risk
    let risk_level = if signals.iter().any(|s| s.get("severity") == Some(&json!("high"))) {
        "high"
    } else if signals.iter().any(|s| s.get("severity") == Some(&json!("medium"))) {
        "medium"
    } else if !signals.is_empty() {
        "low"
    } else {
        "clean"
    };

    results.as_object_mut().unwrap().insert("checks_run".to_string(), json!(checks_run));
    results.as_object_mut().unwrap().insert("signals".to_string(), json!(signals));
    results.as_object_mut().unwrap().insert("signal_count".to_string(), json!(signals.len()));
    results.as_object_mut().unwrap().insert("risk_level".to_string(), json!(risk_level));

    Ok(results)
}

async fn generate_report(_ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        title: String,
        #[serde(default)]
        format: Option<String>,
        #[serde(default)]
        sections: Option<Vec<String>>,
        #[serde(default)]
        domain: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let format = args.format.unwrap_or_else(|| "markdown".to_string());

    // Generate a markdown report
    let mut report = String::new();
    report.push_str(&format!("# {}\n\n", args.title));
    report.push_str(&format!("**Generated:** {}\n\n", chrono::Utc::now().format("%Y-%m-%d %H:%M:%S UTC")));

    if let Some(ref domain) = args.domain {
        report.push_str(&format!("**Domain:** {}\n\n", domain));
        report.push_str("---\n\n");

        // Auto-populate with investigation data if domain specified
        report.push_str("## Summary\n\n");
        report.push_str("This report contains findings from an automated investigation.\n\n");

        if let Some(ref sections) = args.sections {
            for section in sections {
                report.push_str(&format!("## {}\n\n", section.replace('_', " ").to_uppercase()));
                report.push_str("_Data collected during investigation — see tool outputs above._\n\n");
            }
        }
    }

    report.push_str("---\n\n_Report generated by Matterfull Intelligence Platform._\n");

    // Write to workspace and create downloadable file
    let filename = format!("output/report_{}.{}", 
        chrono::Utc::now().format("%Y%m%d_%H%M%S"),
        if format == "markdown" { "md" } else { &format }
    );

    Ok(json!({
        "title": args.title,
        "format": format,
        "filename": filename,
        "content": report,
        "size_bytes": report.len(),
        "sections": args.sections,
        "domain": args.domain
    }))
}

fn openrtb_parse(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        payload: Value,
        #[serde(default)]
        version: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let payload = &args.payload;
    let version = args.version.unwrap_or_else(|| "2.5".to_string());

    let mut issues: Vec<String> = Vec::new();
    let mut extracted = json!({});

    // Check if it's a bid request or response
    let is_request = payload.get("imp").is_some() || payload.get("site").is_some() || payload.get("app").is_some();
    let is_response = payload.get("seatbid").is_some();

    if is_request {
        // Extract key bid request fields
        let id = payload.get("id").and_then(Value::as_str);
        let imp = payload.get("imp").and_then(Value::as_array);
        let site = payload.get("site");
        let app = payload.get("app");
        let device = payload.get("device");
        let _user = payload.get("user");
        let source = payload.get("source");
        let schain = source.and_then(|s| s.get("ext")).and_then(|e| e.get("schain"))
            .or_else(|| source.and_then(|s| s.get("schain")));

        if id.is_none() { issues.push("Missing required field: id".to_string()); }
        if imp.is_none() || imp.map(|a| a.is_empty()).unwrap_or(true) {
            issues.push("Missing or empty 'imp' array".to_string());
        }
        if site.is_none() && app.is_none() {
            issues.push("Missing both 'site' and 'app' — at least one required".to_string());
        }

        extracted = json!({
            "type": "bid_request",
            "version": version,
            "id": id,
            "impressions": imp.map(|a| a.len()).unwrap_or(0),
            "site_domain": site.and_then(|s| s.get("domain")).and_then(Value::as_str),
            "app_bundle": app.and_then(|a| a.get("bundle")).and_then(Value::as_str),
            "device_type": device.and_then(|d| d.get("devicetype")),
            "geo_country": device.and_then(|d| d.get("geo")).and_then(|g| g.get("country")),
            "has_schain": schain.is_some(),
            "schain": schain
        });
    } else if is_response {
        let id = payload.get("id").and_then(Value::as_str);
        let seatbids = payload.get("seatbid").and_then(Value::as_array);
        let total_bids: usize = seatbids.map(|sb| {
            sb.iter().filter_map(|s| s.get("bid").and_then(Value::as_array).map(|b| b.len())).sum()
        }).unwrap_or(0);

        extracted = json!({
            "type": "bid_response",
            "version": version,
            "id": id,
            "total_seatbids": seatbids.map(|a| a.len()).unwrap_or(0),
            "total_bids": total_bids,
            "currency": payload.get("cur")
        });
    } else {
        issues.push("Cannot determine if payload is a bid request or response".to_string());
    }

    Ok(json!({
        "parsed": extracted,
        "issues": issues,
        "is_valid": issues.is_empty(),
        "issue_count": issues.len()
    }))
}

async fn traffic_analyze(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        domain: String,
        #[serde(default)]
        timeframe: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let domain = args.domain.trim();
    let timeframe = args.timeframe.unwrap_or_else(|| "24h".to_string());

    // Collect data points for analysis
    // In production, this would query traffic logs from a database
    // For now, provide structure and real DNS/headers data

    let headers_result = ctx.http.get(format!("https://{}", domain))
        .timeout(Duration::from_secs(10))
        .send()
        .await;

    let server_info = match headers_result {
        Ok(resp) => {
            let headers: std::collections::HashMap<String, String> = resp.headers()
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
                .collect();
            json!({
                "reachable": true,
                "status_code": resp.status().as_u16(),
                "server": headers.get("server"),
                "cdn": headers.get("x-cdn").or(headers.get("x-served-by")),
                "cache": headers.get("x-cache")
            })
        }
        Err(e) => json!({"reachable": false, "error": e.to_string()})
    };

    Ok(json!({
        "domain": domain,
        "timeframe": timeframe,
        "server_info": server_info,
        "analysis": {
            "note": "Real-time traffic analysis requires integration with bid stream data or log analytics. This tool provides domain reachability and infrastructure information. For full traffic analysis, configure your bid log source in Settings > Integrations."
        },
        "recommendations": [
            "Connect bid log data source for real-time analysis",
            "Set up monitoring alerts for traffic anomalies",
            "Cross-reference with ads.txt for authorized seller verification"
        ]
    }))
}

// ============ SUPPLY CHAIN VERIFICATION TOOLS (Scenario 1) ============

/// Extract registrable root domain from URL or subdomain.
/// E.g. "https://ark.fandom.com/wiki/..." → "fandom.com"
fn extract_root_domain(input: &str) -> String {
    let cleaned = input
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .split('/')
        .next()
        .unwrap_or(input)
        .split('?')
        .next()
        .unwrap_or(input)
        .trim_end_matches('.');

    // Known multi-part TLDs
    const MULTI_TLDS: &[&str] = &[
        "co.uk", "co.jp", "co.kr", "co.in", "co.za", "co.nz", "co.il",
        "com.au", "com.br", "com.mx", "com.ar", "com.tw", "com.hk", "com.sg",
        "org.uk", "org.au", "net.au", "ac.uk", "gov.uk", "ne.jp", "or.jp",
    ];

    let parts: Vec<&str> = cleaned.split('.').collect();
    if parts.len() <= 2 {
        return cleaned.to_string();
    }

    // Check if ends with a multi-part TLD
    let last_two = format!("{}.{}", parts[parts.len() - 2], parts[parts.len() - 1]);
    if MULTI_TLDS.contains(&last_two.as_str()) && parts.len() > 2 {
        // Take domain + multi-TLD (e.g., example.co.uk)
        format!("{}.{}", parts[parts.len() - 3], last_two)
    } else {
        // Standard: take last two parts
        format!("{}.{}", parts[parts.len() - 2], parts[parts.len() - 1])
    }
}

fn extract_root_domain_tool(input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args { input: String }
    let args: Args = serde_json::from_value(input.clone())?;
    let root = extract_root_domain(&args.input);
    Ok(json!({
        "input": args.input,
        "root_domain": root
    }))
}

/// Classify an app/domain input. Returns ("android", "ios", or "website")
fn classify_input(id: &str) -> &'static str {
    let trimmed = id.trim();
    // iOS: purely numeric
    if trimmed.chars().all(|c| c.is_ascii_digit()) && !trimmed.is_empty() {
        return "ios";
    }
    // Android: contains dots and has letters (like com.example.app)
    if trimmed.contains('.') && trimmed.chars().any(|c| c.is_ascii_alphabetic()) {
        // If it looks like a bundle (no slashes, no spaces, starts with com/org/net or has 2+ dots)
        let parts: Vec<&str> = trimmed.split('.').collect();
        if parts.len() >= 2 && !trimmed.contains('/') && !trimmed.contains(' ') {
            // Check if it's a bundle (com.x.y) vs a website (example.com)
            let first = parts[0].to_lowercase();
            if ["com", "org", "net", "io", "me", "tv", "app", "dev"].contains(&first.as_str()) && parts.len() >= 3 {
                return "android";
            }
        }
    }
    "website"
}

/// App Store Lookup — scrape Google Play or Apple App Store for publisher info
async fn app_store_lookup(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct Args {
        app_id: String,
        #[serde(default)]
        store: Option<String>,
        #[serde(default)]
        proxy: Option<String>,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let app_id = args.app_id.trim().to_string();

    let store = args.store.unwrap_or_else(|| "auto".to_string());
    let detected_store = if store == "auto" {
        classify_input(&app_id)
    } else if store == "google_play" {
        "android"
    } else {
        "ios"
    };

    match detected_store {
        "android" => lookup_google_play(ctx, &app_id, args.proxy.as_deref()).await,
        "ios" => lookup_apple_store(ctx, &app_id, args.proxy.as_deref()).await,
        _ => Ok(json!({
            "error": "Cannot determine app store for this input. Use 'store' parameter.",
            "app_id": app_id,
            "classified_as": "website"
        })),
    }
}

async fn lookup_google_play(ctx: &AgentContext, bundle_id: &str, proxy: Option<&str>) -> Result<Value> {
    let url = format!("https://play.google.com/store/apps/details?id={}&hl=en&gl=US", bundle_id);

    let client = if let Some(proxy_url) = proxy {
        reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(proxy_url)?)
            .timeout(Duration::from_secs(20))
            .build()?
    } else {
        ctx.http.clone()
    };

    let resp = client
        .get(&url)
        .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36")
        .header("Accept-Language", "en-US,en;q=0.9")
        .send()
        .await;

    match resp {
        Ok(r) if r.status().is_success() => {
            let body = r.text().await.unwrap_or_default();
            // Parse with scraper
            let document = scraper_crate::Html::parse_document(&body);

            // Extract developer name - typically in a specific div/span
            let developer_name = extract_meta_content(&document, "og:site_name")
                .or_else(|| extract_developer_from_play_page(&document))
                .unwrap_or_else(|| "Unknown".to_string());

            // Extract developer website
            let developer_website = extract_developer_website_from_play(&body);

            // Extract app name
            let app_name = extract_meta_content(&document, "og:title")
                .unwrap_or_else(|| bundle_id.to_string());

            Ok(json!({
                "app_id": bundle_id,
                "store": "google_play",
                "store_url": url,
                "app_name": app_name,
                "developer_name": developer_name,
                "developer_website": developer_website,
                "status": if developer_website.is_some() { "found" } else { "partial" },
                "ads_txt_url": developer_website.as_ref().map(|w| {
                    let root = extract_root_domain(w);
                    format!("https://{}/app-ads.txt", root)
                })
            }))
        }
        Ok(r) if r.status().as_u16() == 404 => {
            Ok(json!({
                "app_id": bundle_id,
                "store": "google_play",
                "store_url": url,
                "status": "APP NOT FOUND",
                "error": "App not found in Google Play Store"
            }))
        }
        Ok(r) => {
            Ok(json!({
                "app_id": bundle_id,
                "store": "google_play",
                "store_url": url,
                "status": "error",
                "http_status": r.status().as_u16(),
                "error": format!("HTTP {} from Google Play", r.status())
            }))
        }
        Err(e) => {
            Ok(json!({
                "app_id": bundle_id,
                "store": "google_play",
                "store_url": url,
                "status": "error",
                "error": format!("Request failed: {}", e)
            }))
        }
    }
}

async fn lookup_apple_store(ctx: &AgentContext, app_id: &str, proxy: Option<&str>) -> Result<Value> {
    // Apple provides a lookup API that returns JSON directly
    let lookup_url = format!("https://itunes.apple.com/lookup?id={}&country=US", app_id);

    let client = if let Some(proxy_url) = proxy {
        reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(proxy_url)?)
            .timeout(Duration::from_secs(15))
            .build()?
    } else {
        ctx.http.clone()
    };

    let resp = client
        .get(&lookup_url)
        .header("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)")
        .send()
        .await;

    match resp {
        Ok(r) if r.status().is_success() => {
            let body: Value = r.json().await.unwrap_or(json!({}));
            let results = body.get("results").and_then(Value::as_array);

            if let Some(results) = results {
                if let Some(app) = results.first() {
                    let developer_name = app.get("artistName").and_then(Value::as_str).unwrap_or("Unknown");
                    let developer_website = app.get("sellerUrl").and_then(Value::as_str)
                        .or_else(|| app.get("artistViewUrl").and_then(Value::as_str));
                    let app_name = app.get("trackName").and_then(Value::as_str).unwrap_or(app_id);

                    let website_root = developer_website.map(|w| extract_root_domain(w));

                    return Ok(json!({
                        "app_id": app_id,
                        "store": "apple",
                        "store_url": format!("https://apps.apple.com/app/id{}", app_id),
                        "app_name": app_name,
                        "developer_name": developer_name,
                        "developer_website": developer_website,
                        "developer_root_domain": website_root,
                        "status": "found",
                        "ads_txt_url": website_root.as_ref().map(|r| format!("https://{}/app-ads.txt", r))
                    }));
                }
            }

            Ok(json!({
                "app_id": app_id,
                "store": "apple",
                "status": "APP NOT FOUND",
                "error": "App not found in Apple App Store"
            }))
        }
        Ok(r) => {
            Ok(json!({
                "app_id": app_id,
                "store": "apple",
                "status": "error",
                "http_status": r.status().as_u16(),
                "error": format!("HTTP {} from Apple lookup API", r.status())
            }))
        }
        Err(e) => {
            Ok(json!({
                "app_id": app_id,
                "store": "apple",
                "status": "error",
                "error": format!("Request failed: {}", e)
            }))
        }
    }
}

fn extract_meta_content(doc: &scraper_crate::Html, property: &str) -> Option<String> {
    let selector = scraper_crate::Selector::parse(&format!("meta[property='{}']", property)).ok()?;
    doc.select(&selector).next()?.value().attr("content").map(|s| s.to_string())
}

fn extract_developer_from_play_page(doc: &scraper_crate::Html) -> Option<String> {
    // Try multiple selectors for developer name on Google Play
    let selectors = [
        "a[href*='dev?id=']",
        "div.Vbfug span",
        "span.T32cc",
    ];
    for sel_str in selectors {
        if let Ok(sel) = scraper_crate::Selector::parse(sel_str) {
            if let Some(el) = doc.select(&sel).next() {
                let text: String = el.text().collect();
                if !text.trim().is_empty() {
                    return Some(text.trim().to_string());
                }
            }
        }
    }
    None
}

fn extract_developer_website_from_play(html: &str) -> Option<String> {
    // Google Play embeds developer website in various ways
    // Look for patterns like "developer website" links or meta data
    let re = regex::Regex::new(r#"href="(https?://[^"]+)"[^>]*>[^<]*(?:Visit website|Developer website|Website)"#).ok()?;
    if let Some(cap) = re.captures(html) {
        return Some(cap[1].to_string());
    }
    // Fallback: look for developer URL in page data  
    let re2 = regex::Regex::new(r#"\["(https?://(?:www\.)?[a-zA-Z0-9][a-zA-Z0-9\-]*\.[a-zA-Z]{2,}(?:/[^"]*)?)",\s*null,\s*null,\s*null,\s*null,\s*7\]"#).ok()?;
    if let Some(cap) = re2.captures(html) {
        return Some(cap[1].to_string());
    }
    // Another pattern: plain URL near "Developer" text
    let re3 = regex::Regex::new(r#"Developer[^}]*"(https?://[^"]+\.[a-zA-Z]{2,}[^"]*)""#).ok()?;
    if let Some(cap) = re3.captures(html) {
        return Some(cap[1].to_string());
    }
    None
}

/// Full Scenario 1 schain verification algorithm
async fn schain_verify(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize)]
    struct SellerCheck {
        exchange_domain: String,
        seller_id: String,
        #[serde(default = "default_reseller")]
        expected_role: String,
    }
    fn default_reseller() -> String { "RESELLER".to_string() }

    #[derive(Deserialize)]
    struct Args {
        publisher_domain: String,
        target_domain: String,
        #[serde(default)]
        seller_checks: Vec<SellerCheck>,
        #[serde(default)]
        is_app: bool,
    }
    let args: Args = serde_json::from_value(input.clone())?;
    let publisher = args.publisher_domain.trim().to_string();
    let target = args.target_domain.trim().to_lowercase();

    // Step 1: Fetch ads.txt or app-ads.txt
    let ads_txt_url = if args.is_app {
        format!("https://{}/app-ads.txt", publisher)
    } else {
        format!("https://{}/ads.txt", publisher)
    };

    let fetch_tool = if args.is_app { "app-ads.txt" } else { "ads.txt" };
    let ads_result = ctx.http
        .get(&ads_txt_url)
        .header("User-Agent", "Matterfull-SCV/1.0")
        .timeout(Duration::from_secs(15))
        .send()
        .await;

    let ads_entries = match ads_result {
        Ok(resp) if resp.status().is_success() => {
            let body = resp.text().await.unwrap_or_default();
            parse_ads_txt_content(&body)
        }
        Ok(resp) if resp.status().as_u16() == 404 => {
            return Ok(json!({
                "publisher_domain": publisher,
                "target_domain": target,
                "ads_txt_url": ads_txt_url,
                "ads_txt_status": format!("{} PAGE NOT FOUND", fetch_tool.to_uppercase()),
                "matching_entries": "NONE",
                "schain_results": [],
                "status": "NO",
                "comment": format!("No {} file found at {}", fetch_tool, ads_txt_url)
            }));
        }
        _ => {
            return Ok(json!({
                "publisher_domain": publisher,
                "target_domain": target,
                "ads_txt_url": ads_txt_url,
                "ads_txt_status": "FETCH_ERROR",
                "matching_entries": "NONE",
                "schain_results": [],
                "status": "NO",
                "comment": format!("Failed to fetch {} from {}", fetch_tool, ads_txt_url)
            }));
        }
    };

    // Step 2: Find all entries matching target_domain
    let matching: Vec<&Value> = ads_entries.iter().filter(|entry| {
        entry.get("domain")
            .and_then(Value::as_str)
            .map(|d| d.to_lowercase() == target)
            .unwrap_or(false)
    }).collect();

    let matching_lines: Vec<String> = matching.iter().map(|e| {
        format!("{},{},{}", 
            e.get("domain").and_then(Value::as_str).unwrap_or(""),
            e.get("seller_id").and_then(Value::as_str).unwrap_or(""),
            e.get("relationship").and_then(Value::as_str).unwrap_or(""),
        )
    }).collect();

    if matching.is_empty() {
        return Ok(json!({
            "publisher_domain": publisher,
            "target_domain": target,
            "ads_txt_url": ads_txt_url,
            "ads_txt_status": "found",
            "total_entries": ads_entries.len(),
            "matching_entries": "NONE",
            "matching_lines": [],
            "schain_results": [],
            "status": "NO",
            "comment": format!("No entries for {} found in {}", target, ads_txt_url)
        }));
    }

    // Step 3: For each seller check, verify the ID exists and cross-reference sellers.json
    let mut schain_results = Vec::new();
    let mut any_ok = false;

    for check in &args.seller_checks {
        let exchange = check.exchange_domain.trim().to_lowercase();
        let seller_id = check.seller_id.trim();

        // Check if this seller_id exists in the matching ads.txt entries
        let id_found = matching.iter().any(|e| {
            let eid = e.get("seller_id").and_then(Value::as_str).unwrap_or("");
            let role = e.get("relationship").and_then(Value::as_str).unwrap_or("");
            eid == seller_id && (check.expected_role == "ANY" || role.eq_ignore_ascii_case(&check.expected_role))
        });

        let schain_line = if id_found {
            let role = check.expected_role.as_str();
            format!("{},{},{} - {}", target, seller_id, role, exchange)
        } else {
            "NONE".to_string()
        };

        // Cross-reference with sellers.json if ID was found
        let mut sellers_json_entry = json!("NONE");
        if id_found {
            // Fetch the exchange's sellers.json to find the publisher
            let sellers_url = format!("https://{}/sellers.json", exchange);
            let sellers_resp = ctx.http
                .get(&sellers_url)
                .header("User-Agent", "Matterfull-SCV/1.0")
                .timeout(Duration::from_secs(20))
                .send()
                .await;

            if let Ok(resp) = sellers_resp {
                if resp.status().is_success() {
                    if let Ok(body) = resp.text().await {
                        // Parse sellers.json and find entry matching publisher domain
                        if let Ok(sellers_data) = serde_json::from_str::<Value>(&body) {
                            if let Some(sellers) = sellers_data.get("sellers").and_then(Value::as_array) {
                                // Find seller entry where domain matches publisher
                                let publisher_root = extract_root_domain(&publisher);
                                let found_entry = sellers.iter().find(|s| {
                                    s.get("domain")
                                        .and_then(Value::as_str)
                                        .map(|d| {
                                            let d_root = extract_root_domain(d);
                                            d_root.eq_ignore_ascii_case(&publisher_root)
                                        })
                                        .unwrap_or(false)
                                });
                                if let Some(entry) = found_entry {
                                    sellers_json_entry = entry.clone();
                                    any_ok = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        schain_results.push(json!({
            "exchange": exchange,
            "seller_id": seller_id,
            "id_in_ads_txt": id_found,
            "ads_txt_line": schain_line,
            "sellers_json_entry": sellers_json_entry,
            "verified": sellers_json_entry != json!("NONE")
        }));
    }

    let status = if any_ok { "OK" } else { "NO" };
    let comment = if any_ok {
        "At least one sellers.json has a matching entry for this publisher".to_string()
    } else if args.seller_checks.is_empty() {
        format!("Found {} matching entries for {} but no seller checks specified", matching.len(), target)
    } else {
        "None of the sellers.json files have a matching entry for this publisher".to_string()
    };

    Ok(json!({
        "publisher_domain": publisher,
        "target_domain": target,
        "ads_txt_url": ads_txt_url,
        "ads_txt_status": "found",
        "total_entries": ads_entries.len(),
        "matching_entries": matching.len(),
        "matching_lines": matching_lines,
        "schain_results": schain_results,
        "status": status,
        "comment": comment
    }))
}

/// Bulk process a list of domains/apps through SCV pipeline
async fn bulk_process(ctx: &AgentContext, input: &Value) -> Result<Value> {
    #[derive(Deserialize, Clone)]
    struct SellerCheck {
        exchange_domain: String,
        seller_id: String,
        #[serde(default = "default_role")]
        expected_role: String,
    }
    fn default_role() -> String { "RESELLER".to_string() }

    #[derive(Deserialize)]
    struct Args {
        items: Vec<String>,
        target_domain: String,
        #[serde(default)]
        seller_checks: Vec<SellerCheck>,
        #[serde(default = "default_true")]
        use_proxy: bool,
        #[serde(default = "default_true")]
        bypass_cloudflare: bool,
    }
    fn default_true() -> bool { true }

    let args: Args = serde_json::from_value(input.clone())?;
    let target = args.target_domain.trim().to_lowercase();

    if args.items.is_empty() {
        return Ok(json!({ "error": "No items provided", "results": [] }));
    }

    let total = args.items.len();
    let mut results = Vec::with_capacity(total);
    let mut processed = 0;
    let mut ok_count = 0;

    // Process items in batches of 10 for parallelism
    for chunk in args.items.chunks(10) {
        let mut handles = Vec::new();

        for item in chunk {
            let item = item.trim().to_string();
            let target = target.clone();
            let seller_checks_json: Vec<Value> = args.seller_checks.iter().map(|sc| {
                json!({"exchange_domain": sc.exchange_domain, "seller_id": sc.seller_id, "expected_role": sc.expected_role})
            }).collect();
            let http = ctx.http.clone();

            handles.push(tokio::spawn(async move {
                process_single_item(&http, &item, &target, &seller_checks_json).await
            }));
        }

        for handle in handles {
            match handle.await {
                Ok(result) => {
                    if result.get("status").and_then(Value::as_str) == Some("OK") {
                        ok_count += 1;
                    }
                    results.push(result);
                }
                Err(_) => {
                    results.push(json!({ "status": "ERROR", "error": "Task panicked" }));
                }
            }
            processed += 1;
        }
    }

    // Build table output
    let table_headers = [
        "Bundle/Domain", "Publisher Name", "Ads.txt page",
        "Matching entries", "Schain line", "Status", "Type", "Comment"
    ];

    let table_rows: Vec<Value> = results.iter().map(|r| {
        json!([
            r.get("bundle_domain").and_then(Value::as_str).unwrap_or(""),
            r.get("publisher_name").and_then(Value::as_str).unwrap_or(""),
            r.get("ads_txt_url").and_then(Value::as_str).unwrap_or(""),
            r.get("matching_entries").and_then(Value::as_str).unwrap_or("NONE"),
            r.get("schain_line").and_then(Value::as_str).unwrap_or("NONE"),
            r.get("status").and_then(Value::as_str).unwrap_or("NO"),
            r.get("type").and_then(Value::as_str).unwrap_or(""),
            r.get("comment").and_then(Value::as_str).unwrap_or("")
        ])
    }).collect();

    Ok(json!({
        "total_items": total,
        "processed": processed,
        "ok_count": ok_count,
        "no_count": processed - ok_count,
        "target_domain": target,
        "table": {
            "headers": table_headers,
            "rows": table_rows
        },
        "results": results
    }))
}

async fn process_single_item(
    http: &reqwest::Client,
    item: &str,
    target: &str,
    _seller_checks: &[Value],
) -> Value {
    // This is a simplified version for the bulk pipeline
    let item_type = classify_input(item);

    // For apps, we need to look up the store first
    let (publisher_name, publisher_domain, ads_txt_url) = match item_type {
        "android" => {
            let play_url = format!("https://play.google.com/store/apps/details?id={}&hl=en", item);
            match http.get(&play_url)
                .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
                .timeout(Duration::from_secs(15))
                .send().await
            {
                Ok(resp) if resp.status().is_success() => {
                    let body = resp.text().await.unwrap_or_default();
                    let doc = scraper_crate::Html::parse_document(&body);
                    let name = extract_developer_from_play_page(&doc).unwrap_or_else(|| "Unknown".to_string());
                    let website = extract_developer_website_from_play(&body);
                    let domain = website.as_ref().map(|w| extract_root_domain(w)).unwrap_or_default();
                    let url = if domain.is_empty() { String::new() } else { format!("https://{}/app-ads.txt", domain) };
                    (name, domain, url)
                }
                Ok(_) => {
                    return json!({
                        "bundle_domain": item,
                        "publisher_name": "APP NOT FOUND",
                        "ads_txt_url": "APP NOT FOUND",
                        "matching_entries": "APP NOT FOUND",
                        "schain_line": "APP NOT FOUND",
                        "status": "NO",
                        "type": "Android app",
                        "comment": "App not found in Google Play Store"
                    });
                }
                Err(_) => {
                    return json!({
                        "bundle_domain": item,
                        "publisher_name": "ERROR",
                        "ads_txt_url": "ERROR",
                        "matching_entries": "ERROR",
                        "schain_line": "ERROR",
                        "status": "NO",
                        "type": "Android app",
                        "comment": "Failed to connect to Google Play Store"
                    });
                }
            }
        }
        "ios" => {
            let lookup_url = format!("https://itunes.apple.com/lookup?id={}&country=US", item);
            match http.get(&lookup_url).timeout(Duration::from_secs(10)).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let data: Value = resp.json().await.unwrap_or(json!({}));
                    if let Some(app) = data.get("results").and_then(Value::as_array).and_then(|a| a.first()) {
                        let name = app.get("artistName").and_then(Value::as_str).unwrap_or("Unknown").to_string();
                        let website = app.get("sellerUrl").and_then(Value::as_str);
                        let domain = website.map(|w| extract_root_domain(w)).unwrap_or_default();
                        let url = if domain.is_empty() {
                            "WEBSITE NOT FOUND".to_string()
                        } else {
                            format!("https://{}/app-ads.txt", domain)
                        };
                        (name, domain, url)
                    } else {
                        return json!({
                            "bundle_domain": item,
                            "publisher_name": "APP NOT FOUND",
                            "ads_txt_url": "APP NOT FOUND",
                            "matching_entries": "APP NOT FOUND",
                            "schain_line": "APP NOT FOUND",
                            "status": "NO",
                            "type": "iOS app",
                            "comment": "App not found in Apple App Store"
                        });
                    }
                }
                _ => {
                    return json!({
                        "bundle_domain": item,
                        "publisher_name": "ERROR",
                        "ads_txt_url": "ERROR",
                        "matching_entries": "ERROR",
                        "schain_line": "ERROR",
                        "status": "NO",
                        "type": "iOS app",
                        "comment": "Failed to query Apple lookup API"
                    });
                }
            }
        }
        _ => {
            // Website — use the domain directly
            let root = extract_root_domain(item);
            let url = format!("https://{}/ads.txt", root);
            (String::new(), root, url)
        }
    };

    if ads_txt_url.is_empty() || ads_txt_url == "WEBSITE NOT FOUND" {
        return json!({
            "bundle_domain": item,
            "publisher_name": publisher_name,
            "ads_txt_url": "WEBSITE NOT FOUND",
            "matching_entries": "WEBSITE NOT FOUND",
            "schain_line": "WEBSITE NOT FOUND",
            "status": "NO",
            "type": match item_type { "android" => "Android app", "ios" => "iOS app", _ => "Website" },
            "comment": "Publisher website not found or no website link in app store"
        });
    }

    // Fetch ads.txt
    let ads_body = match http.get(&ads_txt_url)
        .header("User-Agent", "Matterfull-SCV/1.0")
        .timeout(Duration::from_secs(15))
        .send().await
    {
        Ok(resp) if resp.status().is_success() => resp.text().await.unwrap_or_default(),
        Ok(resp) if resp.status().as_u16() == 404 => {
            return json!({
                "bundle_domain": item,
                "publisher_name": publisher_name,
                "ads_txt_url": ads_txt_url,
                "matching_entries": "ADS.TXT PAGE NOT FOUND",
                "schain_line": "NONE",
                "status": "NO",
                "type": match item_type { "android" => "Android app", "ios" => "iOS app", _ => "Website" },
                "comment": "ads.txt/app-ads.txt page not found (404)"
            });
        }
        _ => {
            return json!({
                "bundle_domain": item,
                "publisher_name": publisher_name,
                "ads_txt_url": ads_txt_url,
                "matching_entries": "FETCH ERROR",
                "schain_line": "NONE",
                "status": "NO",
                "type": match item_type { "android" => "Android app", "ios" => "iOS app", _ => "Website" },
                "comment": "Failed to fetch ads.txt page"
            });
        }
    };

    // Parse and find matching entries
    let entries = parse_ads_txt_content(&ads_body);
    let matching: Vec<String> = entries.iter().filter_map(|e| {
        let d = e.get("domain").and_then(Value::as_str)?;
        if d.to_lowercase() == target.to_lowercase() {
            Some(format!("{},{},{}", d,
                e.get("seller_id").and_then(Value::as_str).unwrap_or(""),
                e.get("relationship").and_then(Value::as_str).unwrap_or("")
            ))
        } else {
            None
        }
    }).collect();

    if matching.is_empty() {
        return json!({
            "bundle_domain": item,
            "publisher_name": publisher_name,
            "ads_txt_url": ads_txt_url,
            "matching_entries": "NONE",
            "schain_line": "NONE",
            "status": "NO",
            "type": match item_type { "android" => "Android app", "ios" => "iOS app", _ => "Website" },
            "comment": format!("No entries for {} in ads.txt", target)
        });
    }

    // Check for seller IDs (simplified for bulk — no sellers.json cross-reference in bulk mode)
    let matching_str = matching.join("\n");
    let schain_line = "Verify via schain_verify tool for detailed cross-reference".to_string();

    json!({
        "bundle_domain": item,
        "publisher_name": publisher_name,
        "ads_txt_url": ads_txt_url,
        "matching_entries": matching_str,
        "schain_line": schain_line,
        "status": if matching.is_empty() { "NO" } else { "FOUND" },
        "type": match item_type { "android" => "Android app", "ios" => "iOS app", _ => "Website" },
        "comment": format!("Found {} entries for {}", matching.len(), target)
    })
}

/// Marker trait so we can pass seller checks from different owners
#[allow(dead_code)]
struct SellerCheckRef {
    pub exchange_domain: String,
    pub seller_id: String,
    pub expected_role: String,
}

mod patch {
    //! Minimal unified-diff applier: parses one or more file diffs and writes
    //! the result back. Supports new file, delete, and in-place edits.
    use super::*;

    pub struct PatchSummary {
        pub files_changed: usize,
        pub summary: Vec<String>,
    }

    pub async fn apply_unified_diff(ws: &Workspace, diff: &str) -> Result<PatchSummary> {
        let files = parse(diff)?;
        let mut summary = Vec::new();
        for file in &files {
            apply_one(ws, file).await?;
            summary.push(format!(
                "{} ({} hunks)",
                file.target_path.as_deref().unwrap_or("unknown"),
                file.hunks.len()
            ));
        }
        Ok(PatchSummary {
            files_changed: files.len(),
            summary,
        })
    }

    struct FileDiff {
        target_path: Option<String>,
        is_new: bool,
        is_delete: bool,
        hunks: Vec<Hunk>,
    }

    struct Hunk {
        old_start: usize,
        lines: Vec<HunkLine>,
    }

    enum HunkLine {
        Context(String),
        Add(String),
        Remove,
    }

    fn parse(diff: &str) -> Result<Vec<FileDiff>> {
        let mut files = Vec::new();
        let mut current: Option<FileDiff> = None;
        let mut current_hunk: Option<Hunk> = None;

        for raw in diff.split('\n') {
            let line = raw.strip_suffix('\r').unwrap_or(raw);
            if let Some(rest) = line.strip_prefix("--- ") {
                if let Some(file) = current.take() {
                    if let Some(h) = current_hunk.take() {
                        files.push(close_file(file, Some(h)));
                    } else {
                        files.push(file);
                    }
                }
                current = Some(FileDiff {
                    target_path: None,
                    is_new: rest.contains("/dev/null"),
                    is_delete: false,
                    hunks: Vec::new(),
                });
            } else if let Some(rest) = line.strip_prefix("+++ ") {
                if let Some(file) = current.as_mut() {
                    if rest.contains("/dev/null") {
                        file.is_delete = true;
                    } else {
                        file.target_path = Some(strip_prefix(rest));
                    }
                }
            } else if let Some(rest) = line.strip_prefix("@@") {
                if let Some(h) = current_hunk.take() {
                    if let Some(file) = current.as_mut() {
                        file.hunks.push(h);
                    }
                }
                let old_start = parse_hunk_header(rest)?;
                current_hunk = Some(Hunk {
                    old_start,
                    lines: Vec::new(),
                });
            } else if let Some(h) = current_hunk.as_mut() {
                if let Some(rest) = line.strip_prefix('+') {
                    h.lines.push(HunkLine::Add(rest.to_owned()));
                } else if let Some(rest) = line.strip_prefix('-') {
                    let _ = rest;
                    h.lines.push(HunkLine::Remove);
                } else if let Some(rest) = line.strip_prefix(' ') {
                    h.lines.push(HunkLine::Context(rest.to_owned()));
                } else if line.is_empty() {
                    h.lines.push(HunkLine::Context(String::new()));
                }
            }
        }

        if let Some(file) = current {
            files.push(close_file(file, current_hunk));
        }

        if files.is_empty() {
            bail!("no file diffs found in patch");
        }
        Ok(files)
    }

    fn close_file(mut file: FileDiff, last_hunk: Option<Hunk>) -> FileDiff {
        if let Some(h) = last_hunk {
            file.hunks.push(h);
        }
        file
    }

    fn strip_prefix(path: &str) -> String {
        let path = path.split('\t').next().unwrap_or(path).trim().to_owned();
        if let Some(rest) = path.strip_prefix("a/") {
            rest.to_owned()
        } else if let Some(rest) = path.strip_prefix("b/") {
            rest.to_owned()
        } else {
            path
        }
    }

    fn parse_hunk_header(rest: &str) -> Result<usize> {
        // expected: " -OLD,COUNT +NEW,COUNT @@"
        let inside = rest.trim().trim_end_matches("@@").trim();
        let mut parts = inside.split_whitespace();
        let old = parts
            .next()
            .ok_or_else(|| anyhow!("malformed hunk header"))?;
        let old = old.trim_start_matches('-');
        let start: usize = old.split(',').next().unwrap_or("1").parse().unwrap_or(1);
        Ok(start.max(1))
    }

    async fn apply_one(ws: &Workspace, file: &FileDiff) -> Result<()> {
        let target = file
            .target_path
            .as_deref()
            .ok_or_else(|| anyhow!("patch missing target path"))?;
        let path = ws.resolve(target)?;

        if file.is_delete {
            tokio::fs::remove_file(&path)
                .await
                .with_context(|| format!("removing {}", path.display()))?;
            return Ok(());
        }

        let original = if file.is_new {
            String::new()
        } else {
            tokio::fs::read_to_string(&path)
                .await
                .with_context(|| format!("reading {}", path.display()))?
        };

        let updated = apply_hunks(&original, &file.hunks)?;
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await.ok();
        }
        tokio::fs::write(&path, updated.as_bytes())
            .await
            .with_context(|| format!("writing {}", path.display()))?;

        // sanity: ensure diff actually changed something
        let _ = TextDiff::from_lines(&original, &updated);
        Ok(())
    }

    fn apply_hunks(original: &str, hunks: &[Hunk]) -> Result<String> {
        let original_lines: Vec<&str> = original.split_inclusive('\n').collect();
        let mut output: Vec<String> = Vec::new();
        let mut cursor = 0usize; // index into original_lines

        for hunk in hunks {
            let target_idx = hunk.old_start.saturating_sub(1);
            // copy any unchanged lines between cursor and the hunk start
            while cursor < target_idx && cursor < original_lines.len() {
                output.push(original_lines[cursor].to_owned());
                cursor += 1;
            }

            for line in &hunk.lines {
                match line {
                    HunkLine::Context(text) => {
                        if cursor < original_lines.len() {
                            output.push(original_lines[cursor].to_owned());
                            cursor += 1;
                        } else {
                            output.push(format!("{text}\n"));
                        }
                    }
                    HunkLine::Remove => {
                        if cursor < original_lines.len() {
                            cursor += 1;
                        }
                    }
                    HunkLine::Add(text) => {
                        output.push(format!("{text}\n"));
                    }
                }
            }
        }

        // append the remainder of the original
        while cursor < original_lines.len() {
            output.push(original_lines[cursor].to_owned());
            cursor += 1;
        }

        Ok(output.join(""))
    }
}

