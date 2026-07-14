//! MiniMax provider adapter.
//!
//! MiniMax exposes an OpenAI-compatible Chat Completions API at
//! `https://api.minimax.io/v1`. It does NOT support the Responses API,
//! vision for arbitrary images via the wire URL, or the `stream_options`
//! field (which is OpenAI-specific). We delegate file translation to the
//! Chat Completions branch of [`OpenAiAdapter`].
//!
//! Reference: MiniMax API docs list models under `/v1/models` and accept
//! Bearer-authenticated POSTs to `/v1/chat/completions` in the same shape
//! as OpenAI's Chat Completions API.

use anyhow::Result;
use async_trait::async_trait;
use reqwest::Client;
use serde_json::Value;

use super::{FilePart, openai::OpenAiAdapter};
use super::{ProviderAdapter};

pub struct MiniMaxAdapter {
    inner: OpenAiAdapter,
}

impl Default for MiniMaxAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl MiniMaxAdapter {
    pub fn new() -> Self {
        // MiniMax only speaks Chat Completions — never Responses API.
        Self {
            inner: OpenAiAdapter::chat_completions(),
        }
    }
}

#[async_trait]
impl ProviderAdapter for MiniMaxAdapter {
    fn provider_id(&self) -> &'static str {
        "minimax"
    }

    /// MiniMax does not yet accept PDF `file_data` content blocks through
    /// its Chat Completions endpoint in a stable way — the runner falls
    /// back to text extraction for PDF attachments when this returns
    /// false. Images and plain text still flow through natively.
    fn supports_pdf(&self) -> bool {
        false
    }

    fn supports_image(&self) -> bool {
        true
    }

    async fn convert_file_part(&self, client: &Client, part: &FilePart) -> Result<Value> {
        // Delegate to the OpenAI Chat Completions branch — MiniMax accepts
        // the same `image_url`/`file` content shapes (with the caveat that
        // PDFs in MiniMax go through inline base64, see `supports_pdf`).
        self.inner.convert_file_part(client, part).await
    }
}