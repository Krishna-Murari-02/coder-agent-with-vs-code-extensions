export class AgentApiService {
  async streamChat(config, request, onToken, signal) {
    const headers = {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    };

    if (config.apiKey) {
      headers["Authorization"] = `Bearer ${config.apiKey}`;
    }

    const body = {
      message: request.message,
      conversationHistory: request.conversationHistory,
      projectDir: request.projectDir,
    };

    if (config.modelId) {
      body.model = config.modelId;
    }

    const response = await fetch(config.endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal,
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => "Unknown error");
      throw new Error(`API request failed (${response.status}): ${errorText}`);
    }

    const contentType = response.headers.get("content-type") || "";

    // Handle SSE streaming response
    if (
      contentType.includes("text/event-stream") ||
      contentType.includes("text/plain") ||
      response.body
    ) {
      if (!response.body) {
        throw new Error("Response body is empty");
      }
      await this._parseSSEStream(response.body, onToken, signal);
      return;
    }

    // Fallback: non-streaming JSON response
    const json = await response.json();
    const choices = json.choices;
    const content =
      json.content ??
      json.text ??
      json.message ??
      choices?.[0]?.message?.content ??
      JSON.stringify(json);
    if (content) {
      onToken(String(content));
    }
  }

  async _parseSSEStream(stream, onToken, signal) {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
      while (true) {
        if (signal.aborted) {
          break;
        }

        const { done, value } = await reader.read();
        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });

        const messages = buffer.split("\n\n");
        buffer = messages.pop() ?? "";

        for (const message of messages) {
          if (!message.trim()) {
            continue;
          }

          for (const line of message.split("\n")) {
            if (!line.startsWith("data:")) {
              continue;
            }

            const data = line.slice(5).trim();

            if (data === "[DONE]") {
              return;
            }

            try {
              const parsed = JSON.parse(data);
              const content =
                parsed.content ??
                parsed.text ??
                parsed.choices?.[0]?.delta?.content ??
                parsed.choices?.[0]?.text ??
                parsed.token?.text ??
                parsed.delta?.text;

              if (content) {
                onToken(content);
              }
            } catch {
              // Not JSON — treat as plain text token
              if (data) {
                onToken(data);
              }
            }
          }
        }
      }

      // Process remaining buffer
      if (buffer.trim()) {
        for (const line of buffer.split("\n")) {
          if (line.startsWith("data:")) {
            const data = line.slice(5).trim();
            if (data && data !== "[DONE]") {
              try {
                const parsed = JSON.parse(data);
                const content =
                  parsed.content ??
                  parsed.text ??
                  parsed.choices?.[0]?.delta?.content;
                if (content) {
                  onToken(content);
                }
              } catch {
                onToken(data);
              }
            }
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  }
}
