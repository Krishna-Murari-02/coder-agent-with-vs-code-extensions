import * as vscode from "vscode";
import { getNonce } from "../utils/nonce.js";
import { AgentApiService } from "../services/AgentApiService.js";

export class ChatPanelManager {
  static viewType = "agentChat.chatPanel";

  constructor(extensionUri, context) {
    this._extensionUri = extensionUri;
    this._context = context;
    this._panel = undefined;
    this._messages = this._context.globalState.get("chatMessages") || [];
    this._apiService = new AgentApiService();
    this._currentAbortController = undefined;
  }

  openPanel() {
    if (this._panel) {
      this._panel.reveal(vscode.ViewColumn.Beside);
      return;
    }

    this._panel = vscode.window.createWebviewPanel(
      ChatPanelManager.viewType,
      "Agent Chat",
      vscode.ViewColumn.Beside,
      {
        enableScripts: true,
        retainContextWhenHidden: true,
        localResourceRoots: [this._extensionUri],
      }
    );

    this._panel.webview.html = this._getHtmlForWebview(this._panel.webview);

    this._panel.webview.onDidReceiveMessage((message) => {
      this._handleWebviewMessage(message);
    });

    this._panel.onDidDispose(() => {
      this._panel = undefined;
    });
  }

  async _handleWebviewMessage(message) {
    switch (message.type) {
      case "sendMessage":
        await this._handleSendMessage(message.text);
        break;
      case "clearChat":
        this.clearChat();
        break;
      case "cancelRequest":
        if (this._currentAbortController) {
          this._currentAbortController.abort();
        }
        break;
      case "ready":
        this._postMessage({
          type: "restoreState",
          messages: this._messages,
        });
        break;
    }
  }

  async _handleSendMessage(text) {
    if (!text.trim()) {
      return;
    }

    // Add user message
    const userMessage = {
      id: this._generateId(),
      role: "user",
      content: text.trim(),
      timestamp: Date.now(),
    };
    this._messages.push(userMessage);
    this._postMessage({ type: "addMessage", message: userMessage });

    // Create assistant placeholder
    const assistantMessageId = this._generateId();
    const assistantMessage = {
      id: assistantMessageId,
      role: "assistant",
      content: "",
      timestamp: Date.now(),
    };
    this._messages.push(assistantMessage);
    this._postMessage({ type: "addMessage", message: assistantMessage });
    this._postMessage({ type: "setLoading", loading: true });

    // Stream the response
    this._currentAbortController = new AbortController();
    try {
      const config = vscode.workspace.getConfiguration("agentChat");
      const endpoint = config.get("apiEndpoint", "http://localhost:8000/api/chat");
      const apiKey = config.get("apiKey", "");
      const modelId = config.get("modelId", "");

      const conversationHistory = this._messages
        .filter((m) => m.role === "user" || m.role === "assistant")
        .slice(0, -1)
        .map((m) => ({ role: m.role, content: m.content }));

      const workspaceFolders = vscode.workspace.workspaceFolders;
      const projectDir = workspaceFolders && workspaceFolders.length > 0
        ? workspaceFolders[0].uri.fsPath
        : undefined;

      let fullContent = "";

      await this._apiService.streamChat(
        { endpoint, apiKey, modelId },
        { message: text.trim(), conversationHistory, projectDir },
        (token) => {
          fullContent += token;
          this._postMessage({
            type: "streamToken",
            token,
            messageId: assistantMessageId,
          });
        },
        this._currentAbortController.signal
      );

      assistantMessage.content = fullContent;
      this._postMessage({
        type: "streamEnd",
        messageId: assistantMessageId,
      });
    } catch (error) {
      const errorMsg = error instanceof Error ? error.message : "Unknown error";
      if (
        errorMsg !== "aborted" &&
        errorMsg !== "The operation was aborted" &&
        !errorMsg.includes("abort")
      ) {
        assistantMessage.content = "";
        assistantMessage.role = "error";
        this._postMessage({
          type: "streamError",
          messageId: assistantMessageId,
          error: errorMsg,
        });
      }
    } finally {
      this._postMessage({ type: "setLoading", loading: false });
      this._currentAbortController = undefined;
      this._context.globalState.update("chatMessages", this._messages);
    }
  }

  clearChat() {
    this._messages = [];
    this._context.globalState.update("chatMessages", []);
    this._postMessage({ type: "clearChat" });
  }

  onConfigurationChanged() {
    // Config is read fresh on each request
  }

  _postMessage(message) {
    if (this._panel) {
      this._panel.webview.postMessage(message);
    }
  }

  _generateId() {
    return `${Date.now()}-${Math.random().toString(36).substring(2, 9)}`;
  }

  _getHtmlForWebview(webview) {
    const nonce = getNonce();

    const styleUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this._extensionUri, "media", "chat.css")
    );
    const scriptUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this._extensionUri, "media", "chat.js")
    );
    const markedUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this._extensionUri, "media", "marked.min.js")
    );

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta http-equiv="Content-Security-Policy"
    content="default-src 'none';
             style-src ${webview.cspSource} 'unsafe-inline';
             script-src 'nonce-${nonce}';
             font-src ${webview.cspSource};">
  <link rel="stylesheet" href="${styleUri}">
  <title>Agent Chat</title>
</head>
<body>
  <div id="chat-container">
    <div id="messages"></div>
    <div id="loading-indicator" class="hidden">
      <span class="typing-dots"><span>.</span><span>.</span><span>.</span></span>
    </div>
    <div id="input-container">
      <textarea id="message-input" placeholder="Type a message..." rows="1"></textarea>
      <button id="send-button" title="Send message">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
          <path d="M1 1.5L15 8L1 14.5V9.5L10 8L1 6.5V1.5Z"/>
        </svg>
      </button>
      <button id="cancel-button" class="hidden" title="Cancel">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
          <rect x="4" y="4" width="8" height="8" rx="1"/>
        </svg>
      </button>
    </div>
  </div>
  <script nonce="${nonce}" src="${markedUri}"></script>
  <script nonce="${nonce}" src="${scriptUri}"></script>
</body>
</html>`;
  }
}
