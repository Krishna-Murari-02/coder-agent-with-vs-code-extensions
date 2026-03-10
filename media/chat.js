(function () {
  // @ts-ignore
  const vscode = acquireVsCodeApi();

  const messagesContainer = document.getElementById("messages");
  const messageInput = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const cancelButton = document.getElementById("cancel-button");
  const loadingIndicator = document.getElementById("loading-indicator");

  let isStreaming = false;
  const streamingElements = {};

  // --- Send message ---
  function sendMessage() {
    const text = messageInput.value.trim();
    if (!text || isStreaming) {
      return;
    }
    vscode.postMessage({ type: "sendMessage", text });
    messageInput.value = "";
    messageInput.style.height = "auto";
  }

  sendButton.addEventListener("click", sendMessage);

  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // Auto-resize textarea
  messageInput.addEventListener("input", () => {
    messageInput.style.height = "auto";
    messageInput.style.height =
      Math.min(messageInput.scrollHeight, 120) + "px";
  });

  // Cancel button
  cancelButton.addEventListener("click", () => {
    vscode.postMessage({ type: "cancelRequest" });
  });

  // --- Render a message bubble ---
  function createMessageElement(message) {
    const div = document.createElement("div");
    div.classList.add("message", message.role);
    div.dataset.messageId = message.id;

    if (message.role === "assistant" && message.content) {
      div.innerHTML = renderMarkdown(message.content);
    } else if (message.role === "error") {
      div.textContent = "Error: " + message.content;
    } else {
      div.textContent = message.content;
    }

    return div;
  }

  // --- Markdown rendering ---
  function renderMarkdown(text) {
    if (typeof marked !== "undefined" && marked.parse) {
      return marked.parse(text, { breaks: true, gfm: true });
    }
    return escapeHtml(text).replace(/\n/g, "<br>");
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  // --- Scroll to bottom ---
  function scrollToBottom() {
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
  }

  // --- Handle messages from extension host ---
  window.addEventListener("message", (event) => {
    const message = event.data;

    switch (message.type) {
      case "addMessage": {
        const el = createMessageElement(message.message);
        messagesContainer.appendChild(el);

        if (message.message.role === "assistant" && !message.message.content) {
          streamingElements[message.message.id] = el;
        }
        scrollToBottom();
        break;
      }

      case "streamToken": {
        const el = streamingElements[message.messageId];
        if (el) {
          const current = el.dataset.rawContent || "";
          const updated = current + message.token;
          el.dataset.rawContent = updated;
          el.innerHTML = renderMarkdown(updated);
          scrollToBottom();
        }
        break;
      }

      case "streamEnd": {
        const el = streamingElements[message.messageId];
        if (el) {
          const raw = el.dataset.rawContent || "";
          el.innerHTML = renderMarkdown(raw);
          delete el.dataset.rawContent;
          delete streamingElements[message.messageId];
        }
        // Clear red border from user messages on successful stream
        messagesContainer.querySelectorAll(".message.user.has-error").forEach(
          (m) => m.classList.remove("has-error")
        );
        scrollToBottom();
        break;
      }

      case "streamError": {
        const el = streamingElements[message.messageId];
        if (el) {
          el.classList.add("error");
          el.innerHTML = renderMarkdown("Error: " + message.error);
          delete streamingElements[message.messageId];
        }
        // Add red border to the user's question that caused this error
        const allMessages = messagesContainer.querySelectorAll(".message.user");
        if (allMessages.length > 0) {
          allMessages[allMessages.length - 1].classList.add("has-error");
        }
        scrollToBottom();
        break;
      }

      case "setLoading": {
        isStreaming = message.loading;
        loadingIndicator.classList.toggle("hidden", !message.loading);
        sendButton.classList.toggle("hidden", message.loading);
        cancelButton.classList.toggle("hidden", !message.loading);
        messageInput.disabled = message.loading;
        if (!message.loading) {
          messageInput.focus();
        }
        break;
      }

      case "clearChat": {
        messagesContainer.innerHTML = "";
        Object.keys(streamingElements).forEach(
          (k) => delete streamingElements[k]
        );
        break;
      }

      case "restoreState": {
        messagesContainer.innerHTML = "";
        Object.keys(streamingElements).forEach(
          (k) => delete streamingElements[k]
        );
        for (const msg of message.messages) {
          const el = createMessageElement(msg);
          messagesContainer.appendChild(el);
        }
        scrollToBottom();
        break;
      }
    }
  });

  // Notify extension host that webview is ready
  vscode.postMessage({ type: "ready" });
})();
