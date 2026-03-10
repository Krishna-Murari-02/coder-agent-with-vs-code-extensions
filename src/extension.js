import * as vscode from "vscode";
import { ChatPanelManager } from "./providers/ChatPanelManager.js";

export function activate(context) {
  const chatPanelManager = new ChatPanelManager(context.extensionUri, context);

  const openChatCommand = vscode.commands.registerCommand(
    "agentChat.openChat",
    () => {
      chatPanelManager.openPanel();
    }
  );

  const clearChatCommand = vscode.commands.registerCommand(
    "agentChat.clearChat",
    () => {
      chatPanelManager.clearChat();
    }
  );

  // Minimal tree view for the sidebar — auto-opens the editor panel
  const sidebarViewProvider = vscode.window.registerTreeDataProvider(
    "agentChat.chatView",
    {
      getTreeItem: () => undefined,
      getChildren: () => {
        vscode.commands.executeCommand("agentChat.openChat");
        return [];
      },
    }
  );

  const configChangeListener = vscode.workspace.onDidChangeConfiguration(
    (e) => {
      if (e.affectsConfiguration("agentChat")) {
        chatPanelManager.onConfigurationChanged();
      }
    }
  );

  context.subscriptions.push(
    openChatCommand,
    clearChatCommand,
    sidebarViewProvider,
    configChangeListener
  );
}

export function deactivate() {}
