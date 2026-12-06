"""Per-session conversation history (FR-7).

One ConversationMemory lives in each Gradio session's state, so history is
private to that browser tab and resets on page refresh.
"""


class ConversationMemory:
    def __init__(self, max_history=10):
        self.max_history = max_history
        self._exchanges = []  # list of (user_message, assistant_message)

    def add(self, user_message, assistant_message):
        self._exchanges.append((user_message, assistant_message))
        if len(self._exchanges) > self.max_history:
            self._exchanges = self._exchanges[-self.max_history:]

    def as_messages(self):
        """History in chat-completion message format, oldest first."""
        messages = []
        for user, assistant in self._exchanges:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        return messages

    def last_user_message(self):
        return self._exchanges[-1][0] if self._exchanges else None

    def clear(self):
        self._exchanges = []

    def __len__(self):
        return len(self._exchanges)
