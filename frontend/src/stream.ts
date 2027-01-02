export interface StreamEvent {
  event: string;
  data: unknown;
}

export class EventStream {
  private buffer = '';

  push(text: string): StreamEvent[] {
    this.buffer += text;
    const messages = this.buffer.split(/\r?\n\r?\n/);
    this.buffer = messages.pop() ?? '';
    return messages.filter(Boolean).map(message => {
      let event = 'message';
      const data: string[] = [];
      for (const line of message.split(/\r?\n/)) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        if (line.startsWith('data:')) data.push(line.slice(5).trimStart());
      }
      return { event, data: JSON.parse(data.join('\n')) as unknown };
    });
  }

  finish(): void {
    if (this.buffer.trim()) throw new Error('The answer stream ended unexpectedly.');
  }
}
