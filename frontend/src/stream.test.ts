import { describe, expect, it } from 'vitest';
import { EventStream } from './stream';

describe('answer event stream', () => {
  it('handles events split across chunks and multiple events together', () => {
    const stream = new EventStream();
    expect(stream.push('event: token\ndata: {"te')).toEqual([]);
    expect(stream.push('xt":"hello"}\n\nevent: done\ndata: {"trace_id":"a"}\n\n')).toEqual([
      { event: 'token', data: { text: 'hello' } },
      { event: 'done', data: { trace_id: 'a' } },
    ]);
    expect(() => stream.finish()).not.toThrow();
  });

  it('rejects a truncated event', () => {
    const stream = new EventStream();
    stream.push('event: token\ndata: {"text":');
    expect(() => stream.finish()).toThrow('ended unexpectedly');
  });
});
