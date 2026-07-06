# LangGraph: Stateful Multi-Agent Orchestration

## What is LangGraph?

LangGraph is a library for building stateful, multi-agent workflows as directed graphs. Unlike linear LangChain chains, LangGraph supports:

- **Cyclic execution** — Agents can loop back for revision cycles
- **Conditional routing** — Branch based on agent outputs or external signals
- **State persistence** — Checkpoint and resume workflows across sessions
- **Human-in-the-loop** — Interrupt execution at defined breakpoints

## Graph Topology Example

```
analyst → search → critic ─┬─→ analyst (revise)
                            └─→ hitl → report → END
```

## State Management

Each node receives the full graph state and returns a partial update. LangGraph merges updates immutably, enabling:

- Audit trails of agent decisions
- Rollback to previous checkpoints
- Parallel node execution where dependencies allow

## When to Use LangGraph vs Linear Chains

| Feature | Linear Chain | LangGraph |
|---------|-------------|-----------|
| Loops | No | Yes |
| Branching | Limited | Full conditional edges |
| HITL | Manual | Built-in interrupts |
| State | Message history | Typed state object |
| Checkpointing | No | Yes |

## Best Practices

1. Define state as a typed schema (Pydantic or TypedDict)
2. Keep nodes single-responsibility (one agent per node)
3. Use structured outputs for reliable routing decisions
4. Set iteration limits on cyclic paths to prevent infinite loops
