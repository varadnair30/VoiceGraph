# LangGraph Basics

LangGraph models agent workflows as graphs. A StateGraph is built from three
ingredients: a state schema, nodes, and edges. The state schema is a TypedDict
that defines what data flows through the graph. Every node is a function that
receives the full state and returns a partial update. LangGraph merges each
partial update back into the state using reducers. The add_messages reducer,
for example, appends new messages to the conversation instead of replacing it.

Every graph starts at the START node and finishes at END. After wiring nodes
and edges, you call compile() to get a runnable graph, and invoke() to run it
once end to end. The result of invoke() is the final state.

## Conditional Edges

A conditional edge lets the graph branch based on the current state. Instead
of a fixed edge from node A to node B, a routing function inspects the state
and returns the name of the next node. This is how agent loops are built: a
grader node can route back to retrieval when documents are irrelevant, or
forward to generation when they are good. Cycles are just edges that point
back to an earlier node, and they are what make a graph agentic rather than
a linear pipeline. Because infinite loops are possible, production graphs
keep a retry counter in state and route to an exit once the cap is reached.

## Checkpointers

A checkpointer saves the graph state after every step, keyed by a thread_id.
With a checkpointer, a conversation can be resumed later, even after the
process restarts. SqliteSaver stores checkpoints in a local SQLite file, and
PostgresSaver stores them in Postgres for production deployments. Without a
checkpointer, each invoke() call is stateless and remembers nothing.
